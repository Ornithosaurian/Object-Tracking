import logging
import os
import shutil
import subprocess
import time
import uuid
import asyncio
import re
from pathlib import Path
from typing import Dict, Any

import cv2
import torch
from fastapi import FastAPI, UploadFile, HTTPException, Form, File, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from concurrent.futures import ThreadPoolExecutor

from api.schemas import TrackingParams, TrackingResult
from core.tracker import ObjectTracker
from services.youtube_utils import is_youtube_live, download_youtube_video, get_stream_url
from coco_classes import COCO_CLASSES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fastapi_app")

app = FastAPI(title="Video Object Tracking API")

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

jobs: Dict[str, Dict[str, Any]] = {}
live_sessions: Dict[str, Dict[str, Any]] = {}
tracker_cache = {}

def get_tracker(params: TrackingParams):
    cache_key = (params.model_name, params.device, tuple(sorted(params.class_names or [])))
    if cache_key not in tracker_cache:
        logger.info("Creating tracker: requested_device=%s, torch.cuda.is_available=%s", params.device, torch.cuda.is_available())
        class_ids = [k for k, v in COCO_CLASSES.items() if (params.class_names and v in params.class_names)] if params.class_names else list(COCO_CLASSES.keys())
        device_used = "cuda" if params.device == "cuda" and torch.cuda.is_available() else "cpu"
        logger.info("Device chosen for tracker: %s", device_used)
        model_path = str(MODELS_DIR.joinpath(params.model_name))
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail=f"Model not found: {model_path}")
        tracker_cache[cache_key] = ObjectTracker(
            model_path=model_path,
            device=device_used,
            confidence_threshold=params.detection_confidence,
            iou_threshold=params.iou_threshold,
            class_ids=class_ids,
            track_params={
                "track_activation_threshold": params.track_activation_threshold,
                "minimum_matching_threshold": params.minimum_matching_threshold,
                "lost_track_buffer": params.lost_track_buffer,
                "frame_rate": 30
            }
        )
    else:
        logger.info("Reusing tracker from cache for key=%s", cache_key)
    return tracker_cache[cache_key]

def is_youtube_url(url: str):
    youtube_regex = (
        r'(https?://)?(www\.)?'
        '(youtube|youtu|youtube-nocookie)\.(com|be)/'
        '(watch\?v=|embed/|v/|.+\?v=)?([^&=%\?]{11})')
    return re.match(youtube_regex, url) is not None

def _run_subprocess(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True)

@app.get("/is_live/")
async def check_is_live(youtube_url: str):
    if not is_youtube_url(youtube_url):
        return {"is_youtube": False, "is_live": False}
    
    try:
        loop = asyncio.get_running_loop()
        is_live = await loop.run_in_executor(None, is_youtube_live, youtube_url)
        return {"is_youtube": True, "is_live": is_live}
    except Exception as e:
        logger.error("Error checking if YouTube video is live: %s", e)
        return {"is_youtube": True, "is_live": False}

@app.get("/models")
async def get_models():
    return {"models": [f.name for f in MODELS_DIR.glob("*.pt")]}

@app.get("/info")
async def get_info():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return {"device": device}

@app.get("/status/{job_id}")
async def check_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(content={
        "status": job.get("status"),
        "progress": job.get("progress", 0.0),
        "output": job.get("output"),
        "message": job.get("message"),
        "processing_time_seconds": job.get("processing_time_seconds")
    })

async def _process_video_task(job_id: str):
    job = jobs[job_id]
    input_path = job["input_path"]
    output_path = job["output_path"]
    params = job["params"]
    
    logger.info("Job %s: starting background video processing", job_id)
    
    loop = asyncio.get_running_loop()
    
    if "youtube_url" in job:
        jobs[job_id]["status"] = "downloading"
        jobs[job_id]["message"] = "Downloading YouTube video..."
        try:
            ok = await loop.run_in_executor(None, download_youtube_video, job['youtube_url'], input_path)
            if not ok:
                raise Exception("Failed to download YouTube video.")
        except Exception as e:
            logger.exception("Job %s: an exception occurred during download: %s", job_id, e)
            jobs[job_id].update(status="error", message=f"Failed to download YouTube video: {str(e)}")
            return
        logger.info("Job %s: download complete, starting tracking", job_id)

    jobs[job_id]["status"] = "processing"
    start_time = time.time()
    temp_dir = Path(f"/tmp/temp_frames_{job_id}")
    try:
        await loop.run_in_executor(None, temp_dir.mkdir, True, True)
        
        cap = await loop.run_in_executor(None, cv2.VideoCapture, input_path)
        
        if not cap.isOpened():
            jobs[job_id].update(status="error", message="Could not open input video.")
            logger.error("Job %s: could not open input video %s", job_id, input_path)
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        
        tracker = get_tracker(params)
        frame_count = 0
        update_every = max(1, total_frames // 100) if total_frames > 0 else 30

        while True:
            ret, frame = await loop.run_in_executor(None, cap.read)
            if not ret:
                break
            
            annotated_frame, _ = await loop.run_in_executor(None, tracker.process_frame, frame, params.resize_factor, COCO_CLASSES)
            
            frame_path = temp_dir / f"frame_{frame_count:06d}.jpg"
            await loop.run_in_executor(None, cv2.imwrite, str(frame_path), annotated_frame)
            
            frame_count += 1
            if total_frames > 0 and frame_count % update_every == 0:
                jobs[job_id]["progress"] = min(1.0, frame_count / total_frames)

        await loop.run_in_executor(None, cap.release)
        
        ffmpeg_cmd = [
            "ffmpeg", "-y", "-framerate", str(fps), 
            "-i", str(temp_dir / "frame_%06d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "23",
            output_path
        ]
        
        logger.info("Running ffmpeg command: %s", " ".join(ffmpeg_cmd))

        await loop.run_in_executor(
            None, 
            _run_subprocess, 
            ffmpeg_cmd
        )

        end_time = time.time()
        jobs[job_id].update(
            status="done", 
            progress=1.0, 
            output=os.path.basename(output_path), 
            processing_time_seconds=end_time - start_time, 
            message="Completed"
        )
        logger.info("Job %s: completed, output=%s time=%.2fs", 
                     job_id, jobs[job_id].get("output"), end_time - start_time)

    except subprocess.CalledProcessError as e:
        logger.error("Job %s: ffmpeg failed with return code %s. stderr: %s", 
                     job_id, e.returncode, e.stderr)
        jobs[job_id].update(
            status="error", 
            message=f"ffmpeg failed. Check logs for details: {e.stderr[:200]}"
        )
    except Exception as e:
        logger.exception("Job %s: an exception occurred during video processing: %s", job_id, e)
        jobs[job_id].update(status="error", message=str(e))
    finally:
        if temp_dir.exists():
            await loop.run_in_executor(None, shutil.rmtree, temp_dir, True)
        if os.path.exists(input_path):
            await loop.run_in_executor(None, os.remove, input_path)
        if 'cap' in locals() and cap and cap.isOpened():
            await loop.run_in_executor(None, cap.release)


@app.post("/track_video/", response_model=TrackingResult)
async def track_video(file: UploadFile = File(...), params: str = Form(...)):
    try:
        params_obj = TrackingParams.parse_raw(params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid params JSON: {e}")

    input_path = str(RESULTS_DIR.joinpath(f"input_{int(time.time())}_{file.filename}"))
    
    loop = asyncio.get_running_loop()
    with open(input_path, "wb") as buffer:
        await loop.run_in_executor(None, shutil.copyfileobj, file.file, buffer)
    
    output_path = str(RESULTS_DIR.joinpath(f"processed_{Path(file.filename).stem}_{int(time.time())}.mp4"))
    
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued", "progress": 0.0, "output": None, "message": "", 
        "input_path": input_path, "output_path": output_path, "params": params_obj
    }
    logger.info("Accepted job %s: input=%s, requested_device=%s", job_id, input_path, params_obj.device)
    asyncio.create_task(_process_video_task(job_id))

    return TrackingResult(status="accepted", message="Job started", job_id=job_id)

@app.post("/track_video_yt/", response_model=TrackingResult)
async def track_youtube_video(youtube_url: str = Form(...), params: str = Form(...)):
    try:
        params_obj = TrackingParams.parse_raw(params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid params JSON: {e}")

    loop = asyncio.get_running_loop()
    if await loop.run_in_executor(None, is_youtube_live, youtube_url):
        raise HTTPException(status_code=400, detail="Cannot process and save a live stream. Please use the live stream endpoint.")

    input_path = str(RESULTS_DIR.joinpath(f"yt_download_{int(time.time())}.mp4"))
    output_path = str(RESULTS_DIR.joinpath(f"processed_yt_{int(time.time())}.mp4"))

    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "progress": 0.0,
        "output": None,
        "message": "",
        "youtube_url": youtube_url,
        "input_path": input_path,
        "output_path": output_path,
        "params": params_obj
    }
    logger.info("Accepted yt job %s: input=%s requested_device=%s", job_id, input_path, params_obj.device)
    
    asyncio.create_task(_process_video_task(job_id))

    return TrackingResult(status="accepted", message="Job started", job_id=job_id)

@app.get("/get_video/{filename}")
async def get_video(filename: str):
    video_path = RESULTS_DIR.joinpath(filename)
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Video file not found.")
    return FileResponse(str(video_path), media_type="video/mp4", filename=filename)

@app.post("/live_stream/")
async def start_live_stream(youtube_url: str = Form(...), params: str = Form(...)):
    try:
        params_obj = TrackingParams.parse_raw(params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid params JSON: {e}")

    loop = asyncio.get_running_loop()
    if not await loop.run_in_executor(None, is_youtube_live, youtube_url):
        raise HTTPException(status_code=400, detail="Provided URL is not a live stream.")
    
    session_id = str(uuid.uuid4())
    live_sessions[session_id] = {"url": youtube_url, "params": params_obj, "active": True}
    logger.info("Started live session %s for url=%s device_requested=%s", session_id, youtube_url, params_obj.device)
    return JSONResponse(content={"session_id": session_id, "message": "Live stream session started."})

@app.post("/live_stream_yt_file/")
async def start_live_stream_yt_file(youtube_url: str = Form(...), params: str = Form(...)):
    try:
        params_obj = TrackingParams.parse_raw(params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid params JSON: {e}")

    loop = asyncio.get_running_loop()
    input_path = str(RESULTS_DIR.joinpath(f"yt_live_temp_{int(time.time())}.mp4"))
    ok = await loop.run_in_executor(None, download_youtube_video, youtube_url, input_path)
    if not ok:
        raise HTTPException(status_code=400, detail="Could not download YouTube video for live simulation.")

    session_id = str(uuid.uuid4())
    live_sessions[session_id] = {"file_path": input_path, "params": params_obj, "active": True}
    logger.info("Started live stream session from youtube video %s for url=%s", session_id, youtube_url)
    return JSONResponse(content={"session_id": session_id, "message": "Live stream simulation session started."})

@app.post("/start_live_stream_from_file/")
async def start_live_stream_from_file(file: UploadFile = File(...), params: str = Form(...)):
    try:
        params_obj = TrackingParams.parse_raw(params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid params JSON: {e}")
    
    loop = asyncio.get_running_loop()
    input_path = str(RESULTS_DIR.joinpath(f"uploaded_live_temp_{int(time.time())}.mp4"))
    with open(input_path, "wb") as buffer:
        await loop.run_in_executor(None, shutil.copyfileobj, file.file, buffer)

    session_id = str(uuid.uuid4())
    live_sessions[session_id] = {"file_path": input_path, "params": params_obj, "active": True}
    logger.info("Started live stream session from file %s", session_id)
    return JSONResponse(content={"session_id": session_id, "message": "Live stream session started."})

@app.post("/stop_live_stream/{session_id}")
async def stop_live_stream(session_id: str):
    session = live_sessions.get(session_id)
    if session:
        session["active"] = False
        if "file_path" in session and os.path.exists(session["file_path"]):
            os.remove(session["file_path"])
        del live_sessions[session_id]
        logger.info("Live session %s stopped and cleaned up.", session_id)
        return JSONResponse(content={"message": "Session stopped."})
    raise HTTPException(status_code=404, detail="Session not found.")

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    logger.info("Connection open for session %s", session_id)
    await websocket.accept()
    session = live_sessions.get(session_id)
    if not session or not session.get("active"):
        logger.warning("Session %s not found or not active. Closing WebSocket.", session_id)
        await websocket.close()
        return

    try:
        loop = asyncio.get_running_loop()
        stream_url = await loop.run_in_executor(None, get_stream_url, session["url"])
        if not stream_url:
            raise Exception("Could not get YouTube stream URL.")

        cap = await loop.run_in_executor(None, cv2.VideoCapture, stream_url)
        tracker = get_tracker(session["params"])
        
        while cap.isOpened() and session.get("active"):
            ret, frame = await loop.run_in_executor(None, cap.read)
            if not ret:
                await asyncio.sleep(0.1)
                continue
            
            annotated_frame, _ = await loop.run_in_executor(None, tracker.process_frame, frame, session["params"].resize_factor, COCO_CLASSES)
            _, buffer = await loop.run_in_executor(None, cv2.imencode, ".jpg", annotated_frame)
            try:
                await websocket.send_bytes(buffer.tobytes())
            except Exception:
                break
    except Exception as e:
        logger.error("WebSocket error for session %s: %s", session_id, e)
    finally:
        try:
            if 'cap' in locals() and cap and cap.isOpened():
                await loop.run_in_executor(None, cap.release)
        except Exception:
            pass
        logger.info("WebSocket stream closed for session %s", session_id)

@app.websocket("/ws_local/{session_id}")
async def websocket_local_endpoint(websocket: WebSocket, session_id: str):
    logger.info("Connection open for local session %s", session_id)
    await websocket.accept()
    session = live_sessions.get(session_id)
    if not session or not session.get("active") or "file_path" not in session:
        logger.warning("Local session %s not found or invalid. Closing WebSocket.", session_id)
        await websocket.close()
        return

    try:
        loop = asyncio.get_running_loop()
        cap = await loop.run_in_executor(None, cv2.VideoCapture, session["file_path"])
        tracker = get_tracker(session["params"])
        
        while cap.isOpened() and session.get("active"):
            ret, frame = await loop.run_in_executor(None, cap.read)
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                await asyncio.sleep(0.1)
                continue
            
            annotated_frame, _ = await loop.run_in_executor(None, tracker.process_frame, frame, session["params"].resize_factor, COCO_CLASSES)
            _, buffer = await loop.run_in_executor(None, cv2.imencode, ".jpg", annotated_frame)
            try:
                await websocket.send_bytes(buffer.tobytes())
            except Exception:
                break
    except Exception as e:
        logger.error("WebSocket local error for session %s: %s", session_id, e)
    finally:
        try:
            if 'cap' in locals() and cap and cap.isOpened():
                await loop.run_in_executor(None, cap.release)
            if os.path.exists(session.get("file_path")):
                await loop.run_in_executor(None, os.remove, session["file_path"])
        except Exception:
            pass
        logger.info("WebSocket local stream closed for session %s", session_id)