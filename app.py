import streamlit as st
import requests
import json
import time
import asyncio
import websockets
import cv2
import numpy as np
import httpx

from ui.ui_elements import sidebar_ui, video_source_ui, API_INTERNAL, API_PUBLIC
from coco_classes import COCO_CLASSES

st.set_page_config(page_title="Multi-Object Tracking (ByteTrack)", layout="wide")
st.title("Multi-Object Tracking with ByteTrack")

if "video_source" not in st.session_state:
    st.session_state.video_source = None
if "source_type" not in st.session_state:
    st.session_state.source_type = None
if "job_id" not in st.session_state:
    st.session_state.job_id = None
if "processing_status" not in st.session_state:
    st.session_state.processing_status = None
if "progress" not in st.session_state:
    st.session_state.progress = 0.0
if "run_tracking" not in st.session_state:
    st.session_state.run_tracking = False
if "is_live_detected" not in st.session_state:
    st.session_state.is_live_detected = False
if "processed_video_url" not in st.session_state:
    st.session_state.processed_video_url = None
if "processing_time_seconds" not in st.session_state:
    st.session_state.processing_time_seconds = None

async def check_is_live_async(youtube_url: str):
    try:
        async with httpx.AsyncClient(timeout=None) as client:
            resp = await client.get(f"{API_INTERNAL}/is_live/", params={"youtube_url": youtube_url})
            if resp.status_code == 200:
                return resp.json()
            else:
                return {"is_youtube": False, "is_live": False}
    except httpx.ConnectError:
        return {"is_youtube": False, "is_live": False, "error": "Connection failed. Please ensure the backend is running."}
    except httpx.ReadTimeout:
        return {"is_youtube": False, "is_live": False, "error": "Read timed out. The backend may be busy."}
    except Exception as e:
        return {"is_youtube": False, "is_live": False, "error": f"An unexpected error occurred: {e}"}

def start_processing(video_source, params, processing_mode, source_type, is_live_detected):
    st.session_state.job_id = None 
    st.session_state.processing_status = None
    try:
        if processing_mode == "Save and Download":
            if source_type == "file":
                files = {'file': (video_source.name, video_source.getvalue(), 'video/mp4')}
                data = {'params': json.dumps(params)}
                resp = requests.post(f"{API_INTERNAL}/track_video/", files=files, data=data, timeout=None)
            elif source_type == "youtube":
                if is_live_detected:
                    st.error("Cannot process and save a live stream. Please select 'Live Stream' mode.")
                    st.session_state.run_tracking = False
                    return
                data = {'youtube_url': video_source, 'params': json.dumps(params)}
                resp = requests.post(f"{API_INTERNAL}/track_video_yt/", data=data, timeout=None)
            else:
                st.error("Invalid source type.")
                st.session_state.run_tracking = False
                return

            if resp.status_code == 200:
                result = resp.json()
                st.session_state.job_id = result.get("job_id")
                st.session_state.processing_status = result.get("status")
                if st.session_state.job_id:
                    st.success(f"Processing job started with ID: {st.session_state.job_id}")
                else:
                    st.error("Failed to start job. No job_id received from the server.")
                    st.session_state.run_tracking = False
            else:
                st.error(f"API Error: {resp.text}")
                st.session_state.run_tracking = False
        
        elif processing_mode == "Live Stream":
            if source_type == "youtube":
                if is_live_detected:
                    data = {'youtube_url': video_source, 'params': json.dumps(params)}
                    resp = requests.post(f"{API_INTERNAL}/live_stream/", data=data, timeout=None)
                else:
                    data = {'youtube_url': video_source, 'params': json.dumps(params)}
                    resp = requests.post(f"{API_INTERNAL}/live_stream_yt_file/", data=data, timeout=None)
            elif source_type == "file":
                files = {'file': (video_source.name, video_source.getvalue(), 'video/mp4')}
                data = {'params': json.dumps(params)}
                resp = requests.post(f"{API_INTERNAL}/start_live_stream_from_file/", files=files, data=data, timeout=None)
            else:
                st.error("Invalid source type for live streaming.")
                st.session_state.run_tracking = False
                return
            
            if resp.status_code == 200:
                result = resp.json()
                st.session_state.job_id = result.get("session_id")
                if st.session_state.job_id:
                    if source_type == "youtube" and is_live_detected:
                        st.session_state.processing_status = "live_stream_yt"
                        st.success("Live stream started")
                    elif source_type == "youtube" and not is_live_detected:
                        st.session_state.processing_status = "live_stream_file"
                        st.success("Live stream simulation started from a YouTube video.")
                    elif source_type == "file":
                        st.session_state.processing_status = "live_stream_file"
                        st.success("Live stream from file started")
                else:
                    st.error("Failed to start live stream. No session_id received.")
                    st.session_state.run_tracking = False
            else:
                st.error(f"Failed to start live stream: {resp.text}")
                st.session_state.run_tracking = False
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect to FastAPI server: {e}")
        st.session_state.run_tracking = False

def poll_job_status():
    if not st.session_state.job_id:
        return
    try:
        resp = requests.get(f"{API_INTERNAL}/status/{st.session_state.job_id}", timeout=None)
        if resp.status_code == 200:
            data = resp.json()
            st.session_state.processing_status = data.get("status")
            st.session_state.progress = data.get("progress", 0.0)
            st.session_state.processed_video_url = data.get("output")
            st.session_state.processing_time_seconds = data.get("processing_time_seconds")

            if st.session_state.processing_status in ("done", "error"):
                st.session_state.run_tracking = False
                
        else:
            st.error(f"Failed to get job status: {resp.text}")
            st.session_state.run_tracking = False
    except Exception as e:
        st.error(f"Failed to connect to FastAPI server for status: {e}")
        st.session_state.run_tracking = False

def set_run_tracking():
    st.session_state.run_tracking = True
    st.session_state.processed_video_url = None
    st.session_state.job_id = None
    st.session_state.progress = 0.0

def set_stop_tracking():
    st.session_state.run_tracking = False
    st.session_state.is_live_detected = False
    st.session_state.job_id = None
    st.session_state.progress = 0.0
    st.session_state.processed_video_url = None
    if st.session_state.job_id and st.session_state.processing_status in ["live_stream_yt", "live_stream_file"]:
        try:
            requests.post(f"{API_INTERNAL}/stop_live_stream/{st.session_state.job_id}")
        except requests.exceptions.RequestException as e:
            st.warning(f"Could not signal backend to stop stream: {e}")
    st.cache_data.clear()
    st.rerun()

source_option, uploaded_file, youtube_url = video_source_ui(st.session_state.run_tracking)

if source_option == "Use a YouTube link":
    if youtube_url and st.session_state.video_source != youtube_url:
        st.session_state.video_source = youtube_url
        st.session_state.source_type = "youtube"
        
        with st.spinner('Checking YouTube URL...'):
            is_live_resp = asyncio.run(check_is_live_async(youtube_url))
        
        if is_live_resp.get("error"):
            st.error(f"Failed to connect to FastAPI to validate YouTube URL: {is_live_resp.get('error')}")
            st.session_state.is_live_detected = False
            st.session_state.video_source = None
        else:
            st.session_state.is_live_detected = is_live_resp.get("is_live", False)
            if not is_live_resp.get("is_youtube", False):
                st.error("The provided URL is not a valid YouTube video or live stream.")
                st.session_state.video_source = None
            
        st.session_state.processed_video_url = None
        st.session_state.run_tracking = False
    elif not youtube_url:
        st.session_state.is_live_detected = False
        if st.session_state.source_type == "youtube":
            st.session_state.source_type = None
            st.session_state.video_source = None
else:
    st.session_state.is_live_detected = False
    
if source_option == "Upload a video file":
    if uploaded_file and (st.session_state.source_type != "file" or st.session_state.video_source != uploaded_file):
        st.session_state.video_source = uploaded_file
        st.session_state.source_type = "file"
        st.session_state.processed_video_url = None
        st.session_state.run_tracking = False
    elif not uploaded_file and st.session_state.source_type == "file":
        st.session_state.source_type = None
        st.session_state.video_source = None

with st.sidebar:
    model_name, processing_mode, device, class_ids, detection_confidence, iou_threshold, track_activation_threshold, minimum_matching_threshold, lost_track_buffer, resize_factor = sidebar_ui(
        COCO_CLASSES, 
        st.session_state.run_tracking, 
        is_live=st.session_state.is_live_detected
    )
    params = {
        "model_name": model_name,
        "device": device,
        "class_names": class_ids,
        "detection_confidence": detection_confidence,
        "iou_threshold": iou_threshold,
        "track_activation_threshold": track_activation_threshold,
        "minimum_matching_threshold": minimum_matching_threshold,
        "lost_track_buffer": lost_track_buffer,
        "resize_factor": resize_factor
    }

col1, col2 = st.columns([2,1])

with col1:
    if st.session_state.run_tracking:
        st.button("Stop", on_click=set_stop_tracking)
    else:
        if st.session_state.video_source:
            if st.session_state.source_type == "file":
                st.video(st.session_state.video_source, format='video/mp4')
                st.button("Start Tracking", on_click=set_run_tracking, key="start_tracking_file")
            elif st.session_state.source_type == "youtube":
                st.button("Start Tracking", on_click=set_run_tracking, key="start_tracking_yt")
        else:
            st.info("Please select a video source to begin.")

if st.session_state.run_tracking and st.session_state.job_id is None and st.session_state.video_source:
    start_processing(st.session_state.video_source, params, processing_mode, st.session_state.source_type, st.session_state.is_live_detected)
    st.rerun() 

if st.session_state.job_id and st.session_state.processing_status not in ["live_stream_yt", "live_stream_file", "done", "error"]:
    poll_job_status()
    st.info("Processing frames on the server. This may take a while...")
    st.progress(st.session_state.progress)
    time.sleep(1)
    st.rerun()

if st.session_state.job_id and st.session_state.processing_status == "done":
    st.subheader("Results")
    video_data = None
    try:
        r = requests.get(f"{API_INTERNAL}/get_video/{st.session_state.processed_video_url}", timeout=None)
        if r.status_code == 200:
            video_data = r.content
            st.success(f"Processing finished in {st.session_state.processing_time_seconds:.2f} seconds!")
        else:
            st.warning("Processed video not available for download yet.")
            st.error(f"Backend responded with status code {r.status_code}: {r.text}")
    except requests.exceptions.RequestException as e:
        st.warning(f"Could not retrieve video from backend. Error: {e}")

    if video_data:
        st.video(video_data, format='video/mp4')
        st.download_button(
            label="📥 Download Processed Video",
            data=video_data,
            file_name=st.session_state.processed_video_url,
            mime="video/mp4"
        )
    else:
        st.error("Failed to load processed video.")
        st.session_state.processed_video_url = None

if st.session_state.processing_status in ["live_stream_yt", "live_stream_file"]:
    placeholder = st.empty()
    ws_url = ""
    if st.session_state.job_id:
        if st.session_state.processing_status == "live_stream_yt":
            ws_url = f"ws://fastapi:8000/ws/{st.session_state.job_id}"
        elif st.session_state.processing_status == "live_stream_file":
            ws_url = f"ws://fastapi:8000/ws_local/{st.session_state.job_id}"
        
        async def run_ws():
            try:
                async with websockets.connect(ws_url, open_timeout=30) as websocket:
                    while st.session_state.run_tracking:
                        try:
                            frame_bytes = await websocket.recv()
                            np_arr = np.frombuffer(frame_bytes, np.uint8)
                            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                            if frame is not None:
                                placeholder.image(frame, channels="BGR", use_container_width=True)
                        except websockets.exceptions.ConnectionClosed:
                            st.error("WebSocket connection closed by the server.")
                            break
                        except Exception as e:
                            st.error(f"Error during WebSocket communication: {e}")
                            break
            except Exception as e:
                st.error(f"Could not connect to WebSocket server: {e}")
            finally:
                set_stop_tracking() 
        
        asyncio.run(run_ws())