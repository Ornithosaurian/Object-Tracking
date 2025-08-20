import streamlit as st
import cv2
import numpy as np
import os
import time
from ultralytics import YOLO
import supervision as sv
import tempfile
import io
from coco_classes import COCO_CLASSES
import subprocess 
from .youtube_utils import is_youtube_live, download_youtube_video, get_stream_url

@st.cache_resource
def load_model(model_path, device_name):
    return YOLO(model_path).to(device_name)

def start_ffmpeg_process(output_path, fps, width, height):
    cmd = [
        "ffmpeg",
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        output_path
    ]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    except FileNotFoundError:
        return None
    return proc

def process_video(video_source, model_name, device, class_ids, detection_confidence, iou_threshold, track_activation_threshold, minimum_matching_threshold, lost_track_buffer, resize_factor, processing_mode, source_type):
    if not video_source:
        st.error("Processing stopped: No video source provided.")
        st.session_state.run_tracking = False
        return

    with st.spinner(f"Loading {model_name}..."):
        model_full_path = os.path.join("models", model_name)
        model = load_model(model_full_path, device)
    st.success("Model loaded successfully!")
    
    cap = None
    temp_video_path = None
    is_live_stream = False

    if source_type == "file":
        unique_id = int(time.time())
        temp_video_path = os.path.join(tempfile.gettempdir(), f"input_{unique_id}.mp4")
        with open(temp_video_path, "wb") as f:
            f.write(video_source.getvalue())
        cap = cv2.VideoCapture(temp_video_path)
    
    elif source_type == "youtube":
        is_live_stream = is_youtube_live(video_source)

        if is_live_stream:
            st.info("Detected YouTube live stream — attempting to open stream URL...")
            stream_url = get_stream_url(video_source)
            if not stream_url:
                st.error("Could not resolve a playable stream URL for this YouTube live. Try a different stream or check network/geo restrictions.")
                st.session_state.run_tracking = False
                return
            cap = cv2.VideoCapture(stream_url)

        else:
            if processing_mode == "Save and Download":
                st.info("Downloading YouTube video for processing...")
                temp_video_path = os.path.join(tempfile.gettempdir(), f"yt_download_{int(time.time())}.mp4")
                ok = download_youtube_video(video_source, temp_video_path)
                if not ok:
                    st.error("Could not download YouTube video. This may be due to content restrictions, live-only URLs, or network issues.")
                    st.session_state.run_tracking = False
                    return
                cap = cv2.VideoCapture(temp_video_path)

            elif processing_mode == "Live Stream":
                st.info("Downloading YouTube video to stream as 'live' (processing as it arrives)...")
                temp_video_path = os.path.join(tempfile.gettempdir(), f"yt_download_{int(time.time())}.mp4")
                ok = download_youtube_video(video_source, temp_video_path)
                if not ok:
                    st.error("Could not download YouTube video for live-mode processing.")
                    st.session_state.run_tracking = False
                    return
                cap = cv2.VideoCapture(temp_video_path)
            else:
                st.error("Unsupported processing mode for YouTube VOD.")
                st.session_state.run_tracking = False
                return

    if not cap or not cap.isOpened():
        st.error("Error: Could not open video source.")
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.remove(temp_video_path)
            except Exception:
                pass
        st.session_state.run_tracking = False
        return

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    try:
        fps = float(fps)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
    except:
        fps = 30.0

    resized_width = int(original_width * resize_factor)
    resized_height = int(original_height * resize_factor)
    
    tracker = sv.ByteTrack(
        frame_rate=fps, 
        track_activation_threshold=track_activation_threshold, 
        minimum_matching_threshold=minimum_matching_threshold,
        lost_track_buffer=lost_track_buffer
    )
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    long_term_lost_tracks = {}
    last_known_bboxes = {}
    last_known_class_ids = {}

    start_time = time.time()
    
    progress_bar_placeholder = None
    output_path = None
    ffmpeg_proc = None
    is_fully_processed = False
    
    if processing_mode == "Save and Download":
        progress_bar_placeholder = st.empty()
        progress_bar = progress_bar_placeholder.progress(0.0, text="Processing frames...")

        results_dir = "/app/results"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir, exist_ok=True)
        output_path = os.path.join(results_dir, f"output_{int(time.time())}.mp4")

        ffmpeg_proc = start_ffmpeg_process(output_path, fps, original_width, original_height)
        if ffmpeg_proc is None:
            st.error("Error: ffmpeg not found in container or cannot be started. Please make sure ffmpeg is installed and supports libx264.")
            cap.release()
            if temp_video_path and os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            st.session_state.run_tracking = False
            return

    if processing_mode == "Live Stream":
        video_placeholder = st.empty()
    
    frame_count = 0
    while st.session_state.run_tracking and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            if is_live_stream:
                time.sleep(1.0)
                continue
            is_fully_processed = True
            break
        
        resized_frame = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        results = model(resized_frame, conf=detection_confidence, iou=iou_threshold, classes=class_ids, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        if detections.tracker_id is not None:
            for i in range(len(detections.tracker_id)):
                track_id = detections.tracker_id[i]
                if track_id is not None:
                    last_known_bboxes[track_id] = detections.xyxy[i]
                    last_known_class_ids[track_id] = detections.class_id[i]
        
        tracked_detections = tracker.update_with_detections(detections)
        
        current_track_ids = set(tracked_detections.tracker_id)
        for track_id, last_bbox in list(last_known_bboxes.items()):
            if track_id not in current_track_ids and track_id not in long_term_lost_tracks:
                long_term_lost_tracks[track_id] = {'last_bbox': last_bbox, 'frame_count': 0, 'class_id': last_known_class_ids[track_id]}
        
        keys_to_delete_from_lost = []
        for lost_id, data in long_term_lost_tracks.items():
            if lost_id in current_track_ids:
                keys_to_delete_from_lost.append(lost_id)
            else:
                long_term_lost_tracks[lost_id]['frame_count'] += 1
                if long_term_lost_tracks[lost_id]['frame_count'] > lost_track_buffer:
                    keys_to_delete_from_lost.append(lost_id)
        
        for key in keys_to_delete_from_lost:
            if key in long_term_lost_tracks:
                del long_term_lost_tracks[key]
        
        untracked_detections_mask = np.ones(len(detections), dtype=bool)
        if tracked_detections.tracker_id is not None:
            for i in range(len(tracked_detections.tracker_id)):
                if tracked_detections.tracker_id[i] is not None:
                    untracked_detections_mask[i] = False
        
        recovered_detections_list = []
        for lost_id, data in list(long_term_lost_tracks.items()):
            best_iou = 0
            best_match_idx = -1
            for i in range(len(detections)):
                if untracked_detections_mask[i] and detections.class_id[i] == data['class_id']:
                    iou = sv.box_iou_batch(np.array([data['last_bbox']]), np.array([detections.xyxy[i]]))
                    if iou[0][0] > best_iou:
                        best_iou = iou[0][0]
                        best_match_idx = i
            if best_iou > 0.5:
                recovered_detection = detections[best_match_idx]
                recovered_detection.tracker_id = np.array([lost_id])
                recovered_detections_list.append(recovered_detection)
                untracked_detections_mask[best_match_idx] = False
                del long_term_lost_tracks[lost_id]
        
        if recovered_detections_list:
            recovered_detections = sv.Detections.merge(recovered_detections_list)
            tracked_detections = sv.Detections.merge([tracked_detections, recovered_detections])

        tracked_detections.xyxy = tracked_detections.xyxy * np.array([original_width / resized_width, original_height / resized_height, original_width / resized_width, original_height / resized_height])

        labels = [
            f"ID: {track_id} {COCO_CLASSES.get(class_id, 'Unknown')}"
            for track_id, class_id in zip(tracked_detections.tracker_id, tracked_detections.class_id)
        ]
        
        annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=tracked_detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=tracked_detections, labels=labels)
        
        if processing_mode == "Save and Download":
            try:
                send_frame = np.ascontiguousarray(annotated_frame, dtype=np.uint8)
                ffmpeg_proc.stdin.write(send_frame.tobytes())
            except Exception as e:
                st.error(f"Error while writing frame to ffmpeg stdin: {e}")
                break
            if total_frames > 0:
                frame_count += 1
                progress = frame_count / total_frames
                progress_bar.progress(progress, text=f"Processing frames... {frame_count}/{total_frames} ({progress*100:.1f}%)")
        
        elif processing_mode == "Live Stream":
            _, buffer = cv2.imencode('.jpeg', annotated_frame)
            video_bytes_io = io.BytesIO(buffer.tobytes())
            video_placeholder.image(video_bytes_io, channels="BGR", use_container_width=True)

    cap.release()
    if temp_video_path and os.path.exists(temp_video_path):
        try:
            os.remove(temp_video_path)
        except Exception as e:
            st.warning(f"Could not remove temporary input file: {e}")

    if processing_mode == "Save and Download":
        try:
            if ffmpeg_proc and ffmpeg_proc.poll() is None:
                ffmpeg_proc.stdin.close()
                ffmpeg_proc.communicate()
            if progress_bar_placeholder:
                progress_bar_placeholder.empty()

        except Exception as e:
            st.warning(f"ffmpeg process termination warning: {e}")
        
    end_time = time.time()
    processing_time = end_time - start_time
    st.session_state.run_tracking = False
    
    if processing_mode == "Save and Download":
        if is_fully_processed and output_path and os.path.exists(output_path):
            st.session_state.processed_video_path = output_path
    
    st.success(f"Processing finished in {processing_time:.2f} seconds!")