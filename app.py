import streamlit as st
import os
import time
import cv2
import numpy as np
import tempfile
import io
import subprocess

from ui.ui_elements import sidebar_ui, video_source_ui
from core.tracker import ObjectTracker
from services.youtube_utils import is_youtube_live, download_youtube_video, get_stream_url
from coco_classes import COCO_CLASSES

# --- Page Configuration and Title ---
st.set_page_config(page_title="Multi-Object Tracking Service (ByteTrack)", layout="wide")
st.title("🚗🚶‍♂️ Multi-Object Tracking with ByteTrack")
st.write("Upload a video or provide a YouTube link to start tracking objects!")

# --- Session State Initialization ---
if "video_source" not in st.session_state:
    st.session_state.video_source = None
if "source_type" not in st.session_state:
    st.session_state.source_type = None
if "processed_video_path" not in st.session_state:
    st.session_state.processed_video_path = None
if "run_tracking" not in st.session_state:
    st.session_state.run_tracking = False
if "is_live_detected" not in st.session_state:
    st.session_state.is_live_detected = False

@st.cache_resource
def get_tracker_instance(model_name, device, class_ids, detection_confidence, iou_threshold, track_params):
    model_full_path = os.path.join("models", model_name)
    return ObjectTracker(
        model_path=model_full_path, 
        device=device, 
        class_ids=class_ids, 
        confidence_threshold=detection_confidence, 
        iou_threshold=iou_threshold, 
        track_params=track_params
    )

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

    track_params = {
        'frame_rate': 30, 
        'track_activation_threshold': track_activation_threshold,
        'minimum_matching_threshold': minimum_matching_threshold,
        'lost_track_buffer': lost_track_buffer
    }
    
    try:
        tracker = get_tracker_instance(model_name, device, class_ids, detection_confidence, iou_threshold, track_params)
    except FileNotFoundError as e:
        st.error(e)
        st.session_state.run_tracking = False
        return
        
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
            st.info("Downloading YouTube video for processing...")
            temp_video_path = os.path.join(tempfile.gettempdir(), f"yt_download_{int(time.time())}.mp4")
            ok = download_youtube_video(video_source, temp_video_path)
            if not ok:
                st.error("Could not download YouTube video. This may be due to content restrictions, live-only URLs, or network issues.")
                st.session_state.run_tracking = False
                return
            cap = cv2.VideoCapture(temp_video_path)
    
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

    tracker.tracker.frame_rate = fps

    start_time = time.time()
    
    progress_bar_placeholder = None
    output_path = None
    ffmpeg_proc = None
    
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
            break

        annotated_frame, _ = tracker.process_frame(frame, resize_factor, COCO_CLASSES)
        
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
        if output_path and os.path.exists(output_path):
            st.session_state.processed_video_path = output_path
    
    st.success(f"Processing finished in {processing_time:.2f} seconds!")


def set_run_tracking():
    st.session_state.run_tracking = True
    st.session_state.processed_video_path = None

def set_stop_tracking():
    st.session_state.run_tracking = False
    st.session_state.video_source = None
    st.session_state.source_type = None
    st.session_state.is_live_detected = False

# --- UI Layout ---
source_option, uploaded_file, youtube_url = video_source_ui(st.session_state.run_tracking)

detected_live = False
if source_option == "Use a YouTube link" and youtube_url:
    if st.session_state.source_type == "youtube" and st.session_state.video_source == youtube_url:
        detected_live = st.session_state.is_live_detected
    else:
        try:
            detected_live = is_youtube_live(youtube_url)
        except Exception:
            detected_live = False
        st.session_state.is_live_detected = detected_live
else:
    st.session_state.is_live_detected = False

with st.sidebar:
    (model_name, processing_mode, device, class_ids, 
     detection_confidence, iou_threshold, track_activation_threshold, 
     minimum_matching_threshold, lost_track_buffer, resize_factor) = sidebar_ui(COCO_CLASSES, st.session_state.run_tracking, is_live=st.session_state.is_live_detected)

if source_option == "Upload a video file" and uploaded_file:
    if st.session_state.source_type != "file" or (st.session_state.video_source and st.session_state.video_source.getvalue() != uploaded_file.getvalue()):
        st.session_state.video_source = uploaded_file
        st.session_state.source_type = "file"
        st.session_state.processed_video_path = None
        st.session_state.run_tracking = False
        st.session_state.is_live_detected = False
    
    if not st.session_state.run_tracking:
        st.video(st.session_state.video_source, format='video/mp4')
        st.button("Start Tracking", on_click=set_run_tracking, key="start_tracking_file")
    else:
        st.button("⏹️ Stop", on_click=set_stop_tracking, key="stop_tracking_file")

elif source_option == "Use a YouTube link":
    if youtube_url:
        if st.session_state.source_type != "youtube" or st.session_state.video_source != youtube_url:
            st.session_state.video_source = youtube_url
            st.session_state.source_type = "youtube"
            st.session_state.processed_video_path = None
            st.session_state.run_tracking = False
        
        if st.session_state.is_live_detected:
            st.info("This is a live stream. It will be processed in 'Live Stream' mode.")
            st.write("Live Stream mode is enforced for this source.")
        
        if not st.session_state.run_tracking:
            st.button("Start Tracking", on_click=set_run_tracking, key="start_tracking_yt")
        else:
            st.button("⏹️ Stop", on_click=set_stop_tracking, key="stop_tracking_yt")
    else:
        st.info("Please enter a YouTube URL.")
else:
    st.info("Please select a video source to begin.")

if st.session_state.run_tracking and st.session_state.video_source:
    process_video(
        st.session_state.video_source,
        model_name,
        device,
        class_ids,
        detection_confidence,
        iou_threshold,
        track_activation_threshold,
        minimum_matching_threshold,
        lost_track_buffer,
        resize_factor,
        processing_mode,
        st.session_state.source_type
    )

if not st.session_state.run_tracking and st.session_state.processed_video_path and os.path.exists(st.session_state.processed_video_path):
    st.subheader("Results")
    try:
        with open(st.session_state.processed_video_path, "rb") as f:
            video_bytes = f.read()
        st.video(video_bytes, format='video/mp4')
        st.success("Processing finished and previous results are displayed.")
        st.download_button(
            label="📥 Download Processed Video",
            data=video_bytes,
            file_name=os.path.basename(st.session_state.processed_video_path),
            mime="video/mp4",
            key="download_button_result",
            help="Click to download the video with tracking annotations."
        )
    except FileNotFoundError:
        st.error("Processed video not found. Please re-run the tracking.")
        st.session_state.processed_video_path = None