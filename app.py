import streamlit as st
import os
from modules.ui_elements import sidebar_ui, video_source_ui
from modules.core_logic import process_video
from coco_classes import COCO_CLASSES
from modules.youtube_utils import is_youtube_live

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

def set_run_tracking():
    st.session_state.run_tracking = True
    st.session_state.processed_video_path = None

def set_stop_tracking():
    st.session_state.run_tracking = False
    st.session_state.video_source = None
    st.session_state.source_type = None
    st.session_state.is_live_detected = False

# --- First: Video Source UI ---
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

# --- Then: Sidebar UI (pass is_live flag) ---
with st.sidebar:
    (model_name, processing_mode, device, class_ids, 
     detection_confidence, iou_threshold, track_activation_threshold, 
     minimum_matching_threshold, lost_track_buffer, resize_factor) = sidebar_ui(COCO_CLASSES, st.session_state.run_tracking, is_live=st.session_state.is_live_detected)

# --- Main UI logic ---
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
