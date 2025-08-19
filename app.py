import streamlit as st
import os
from modules.ui_elements import sidebar_ui
from modules.core_logic import process_video
from coco_classes import COCO_CLASSES

# --- Page Configuration and Title ---
st.set_page_config(page_title="Multi-Object Tracking Service (ByteTrack)", layout="wide")
st.title("🚗🚶‍♂️ Multi-Object Tracking with ByteTrack")
st.write("Upload a video and start tracking objects!")

# --- Session State Initialization ---
if "uploaded_file_bytes" not in st.session_state:
    st.session_state.uploaded_file_bytes = None
if "processed_video_path" not in st.session_state:
    st.session_state.processed_video_path = None
if "run_tracking" not in st.session_state:
    st.session_state.run_tracking = False

def set_run_tracking():
    st.session_state.run_tracking = True
    st.session_state.processed_video_path = None

def set_stop_tracking():
    st.session_state.run_tracking = False

# --- UI elements in sidebar ---
with st.sidebar:
    (model_name, processing_mode, device, class_ids, 
     detection_confidence, iou_threshold, track_activation_threshold, 
     minimum_matching_threshold, lost_track_buffer, resize_factor) = sidebar_ui(COCO_CLASSES)

# --- Main UI ---
st.header("Video Upload and Processing")

uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "mov"])

if uploaded_file is None:
    st.info("Upload a video and click 'Start Tracking' to begin.")
else:
    if st.session_state.uploaded_file_bytes is None or st.session_state.uploaded_file_bytes.getvalue() != uploaded_file.getvalue():
        st.session_state.uploaded_file_bytes = uploaded_file
        st.session_state.processed_video_path = None
        st.session_state.run_tracking = False

    if not st.session_state.run_tracking:
        st.video(st.session_state.uploaded_file_bytes, format='video/mp4')
        st.button("Start Tracking", on_click=set_run_tracking)
    else:
        st.button("⏹️ Stop", on_click=set_stop_tracking)
    
    if processing_mode == "Save and Download" and st.session_state.processed_video_path and os.path.exists(st.session_state.processed_video_path):
        st.subheader("Results")
        try:
            with open(st.session_state.processed_video_path, "rb") as f:
                video_bytes = f.read()
            st.video(video_bytes, format='video/mp4')
            st.success("Previous results are displayed.")
            st.download_button(
                label="📥 Download Processed Video",
                data=video_bytes,
                file_name=os.path.basename(st.session_state.processed_video_path),
                mime="video/mp4",
                help="Click to download the video with tracking annotations."
            )
        except FileNotFoundError:
            st.error("Processed video not found. Please re-run the tracking.")
            st.session_state.processed_video_path = None

if st.session_state.run_tracking:
    process_video(
        st.session_state.uploaded_file_bytes,
        model_name,
        device,
        class_ids,
        detection_confidence,
        iou_threshold,
        track_activation_threshold,
        minimum_matching_threshold,
        lost_track_buffer,
        resize_factor,
        processing_mode
    )