import streamlit as st
import requests
import os

API_INTERNAL = os.environ.get("API_INTERNAL_URL", "http://fastapi:8000")
API_PUBLIC = os.environ.get("API_PUBLIC_URL", "http://localhost:8000")

@st.cache_data(ttl=3600)
def get_api_device_info():
    try:
        response = requests.get(f"{API_INTERNAL}/info", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect to FastAPI. Please ensure the backend is running. Error: {e}")
        return {"device": "cpu"}

@st.cache_data(ttl=3600)
def get_available_models():
    try:
        resp = requests.get(f"{API_INTERNAL}/models", timeout=3)
        if resp.status_code == 200:
            return resp.json().get("models", [])
    except Exception:
        pass
    return ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8x.pt"]

def check_is_live(youtube_url: str, timeout: float = 5.0) -> bool:
    try:
        resp = requests.get(f"{API_INTERNAL}/is_live/", params={"youtube_url": youtube_url}, timeout=timeout)
        if resp.status_code == 200:
            j = resp.json()
            return bool(j.get("is_live", False))
    except Exception:
        return False
    return False

def video_source_ui(is_running):
    st.subheader("Video Source")
    source_option = st.radio(
        "Choose video source:",
        ("Upload a video file", "Use a YouTube link"),
        disabled=is_running
    )

    uploaded_file = None
    youtube_url = None

    if source_option == "Upload a video file":
        uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "mov"], disabled=is_running)
    elif source_option == "Use a YouTube link":
        youtube_url = st.text_input("Enter YouTube video or live stream URL:", disabled=is_running)
        
    return source_option, uploaded_file, youtube_url

def sidebar_ui(COCO_CLASSES, is_running, is_live=False):
    st.header("Settings")
    
    available_models = get_available_models()
    model_name = st.selectbox(
        "Choose a YOLO model",
        available_models,
        help="yolov8x.pt is generally more accurate but slower. yolov8n.pt is faster but less accurate.",
        disabled=is_running
    )

    api_info = get_api_device_info()
    api_device = api_info.get("device", "cpu")

    st.subheader("Processing Mode")
    if is_live:
        st.info("Detected YouTube live — Live Stream mode is enforced for this source.")
        st.radio(
            "Choose how to view the results:",
            ("Save and Download", "Live Stream"),
            index=1, disabled=True,
            key="processing_mode_live"
        )
        processing_mode = "Live Stream"
    else:
        processing_mode = st.radio(
            "Choose how to view the results:",
            ("Save and Download", "Live Stream"),
            help="""
        **Save and Download**: The entire video is processed and saved as a file.
        **Live Stream**: The video is processed frame by frame and displayed in real-time.
        """,
            disabled=is_running,
            key="processing_mode_regular"
        )
        if processing_mode == "Live Stream":
            st.info("⚠️ In Live Stream mode, video controls are not available.")

    use_cuda_checkbox = st.checkbox("Use CUDA", value=(api_device == "cuda"), disabled=(is_running or api_device == "cpu"))
    device = "cuda" if use_cuda_checkbox and api_device == "cuda" else "cpu"
    
    if api_device == "cuda":
        st.success("✅ CUDA is available on the backend! Using GPU.")
    else:
        st.warning("⚠️ CUDA not available on backend. Using CPU.")

    target_classes = st.multiselect(
        "Select objects to track",
        options=list(COCO_CLASSES.values()),
        default=["person", "car"],
        help="Select which types of objects you want to detect and track. Defaults to 'person' and 'car'.",
        disabled=is_running
    )
    
    st.subheader("Detection & Tracking Parameters")
    detection_confidence = st.slider(
        "Detection Confidence", 
        0.0, 1.0, 0.4, 0.05, 
        help="Lower value detects more objects (potentially noise), higher value is more selective.", 
        disabled=is_running
    )
    iou_threshold = st.slider(
        "Non-Maximum Suppression IOU", 
        0.0, 1.0, 0.5, 0.05, 
        help="Controls how much overlapping bounding boxes are suppressed. Lower values lead to fewer overlapping boxes.", 
        disabled=is_running
    )
    
    st.subheader("ByteTrack Specific Settings")
    track_activation_threshold = st.slider(
        "Track Activation Threshold", 
        0.0, 1.0, 0.6, 0.05, 
        help="Minimum confidence for a new detection to become a new track.", 
        disabled=is_running
    )
    minimum_matching_threshold = st.slider(
        "Matching Threshold", 
        0.0, 1.0, 0.9, 0.05, 
        help="IOU threshold for matching a new detection with an existing track. Higher values require a better match.", 
        disabled=is_running
    )
    lost_track_buffer = st.slider(
        "Lost Track Buffer (frames)", 
        1, 300, 100, 1, 
        help="Number of frames a track can be 'lost' (occluded) before being removed. Increase this for better handling of occlusions.", 
        disabled=is_running
    )
    
    st.subheader("Video Processing")
    resize_factor = st.slider(
        "Video Resize Factor", 
        0.1, 1.0, 0.5, 0.1, 
        help="Reduces video size for faster processing. Bounding boxes are scaled back to original size. A value of 1.0 means no resizing.", 
        disabled=is_running
    )
    
    return model_name, processing_mode, device, target_classes, detection_confidence, iou_threshold, track_activation_threshold, minimum_matching_threshold, lost_track_buffer, resize_factor