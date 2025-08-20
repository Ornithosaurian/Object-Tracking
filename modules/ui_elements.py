import streamlit as st
import torch
import os

def get_available_models(models_dir="models"):
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        st.warning(f"The '{models_dir}' folder was not found. Created a new one. Please add your YOLO models here.")
        return []

    model_files = [f for f in os.listdir(models_dir) if f.endswith(".pt")]
    if not model_files:
        st.warning(f"No YOLO models found in the '{models_dir}' folder. Please download models like yolov8n.pt or yolov8x.pt and add them.")
    return model_files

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
    """
    is_live: якщо True — це точно детектований YouTube live, тому примусово встановлюємо
             режим 'Live Stream' і блокуємо перемикання на 'Save and Download'.
    """
    st.header("Settings")
    
    available_models = get_available_models()
    model_name = st.selectbox(
        "Choose a YOLO model",
        available_models,
        help="yolov8x.pt is generally more accurate but slower. yolov8n.pt is faster but less accurate.",
        disabled=is_running
    )
    
    st.subheader("Processing Mode")
    if is_live:
        # Якщо це детектований live — примусово Live Stream і заборона перемикатися
        st.info("Detected YouTube live — Live Stream mode is enforced for this source.")
        # Показуємо селектор, але вимкнений і з встановленим Live Stream
        processing_mode = "Live Stream"
        st.radio("Choose how to view the results:", ("Save and Download", "Live Stream"),
                 index=1, disabled=True)
    else:
        processing_mode = st.radio(
            "Choose how to view the results:",
            ("Save and Download", "Live Stream"),
            disabled=is_running
        )
        if processing_mode == "Live Stream":
            st.info("⚠️ In Live Stream mode, video controls are not available.")

    use_cuda = st.checkbox("Use CUDA (if available)", value=True, disabled=is_running)
    device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
    if device == "cuda":
        st.info("CUDA is available! Using GPU.")
    else:
        st.warning("CUDA not available or disabled. Using CPU.")
    
    target_classes = st.multiselect(
        "Select objects to track",
        options=list(COCO_CLASSES.values()),
        default=["person", "car"],
        disabled=is_running
    )
    
    class_ids = [k for k, v in COCO_CLASSES.items() if v in target_classes]
    
    st.subheader("Detection & Tracking Parameters")
    detection_confidence = st.slider("Detection Confidence", 0.0, 1.0, 0.4, 0.05, disabled=is_running)
    iou_threshold = st.slider("Non-Maximum Suppression IOU", 0.0, 1.0, 0.5, 0.05, disabled=is_running)
    
    st.subheader("ByteTrack Specific Settings")
    track_activation_threshold = st.slider("Track Activation Threshold", 0.0, 1.0, 0.6, 0.05, disabled=is_running)
    minimum_matching_threshold = st.slider("Matching Threshold", 0.0, 1.0, 0.9, 0.05, disabled=is_running)
    lost_track_buffer = st.slider("Lost Track Buffer (frames)", 1, 300, 100, 1, disabled=is_running)
    
    st.subheader("Video Processing")
    resize_factor = st.slider("Video Resize Factor", 0.1, 1.0, 0.5, 0.1, disabled=is_running)
    
    return model_name, processing_mode, device, class_ids, detection_confidence, iou_threshold, track_activation_threshold, minimum_matching_threshold, lost_track_buffer, resize_factor
