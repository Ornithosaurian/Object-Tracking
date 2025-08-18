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

def sidebar_ui(COCO_CLASSES):
    st.header("Settings")
    
    available_models = get_available_models()
    model_name = st.selectbox(
        "Choose a YOLO model",
        available_models,
        help="yolov8x.pt is generally more accurate but slower. yolov8n.pt is faster but less accurate.",
        disabled=st.session_state.get('run_tracking', False)
    )
    
    st.subheader("Processing Mode")
    processing_mode = st.radio(
        "Choose how to view the results:",
        ("Save and Download", "Live Stream"),
        disabled=st.session_state.get('run_tracking', False)
    )
    if processing_mode == "Live Stream":
        st.info("⚠️ In Live Stream mode, video controls are not available.")

    use_cuda = st.checkbox("Use CUDA (if available)", value=True, disabled=st.session_state.get('run_tracking', False))
    device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
    if device == "cuda":
        st.info("CUDA is available! Using GPU.")
    else:
        st.warning("CUDA not available or disabled. Using CPU.")
    
    target_classes = st.multiselect(
        "Select objects to track",
        options=list(COCO_CLASSES.values()),
        default=["person", "car"],
        disabled=st.session_state.get('run_tracking', False)
    )
    
    class_ids = [k for k, v in COCO_CLASSES.items() if v in target_classes]
    
    st.subheader("Detection & Tracking Parameters")
    detection_confidence = st.slider("Detection Confidence", 0.0, 1.0, 0.4, 0.05, disabled=st.session_state.get('run_tracking', False))
    iou_threshold = st.slider("Non-Maximum Suppression IOU", 0.0, 1.0, 0.5, 0.05, disabled=st.session_state.get('run_tracking', False))
    
    st.subheader("ByteTrack Specific Settings")
    track_activation_threshold = st.slider("Track Activation Threshold", 0.0, 1.0, 0.6, 0.05, disabled=st.session_state.get('run_tracking', False))
    minimum_matching_threshold = st.slider("Matching Threshold", 0.0, 1.0, 0.9, 0.05, disabled=st.session_state.get('run_tracking', False))
    lost_track_buffer = st.slider("Lost Track Buffer (frames)", 1, 300, 100, 1, disabled=st.session_state.get('run_tracking', False))
    
    st.subheader("Video Processing")
    resize_factor = st.slider("Video Resize Factor", 0.1, 1.0, 0.5, 0.1, disabled=st.session_state.get('run_tracking', False))
    
    return model_name, processing_mode, device, class_ids, detection_confidence, iou_threshold, track_activation_threshold, minimum_matching_threshold, lost_track_buffer, resize_factor