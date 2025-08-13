import streamlit as st
import cv2
import torch
import numpy as np
import os
import time
from ultralytics import YOLO
import supervision as sv

# --- Page Configuration and Title ---
st.set_page_config(page_title="Multi-Object Tracking Service (ByteTRACK)", layout="wide")
st.title("🚗🚶‍♂️ Multi-Object Tracking with ByteTRACK")
st.write("Upload a video and start tracking objects!")

# --- Helper Functions ---
@st.cache_resource
def get_available_models(models_dir="models"):
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        st.warning(f"The '{models_dir}' folder was not found. Created a new one. Please add your YOLO models here.")
        return []

    model_files = [f for f in os.listdir(models_dir) if f.endswith(".pt")]
    if not model_files:
        st.warning(f"No YOLO models found in the '{models_dir}' folder. Please download models like yolov8n.pt or yolov8x.pt and add them.")
    return model_files

# --- Full COCO class names and IDs ---
COCO_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus',
    6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant',
    11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat',
    16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear',
    22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag',
    27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard',
    32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove',
    36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle',
    40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon',
    45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange',
    50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut',
    55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed',
    60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse',
    65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven',
    70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock',
    75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'
}

# --- UI Sidebar for Settings ---
with st.sidebar:
    st.header("Settings")
    
    available_models = get_available_models()
    if available_models:
        model_name = st.selectbox(
            "Choose a YOLO model",
            available_models,
            help="yolov8x.pt is generally more accurate but slower. yolov8n.pt is faster but less accurate. For better detection, try yolov8x.pt."
        )
    else:
        st.error("No models available. Please add a .pt file to the 'models' folder.")
        st.stop()
        
    use_cuda = st.checkbox("Use CUDA (if available)", value=True)
    device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
    if device == "cuda":
        st.info("CUDA is available! Using GPU for faster processing.")
    else:
        st.warning("CUDA is not available or disabled. Using CPU.")
        
    target_classes = st.multiselect(
        "Select objects to track",
        options=list(COCO_CLASSES.values()),
        default=["person", "car"]
    )
    
    class_ids = [k for k, v in COCO_CLASSES.items() if v in target_classes]
    
    # --- Tracking Settings ---
    st.subheader("Tracking Settings")
    detection_confidence = st.slider("Detection Confidence", 0.0, 1.0, 0.4, 0.05, help="Lower value detects more objects, but increases false positives.")
    iou_threshold = st.slider("Non-Maximum Suppression IOU", 0.0, 1.0, 0.5, 0.05, help="Higher value removes more duplicates.")
    
    # ByteTrack parameters
    st.subheader("ByteTrack Settings")
    track_thresh = st.slider("Track Threshold", 0.0, 1.0, 0.6, 0.05, help="The confidence threshold for tracking. Higher value makes tracking more strict.")
    match_thresh = st.slider("Match Threshold", 0.0, 1.0, 0.9, 0.05, help="The IOU threshold for matching tracked objects to new detections.")
    
    st.subheader("Video Processing")
    resize_factor = st.slider("Video Resize Factor", 0.1, 1.0, 0.5, 0.1, help="Reduces video size for faster processing. Bounding boxes are scaled back to original size.")

# --- Main Application Logic ---
st.header("Video Upload and Processing")

uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "mov"])

if uploaded_file is not None:
    if "uploaded_file_bytes" not in st.session_state:
        st.session_state.uploaded_file_bytes = None
    if "processed_video_path" not in st.session_state:
        st.session_state.processed_video_path = None
    if "run_tracking" not in st.session_state:
        st.session_state.run_tracking = False

    if st.session_state.uploaded_file_bytes != uploaded_file.getvalue():
        st.session_state.uploaded_file_bytes = uploaded_file.getvalue()
        st.session_state.processed_video_path = None
        st.session_state.run_tracking = False
        if st.session_state.processed_video_path and os.path.exists(st.session_state.processed_video_path):
            os.remove(st.session_state.processed_video_path)

    st.video(st.session_state.uploaded_file_bytes, format='video/mp4')

    def set_run_tracking():
        st.session_state.run_tracking = True
        st.session_state.processed_video_path = None

    col1, col2 = st.columns(2)
    with col1:
        st.button("Start Tracking", on_click=set_run_tracking)
    with col2:
        if st.session_state.processed_video_path and os.path.exists(st.session_state.processed_video_path):
            try:
                st.subheader("Results")
                with open(st.session_state.processed_video_path, "rb") as f:
                    st.video(f.read(), format='video/mp4')
                st.success("Previous results are displayed. Click 'Start Tracking' to re-run.")
            except FileNotFoundError:
                st.error("Processed video not found. Please re-run the tracking.")
                st.session_state.processed_video_path = None
        else:
            st.info("Upload a video and click 'Start Tracking' to begin.")

    @st.cache_resource
    def load_model(model_path, device_name):
        return YOLO(model_path).to(device_name)

    if st.session_state.run_tracking:
        with st.spinner(f"Loading {model_name}..."):
            model_full_path = os.path.join("models", model_name)
            model = load_model(model_full_path, device)
        st.success("Model loaded successfully!")
        
        st.info("Processing video...")
        
        temp_dir = "temp"
        os.makedirs(temp_dir, exist_ok=True)
        temp_video_path = os.path.join(temp_dir, uploaded_file.name)
        
        with open(temp_video_path, "wb") as f:
            f.write(st.session_state.uploaded_file_bytes)
        
        cap = cv2.VideoCapture(temp_video_path)
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))

        resized_width = int(original_width * resize_factor)
        resized_height = int(original_height * resize_factor)
        
        results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)
        temp_output_path = os.path.join(results_dir, f"output_{int(time.time())}_{uploaded_file.name}")
        
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(temp_output_path, fourcc, fps, (original_width, original_height))
        
        if not out.isOpened():
            st.error(
                "Error: Could not initialize VideoWriter. "
                "This might be due to a missing or incompatible codec. "
                "Please ensure the OpenH264 library is installed and available."
            )
            cap.release()
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            st.session_state.run_tracking = False
            st.stop()
            
        tracker = sv.ByteTrack(
            frame_rate=fps, 
            track_activation_threshold=track_thresh, 
            minimum_matching_threshold=match_thresh
        )
        box_annotator = sv.BoxAnnotator()
        label_annotator = sv.LabelAnnotator()

        start_time = time.time()
        
        st.session_state.progress_bar_placeholder = st.empty()
        progress_bar = st.session_state.progress_bar_placeholder.progress(0.0, text="Processing frames...")
        
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            resized_frame = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

            results = model(resized_frame, conf=detection_confidence, iou=iou_threshold, classes=class_ids, verbose=False)[0]
            
            detections = sv.Detections.from_ultralytics(results)
            
            tracked_detections = tracker.update_with_detections(detections)
            
            tracked_detections.xyxy = tracked_detections.xyxy * np.array([original_width / resized_width, original_height / resized_height, original_width / resized_width, original_height / resized_height])

            labels = [
                f"ID: {track_id} {COCO_CLASSES.get(class_id, 'Unknown')}"
                for track_id, class_id in zip(tracked_detections.tracker_id, tracked_detections.class_id)
            ]
            
            annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=tracked_detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=tracked_detections, labels=labels)
            
            out.write(annotated_frame)
            
            frame_count += 1
            if total_frames > 0:
                progress = frame_count / total_frames
                progress_bar.progress(progress, text=f"Processing frames... {frame_count}/{total_frames} ({progress*100:.1f}%)")

        cap.release()
        out.release()
        
        progress_bar.progress(1.0, text="Processing complete!")
        end_time = time.time()
        processing_time = end_time - start_time
        
        st.session_state.processed_video_path = temp_output_path
        st.session_state.run_tracking = False
        st.session_state.progress_bar_placeholder.empty()

        st.subheader("Results")
        if os.path.exists(temp_output_path):
            with open(temp_output_path, "rb") as f:
                st.video(f.read(), format='video/mp4')
            st.success(f"Processing finished in {processing_time:.2f} seconds!")
            try:
                if 'cap' in locals() and cap.isOpened():
                    cap.release()
                if os.path.exists(temp_video_path):
                    time.sleep(0.5) 
                    os.remove(temp_video_path)
            except PermissionError as e:
                st.warning(f"Could not remove temporary file: {e}. It will be removed on the next restart.")
        else:
            st.error("Error: Processed video file was not created successfully.")
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)