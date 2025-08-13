import streamlit as st
import cv2
import torch
import numpy as np
import os
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# --- Page Configuration and Title ---
st.set_page_config(page_title="Multi-Object Tracking Service (DeepSORT)", layout="wide")
st.title("🚗🚶‍♂️ Multi-Object Tracking with DeepSORT")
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
            help="yolov8x.pt is generally more accurate but slower. yolov8n.pt is faster but less accurate."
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
    
    # --- DeepSORT Settings ---
    st.subheader("DeepSORT Settings")
    confidence_threshold = st.slider("Detection Confidence", 0.0, 1.0, 0.4, 0.05, help="Lower value detects more objects, but increases false positives.")
    iou_threshold = st.slider("Non-Maximum Suppression IOU", 0.0, 1.0, 0.5, 0.05, help="Higher value removes more duplicates.")
    max_age_track = st.slider("Max Age of Track", 1, 100, 30, 1, help="Number of frames to keep a track after it's lost.")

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
        st.button("Start Tracking with DeepSORT", on_click=set_run_tracking)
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
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            st.session_state.run_tracking = False
            st.stop()

        tracker = DeepSort(max_age=max_age_track, n_init=10, embedder_model_name='mobilenetv2_x1_0_in1k', nms_max_overlap=iou_threshold)

        start_time = time.time()
        
        st.session_state.progress_bar_placeholder = st.empty()
        progress_bar = st.session_state.progress_bar_placeholder.progress(0.0, text="Processing frames...")
        
        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            resized_frame = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)

            results = model(resized_frame, conf=confidence_threshold, iou=iou_threshold, classes=class_ids, verbose=False)
            
            detections_for_deepsort = []
            if results and results[0]:
                for box in results[0].boxes:
                    bbox = box.xyxy[0].tolist()
                    conf = box.conf[0].item()
                    
                    x1, y1, x2, y2 = map(int, bbox)
                    
                    x1_orig = int(x1 / resize_factor)
                    y1_orig = int(y1 / resize_factor)
                    x2_orig = int(x2 / resize_factor)
                    y2_orig = int(y2 / resize_factor)
                    
                    w = x2_orig - x1_orig
                    h = y2_orig - y1_orig
                    
                    if w > 0 and h > 0:
                        detections_for_deepsort.append(([x1_orig, y1_orig, w, h], conf, ''))

            tracks = tracker.update_tracks(detections_for_deepsort, frame=frame)
            
            for track in tracks:
                if not track.is_confirmed():
                    continue
                
                track_id = track.track_id
                ltrb = track.to_ltrb()
                
                x1, y1, x2, y2 = map(int, ltrb)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"ID: {track_id}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )
            
            out.write(frame)
            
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
            os.remove(temp_video_path)
        else:
            st.error("Error: Processed video file was not created successfully.")
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
                