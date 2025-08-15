import streamlit as st
import cv2
import torch
import numpy as np
import os
import time
from ultralytics import YOLO
import supervision as sv
import tempfile
import io

# --- Page Configuration and Title ---
st.set_page_config(page_title="Multi-Object Tracking Service (ByteTrack)", layout="wide")
st.title("🚗🚶‍♂️ Multi-Object Tracking with ByteTrack")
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
    model_name = st.selectbox(
        "Choose a YOLO model",
        available_models,
        help="yolov8x.pt is generally more accurate but slower. yolov8n.pt is faster but less accurate. For better detection, try yolov8x.pt.",
        disabled=st.session_state.get('run_tracking', False)
    )
    
    st.subheader("Processing Mode")
    processing_mode = st.radio(
        "Choose how to view the results:",
        ("Save and Download", "Live Stream"),
        help="""
        **Save and Download**: The entire video is processed and saved as a file. After processing, you can download the video and navigate freely (rewind, fast-forward).
        **Live Stream**: The video is processed frame by frame and displayed in real-time. This mode is faster for viewing but has no video player controls.
        """,
        disabled=st.session_state.get('run_tracking', False)
    )
    st.info("⚠️ In Live Stream mode, video controls are not available.")
    
    use_cuda = st.checkbox("Use CUDA (if available)", value=True, disabled=st.session_state.get('run_tracking', False))
    device = "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
    if device == "cuda":
        st.info("CUDA is available! Using GPU for faster processing.")
    else:
        st.warning("CUDA is not available or disabled. Using CPU.")
        
    target_classes = st.multiselect(
        "Select objects to track",
        options=list(COCO_CLASSES.values()),
        default=["person", "car"],
        disabled=st.session_state.get('run_tracking', False)
    )
    
    class_ids = [k for k, v in COCO_CLASSES.items() if v in target_classes]
    
    # --- Tracking Settings ---
    st.subheader("Detection & Tracking Parameters")
    detection_confidence = st.slider("Detection Confidence", 0.0, 1.0, 0.4, 0.05, help="Lower value detects more objects (potentially noise), higher value is more selective.", disabled=st.session_state.get('run_tracking', False))
    iou_threshold = st.slider("Non-Maximum Suppression IOU", 0.0, 1.0, 0.5, 0.05, help="Controls how much overlapping bounding boxes are suppressed.", disabled=st.session_state.get('run_tracking', False))
    
    st.subheader("ByteTrack Specific Settings")
    track_activation_threshold = st.slider("Track Activation Threshold", 0.0, 1.0, 0.6, 0.05, help="Minimum confidence for a new detection to become a new track.", disabled=st.session_state.get('run_tracking', False))
    minimum_matching_threshold = st.slider("Matching Threshold", 0.0, 1.0, 0.9, 0.05, help="IOU threshold for matching a new detection with an existing track.", disabled=st.session_state.get('run_tracking', False))
    lost_track_buffer = st.slider("Lost Track Buffer (frames)", 1, 300, 100, 1, help="Number of frames a track can be 'lost' before being removed. Increase this for better handling of occlusions.", disabled=st.session_state.get('run_tracking', False))
    
    st.subheader("Video Processing")
    resize_factor = st.slider("Video Resize Factor", 0.1, 1.0, 0.5, 0.1, help="Reduces video size for faster processing. Bounding boxes are scaled back to original size.", disabled=st.session_state.get('run_tracking', False))

# --- Main Application Logic ---
st.header("Video Upload and Processing")

uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "mov"])

if "uploaded_file_bytes" not in st.session_state:
    st.session_state.uploaded_file_bytes = None
if "processed_video_path" not in st.session_state:
    st.session_state.processed_video_path = None
if "run_tracking" not in st.session_state:
    st.session_state.run_tracking = False

def set_run_tracking():
    st.session_state.run_tracking = True
    st.session_state.processed_video_path = None

if uploaded_file is None:
    st.info("Upload a video and click 'Start Tracking' to begin.")
else:
    if st.session_state.uploaded_file_bytes != uploaded_file.getvalue():
        st.session_state.uploaded_file_bytes = uploaded_file.getvalue()
        st.session_state.processed_video_path = None
        st.session_state.run_tracking = False

    if not st.session_state.run_tracking:
        st.video(st.session_state.uploaded_file_bytes, format='video/mp4')
        st.button("Start Tracking", on_click=set_run_tracking)
    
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

@st.cache_resource
def load_model(model_path, device_name):
    return YOLO(model_path).to(device_name)

if st.session_state.run_tracking:
    if uploaded_file is None:
        st.error("Processing stopped: The uploaded video file was removed.")
        st.session_state.run_tracking = False
        st.stop()
    
    with st.spinner(f"Loading {model_name}..."):
        model_full_path = os.path.join("models", model_name)
        model = load_model(model_full_path, device)
    st.success("Model loaded successfully!")
    
    unique_id = int(time.time())
    temp_video_path = os.path.join(tempfile.gettempdir(), f"input_{unique_id}_{os.path.basename(uploaded_file.name)}")
    
    with open(temp_video_path, "wb") as f:
        f.write(st.session_state.uploaded_file_bytes)
    
    cap = cv2.VideoCapture(temp_video_path)
    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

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
    if processing_mode == "Save and Download":
        progress_bar_placeholder = st.empty()
        progress_bar = progress_bar_placeholder.progress(0.0, text="Processing frames...")
        temp_output_path = os.path.join(tempfile.gettempdir(), f"output_{unique_id}_{os.path.basename(uploaded_file.name)}")
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(temp_output_path, fourcc, fps, (original_width, original_height))
        if not out.isOpened():
            st.error("Error: Could not initialize VideoWriter. Please ensure the OpenH264 library is installed and available.")
            cap.release()
            os.remove(temp_video_path)
            st.session_state.run_tracking = False
            st.stop()
    
    if processing_mode == "Live Stream":
        video_placeholder = st.empty()

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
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
            out.write(annotated_frame)
            if total_frames > 0:
                frame_count += 1
                progress = frame_count / total_frames
                progress_bar.progress(progress, text=f"Processing frames... {frame_count}/{total_frames} ({progress*100:.1f}%)")
        
        elif processing_mode == "Live Stream":
            _, buffer = cv2.imencode('.jpeg', annotated_frame)
            video_bytes_io = io.BytesIO(buffer.tobytes())
            video_placeholder.image(video_bytes_io, channels="BGR", use_container_width=True)

    cap.release()
    if processing_mode == "Save and Download":
        out.release()
        if progress_bar_placeholder:
            progress_bar_placeholder.empty()

    end_time = time.time()
    processing_time = end_time - start_time
    
    st.session_state.run_tracking = False

    st.subheader("Processing complete!")
    if processing_mode == "Save and Download":
        st.success(f"Processing finished in {processing_time:.2f} seconds!")
        if os.path.exists(temp_output_path):
            with open(temp_output_path, "rb") as f:
                st.video(f.read(), format='video/mp4')
            st.download_button(
                label="📥 Download Processed Video",
                data=open(temp_output_path, "rb").read(),
                file_name=os.path.basename(temp_output_path),
                mime="video/mp4",
                help="Click to download the video with tracking annotations."
            )
            try:
                os.remove(temp_output_path)
            except Exception as e:
                st.warning(f"Could not remove temporary output file: {e}")
    
    elif processing_mode == "Live Stream":
        st.success(f"Live stream finished in {processing_time:.2f} seconds!")
        
    try:
        os.remove(temp_video_path)
    except Exception as e:
        st.warning(f"Could not remove temporary input file: {e}")