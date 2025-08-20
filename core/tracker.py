import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
import os

class ObjectTracker:
    def __init__(self, model_path: str, device: str, class_ids: list, confidence_threshold: float, iou_threshold: float, track_params: dict):
        """
        Initializes the ObjectTracker with a YOLO model and ByteTrack parameters.
        
        Args:
            model_path (str): Path to the YOLO model file.
            device (str): Processing device ('cuda' or 'cpu').
            class_ids (list): List of class IDs to track.
            confidence_threshold (float): Confidence threshold for detections.
            iou_threshold (float): IOU threshold for Non-Maximum Suppression.
            track_params (dict): Dictionary with ByteTrack specific parameters.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at: {model_path}")
            
        self.model = YOLO(model_path).to(device)
        self.device = device
        self.class_ids = class_ids
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.tracker = sv.ByteTrack(
            frame_rate=track_params.get('frame_rate', 30),
            track_activation_threshold=track_params.get('track_activation_threshold', 0.6),
            minimum_matching_threshold=track_params.get('minimum_matching_threshold', 0.9),
            lost_track_buffer=track_params.get('lost_track_buffer', 100)
        )
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()

    def process_frame(self, frame: np.ndarray, resize_factor: float = 1.0, coco_classes: dict = None):
        """
        Processes a single video frame to detect and track objects.

        Args:
            frame (np.ndarray): The input BGR frame.
            resize_factor (float): Factor to resize the frame before detection.
            coco_classes (dict): Dictionary mapping class IDs to names.
            
        Returns:
            tuple: A tuple containing the annotated frame and a Detections object.
        """
        original_height, original_width = frame.shape[:2]
        
        resized_width = int(original_width * resize_factor)
        resized_height = int(original_height * resize_factor)
        
        resized_frame = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
        
        results = self.model(resized_frame, conf=self.confidence_threshold, iou=self.iou_threshold, classes=self.class_ids, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        tracked_detections = self.tracker.update_with_detections(detections)
        
        tracked_detections.xyxy = tracked_detections.xyxy * np.array([original_width / resized_width, original_height / resized_height, original_width / resized_width, original_height / resized_height])
        
        labels = [
            f"ID: {track_id} {coco_classes.get(class_id, 'Unknown')}"
            for track_id, class_id in zip(tracked_detections.tracker_id, tracked_detections.class_id)
        ]

        annotated_frame = self.box_annotator.annotate(scene=frame.copy(), detections=tracked_detections)
        annotated_frame = self.label_annotator.annotate(scene=annotated_frame, detections=tracked_detections, labels=labels)
        
        return annotated_frame, tracked_detections