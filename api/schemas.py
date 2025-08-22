from pydantic import BaseModel, Field
from typing import List, Optional

class TrackingParams(BaseModel):
    model_name: Optional[str] = Field("yolov8n.pt", description="The YOLO model file to use for object detection.")
    device: Optional[str] = Field("cpu", description="The processing device ('cuda' or 'cpu').")
    class_names: Optional[List[str]] = Field(None, description="List of COCO class names to track (e.g., ['person', 'car']). If None, all classes will be tracked.")
    detection_confidence: Optional[float] = Field(0.4, ge=0.0, le=1.0)
    iou_threshold: Optional[float] = Field(0.5, ge=0.0, le=1.0)
    track_activation_threshold: Optional[float] = Field(0.6, ge=0.0, le=1.0)
    minimum_matching_threshold: Optional[float] = Field(0.9, ge=0.0, le=1.0)
    lost_track_buffer: Optional[int] = Field(100, ge=1)
    resize_factor: Optional[float] = Field(0.5, ge=0.1, le=1.0)

class TrackingResult(BaseModel):
    status: str
    message: str
    output_video_path: Optional[str] = None
    processing_time_seconds: Optional[float] = None
    job_id: Optional[str] = None