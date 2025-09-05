from inference.customization import CustomModel
from ultralytics.trackers.byte_tracker import BYTETracker
from types import SimpleNamespace
from video_utils import get_video_properties
import torch
import os
from ultralytics.utils import ThreadingLocked
from dotenv import load_dotenv
load_dotenv()

class SegmentationProcessor:

    def __init__(self, model_path, classes, confidences_threshold, img_size, iou_threshold, device, verbose, stride):
        self.model = CustomModel(model_path)
        self.model.eval()
        self.model.fuse()
        self.model.to(device)
        self.classes = classes
        self.verbose = verbose
        self.confidences_threshold = confidences_threshold
        self.img_size = img_size
        self.iou_threshold = iou_threshold
        self.device = device

        # Configuración del tracker ByteTrack
        video_props = get_video_properties()
        frame_rate = video_props["fps"] // stride
        
        tracker_args = SimpleNamespace(
            tracker_type="bytetrack",
            track_high_thresh=0.05,      # Detect even low-confidence objects
            track_low_thresh=0.01,       # Allow very low-confidence detections to be considered
            new_track_thresh=0.7,        # Require higher confidence for new tracks to reduce false positives
            match_thresh=0.2,            # More permissive matching for re-identification
            track_buffer=int(6*frame_rate), # Longer buffer to recover from occlusions
            fuse_score=True,             # Fuse detection and track scores for stability
            mot20=True,                  # Use MOT20 settings for crowded/complex scenes
        )
        self.tracker = BYTETracker(tracker_args, frame_rate=frame_rate)

    @ThreadingLocked()
    def seg_callback(self, frames, indexes):
        with torch.no_grad():
            return self.model.predict(
                frames,
                classes=self.classes,
                conf=min(self.confidences_threshold.values()),
                confidences=self.confidences_threshold,
                device=self.device,
                imgsz=self.img_size,
                iou=self.iou_threshold,
                batch=len(frames),
                stream=False,
                retina_masks=False,
                verbose=self.verbose,
                half=self.device == 'cuda:0',
                # int8=self.device == 'cuda:0',
            )
            

