import numpy as np
import time
import torch
from video_utils import callback_video, get_video_properties
from inference.segmentation import SegmentationProcessor
from inference.keypoint import KeypointProcessor
from types import SimpleNamespace

VERBOSE = False

class InferenceManager:
    def __init__(self, args: SimpleNamespace):
        self.args = args
        self.inference_callback = args.inference_callback if hasattr(args, 'inference_callback') else None
        self.segmentation_processor: SegmentationProcessor = \
                SegmentationProcessor(model_path=args.seg_model_path,
                                        classes=args.seg_classes,
                                        confidences=args.seg_confidences,
                                        max_dets=args.max_dets,
                                        img_size=args.seg_img_size,
                                        iou_threshold=args.iou_threshold,
                                        verbose=VERBOSE,
                                        device=args.device,
                                        stride=args.stride)
        
        self.homography_processor:  KeypointProcessor = \
                KeypointProcessor(model_path=args.kp_model_path,
                                    confidence=args.kp_confidence,
                                    img_size=args.kp_img_size,
                                    verbose=VERBOSE,
                                    device=args.device)  

    def inference(self, video_path: str, progress_callback=None):
        from tqdm import tqdm
        import torch
        props = get_video_properties(video_path=video_path)
        total_frames =  props['total_frames'] // self.args.stride
        results = self.segmentation_processor.predict(video_path)

        idx = 0
        with tqdm(total=total_frames, desc="Processing frames", unit="frame") as pbar:
            for result in results:
                self.homography_processor.process_frame([result.orig_img], [idx])
                if self.inference_callback is not None:
                    self.inference_callback(
                        result,
                        idx
                    )
                if progress_callback is not None:
                    progress_callback(idx, total_frames)
                idx += 1
                pbar.update(1)

                if torch.cuda.is_available() and idx % 30 == 0:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()

    def set_video(self, video_path: str):
        self.segmentation_processor.set_video(video_path)
        self.homography_processor.set_video(video_path)

    def get_processing_time_in_secs(self, video_path: str, stride: int = 3) -> int:

        def process_dummy_frame(frame):
            self.segmentation_processor.predict(frame)
            self.homography_processor.infer_keypoints(frame)
        
        WARMUP_FRAMES = 10
        ESTIMATED_TIME_FRAMES = 30
        total_frames = get_video_properties(video_path)["total_frames"]

        # Warmup
        warmup_stride = total_frames // WARMUP_FRAMES
        callback_video(video_path=video_path, callback=process_dummy_frame, stride=warmup_stride)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        # Compute estimated time remaining
        etr_stride = total_frames // ESTIMATED_TIME_FRAMES
        start_time = time.time()
        callback_video(video_path=video_path, callback=process_dummy_frame, stride=etr_stride)
        end_time = time.time()
        print(f"Time for {ESTIMATED_TIME_FRAMES} frames: {end_time - start_time} seconds")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        return int((end_time - start_time) * (total_frames / ESTIMATED_TIME_FRAMES) / stride)