from video_utils import get_video_properties
from inference.segmentation import SegmentationProcessor
from inference.keypoint import KeypointProcessor
from types import SimpleNamespace

VERBOSE = False

class InferenceManager:
    def __init__(self, args: SimpleNamespace):
        required_args = [
            'seg_model_path', 'seg_classes', 'seg_confidences', 'max_dets', 'seg_img_size',
            'iou_threshold', 'device', 'stride', 'kp_model_path', 'kp_confidence', 'kp_img_size'
        ]
        for arg in required_args:
            if not hasattr(args, arg):
                raise ValueError(f"Missing required argument: {arg}")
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
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    def set_video(self, video_path: str):
        self.segmentation_processor.set_video(video_path)
        self.homography_processor.set_video(video_path)