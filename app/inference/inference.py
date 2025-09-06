import time
import torch
from video_utils import callback_video, get_video_properties, get_video_frames_by_idx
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


    def get_estimated_seconds_remaining(self):
        def process_dummy_frame(frame):
            # Procesar homografía
            results = self.segmentation_processor.predict(frame)
            for result in results:
                self.homography_processor.infer_keypoints(result.orig_img)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        WARMUP_FRAMES = 3
        ESTIMATED_TIME_FRAMES = 10
        total_frames = get_video_properties()["total_frames"]

        # Warmup
        warmup_stride = total_frames // WARMUP_FRAMES
        callback_video(callback=process_dummy_frame, stride=warmup_stride)
        
        # Compute estimated time remaining
        etr_stride = total_frames // ESTIMATED_TIME_FRAMES
        start_time = time.time()
        callback_video(callback=process_dummy_frame, stride=etr_stride)
        end_time = time.time()
        return (end_time - start_time) / ESTIMATED_TIME_FRAMES * (total_frames/self.args.stride)

    def inference(self):
        from tqdm import tqdm
        import torch
        props = get_video_properties()
        total_frames =  props['total_frames'] // self.args.stride
        results = self.segmentation_processor.predict(props['path'])

        idx = 0
        with tqdm(total=total_frames, desc="Processing frames", unit="frame") as pbar:
            for result in results:
                # print(result.boxes.data)
                self.homography_processor.process_frame([result.orig_img], [idx])
                if self.inference_callback is not None:
                    self.inference_callback(
                        result,
                        idx
                    )
                idx += 1
                pbar.update(1)

                if torch.cuda.is_available() and idx % 10 == 0:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()

