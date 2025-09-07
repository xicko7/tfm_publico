from tqdm import tqdm
from video_utils import get_video_properties
from inference.segmentation import SegmentationProcessor
from inference.keypoint import KeypointProcessor
from types import SimpleNamespace
import torch
from constants import CLASS_NAMES
from ultralytics.engine.results import Results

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
        self.segmentation_processor.set_video(video_path)
        self.homography_processor.set_video(video_path)
        props = get_video_properties(video_path=video_path)
        total_frames =  props['total_frames'] // self.args.stride
        results = self.segmentation_processor.predict(video_path)

        idx = 0
        with tqdm(total=total_frames, desc="Processing frames", unit="frame") as pbar:
            for result in results:
                self.homography_processor.process_frame([result.orig_img], [idx])
                if self.inference_callback is not None:
                    self.inference_callback(result, idx)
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

    @staticmethod
    def sahi_to_ultralytics_result(sahi_result, frame):
        bboxes = []
        masks = []
        for obj in sahi_result.object_prediction_list:
            x1, y1, x2, y2 = obj.bbox.to_voc_bbox()
            score = obj.score.value
            class_id = obj.category.id
            bboxes.append([x1, y1, x2, y2, score, class_id])
            if hasattr(obj, "mask") and obj.mask is not None:
                masks.append(obj.mask.bool_mask)  # numpy array

        boxes_tensor = torch.tensor(bboxes, dtype=torch.float32) if bboxes else None
        masks_tensor = torch.stack([torch.from_numpy(m) for m in masks]) if masks else None

        result = Results(
            orig_img=frame,
            path=None,
            names={i: name for i, name in enumerate(CLASS_NAMES)},
            boxes=boxes_tensor,
            masks=masks_tensor
        )
        return result