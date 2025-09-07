import os
import time
import yaml
from constants import CLASS_NAMES
from sahi.predict import get_sliced_prediction
from sahi import AutoDetectionModel
from ultralytics.engine.results import Results
from types import SimpleNamespace
from pathlib import Path

import torch
import numpy as np
import torchvision

from dotenv import load_dotenv

from typing import Any, Dict, Optional, Union

from ultralytics.models import yolo
from ultralytics.engine.model import Model
from ultralytics.engine.results import Boxes
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils.ops import xywh2xyxy, nms_rotated, convert_torch2numpy_batch

from video_utils import get_video_properties, video_processing

load_dotenv()

class SegmentationProcessor:

    def __init__(self, model_path, classes, confidences, max_dets, img_size, iou_threshold, device, verbose, stride):
        self.confidences = list(confidences.values()) if isinstance(confidences, dict) else confidences
        self.model = SegmentationProcessor.AVFSSegModel(
            model_path,
            per_class_conf=self.confidences,
            per_class_max_det=list(max_dets.values()) if isinstance(max_dets, dict) else max_dets
        )
        self.model.eval()
        self.model.fuse()
        self.model.to(device)
        self.classes = classes
        self.verbose = verbose
        self.img_size = img_size
        self.iou_threshold = iou_threshold
        self.device = device
        self.stride = stride
        self.current_res = None
        self.sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model=self.model,
            confidence_threshold=max(0.1, min(self.confidences)),
            image_size=img_size,
            device=device,
        )

    def set_video(self, video_path):
        video_props = get_video_properties(video_path)
        frame_rate = video_props["fps"]
        
        with open(os.getenv("TRACKER_PATH"), "r") as f:
            tracker_config = SimpleNamespace(**yaml.safe_load(f))
            self.tracker = BYTETracker(tracker_config, frame_rate=frame_rate)
            self.tracker.update
    
    def _frame_prediction(self, frame):
        result = self.model.predict(
                source=frame,
                classes=self.classes,
                conf=min(self.confidences),
                device=self.device,
                imgsz=self.img_size,
                iou=self.iou_threshold,
                batch=1,
                vid_stride=1,
                stream=False,
                retina_masks=False,
                verbose=self.verbose,
            )[0]
        result = self.track_detections(result)
        return result
    
    def _sahi_frame_prediction(self, frame):
        NUM_SLICES=9
        w, h = frame.shape[1], frame.shape[0]
        if NUM_SLICES > 5: # 6 slices
            slice_height = int(h//1.5)
            slice_width = int(w//2)
            overlap_height_ratio = 0.2
            overlap_width_ratio = 0.25
        elif NUM_SLICES > 3: # 4 slices
            slice_height = int(h // 1.5) 
            slice_width = int(w // 1.5)
            overlap_height_ratio = 0.2
            overlap_width_ratio = 0.2
        else: # 2 slices
            slice_height = h
            slice_width = int(w // 1.5)
            overlap_height_ratio = 0
            overlap_width_ratio = 0.2

        result = get_sliced_prediction(
                frame,
                detection_model=self.sahi_model,
                slice_height=slice_height,
                slice_width=slice_width,
                overlap_height_ratio=overlap_height_ratio,
                overlap_width_ratio=overlap_width_ratio,
                postprocess_type="NMM",
                postprocess_match_metric="IOU",
                postprocess_match_threshold=self.iou_threshold,
                verbose=0 if not self.verbose else 2,
            )
        result = SegmentationProcessor.sahi_to_ultralytics_result(result, frame)
        result = self.track_detections(result)
        return result

    def track_detections(self, result):
        boxes = result.boxes
        cls = boxes.cls.cpu().numpy()
        data = boxes.data.cpu().numpy()

        # Filtrar detecciones de clase (ajusta las clases según tu caso)
        det_data = data[(cls == 2) | (cls == 0)]
        # Si no hay detecciones tras el filtrado, saltar el tracking
        if det_data.size == 0 or det_data.shape[0] < 2:
            return result
        
        # Asegurar que det_data sea 2D
        if det_data.ndim == 1:
            det_data = det_data[None, :]

        det = Boxes(torch.from_numpy(det_data), result.boxes.orig_shape)
        tracks = self.tracker.update(det)
        data = SegmentationProcessor.assign_track_ids_to_detections(data, tracks)
        result.boxes = Boxes(torch.from_numpy(data), result.boxes.orig_shape)
        return result
    
    def predict(self, source, use_sahi=False):
        is_video = isinstance(source, str)
        if use_sahi:
            callback=self._sahi_frame_prediction
        else:
            callback=self._frame_prediction
        with torch.no_grad():
            if is_video:              
                for res in video_processing(source, callback=callback, stride=self.stride):
                    yield res
            else:
                return callback(source)
            
    @staticmethod
    def compute_iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return iou

    @staticmethod
    def assign_track_ids_to_detections(boxes_data, tracks, iou_threshold=0.5):
        # result format:    [x1, y1, x2, y2, score, class_id]
        # track format:    [x1, y1, x2, y2, track_id, score, class_id]
        # expected result format:    [x1, y1, x2, y2, track_id, score, class_id]
        
        if boxes_data.shape[1] < 7:
            # Add column
            boxes_data = np.pad(boxes_data, ((0,0),(0,7-boxes_data.shape[1])), constant_values=-1)
            boxes_data[:, 6] = boxes_data[:, 5]
            boxes_data[:, 5] = boxes_data[:, 4]
            boxes_data[:, 4] = None

        for i, det in enumerate(boxes_data):
            best_iou = 0
            best_track_id = -1
            for track in tracks:
                iou = SegmentationProcessor.compute_iou(det[:4], track[:4])
                if iou > best_iou and iou >= iou_threshold:
                    best_iou = iou
                    best_track_id = int(track[4])
            boxes_data[i, 4] = best_track_id

        return boxes_data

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

    class AVFSSegModel(Model):
        def __init__(self, model: Union[str, Path] = "yolo11n.pt", task: Optional[str] = None, verbose: bool = False, per_class_conf: Optional[list] = None, per_class_max_det: Optional[list] = None):
            path = Path(model if isinstance(model, (str, Path)) else "")
            # Continue with default YOLO initialization
            super().__init__(model=model, task=task, verbose=verbose)
            if hasattr(self.model, "model") and "RTDETR" in self.model.model[-1]._get_name():  # if RTDETR head
                from ultralytics import RTDETR
                new_instance = RTDETR(self)
                self.__class__ = type(new_instance)
                self.__dict__ = new_instance.__dict__
            self.per_class_conf = per_class_conf
            self.per_class_max_det = per_class_max_det

        @property
        def task_map(self) -> Dict[str, Dict[str, Any]]:
            """Map head to model, trainer, validator, y predictor classes."""
            return {
                "segment": {
                    "model": SegmentationModel,
                    "trainer": yolo.segment.SegmentationTrainer,
                    "validator": yolo.segment.SegmentationValidator,
                    "predictor": lambda *args, **kwargs: SegmentationProcessor.AVFSSegPredictor(*args, per_class_conf=self.per_class_conf, per_class_max_det=self.per_class_max_det, **kwargs),
                }
            }

    class AVFSSegPredictor(yolo.segment.SegmentationPredictor):
        def __init__(self, *args, per_class_conf: Optional[list] = None, per_class_max_det: Optional[list] = None, **kwargs):
            super().__init__(*args, **kwargs)
            self.per_class_conf = per_class_conf
            self.per_class_max_det = per_class_max_det

        def postprocess(self, preds, img, orig_imgs):
            protos = preds[1][-1] if isinstance(preds[1], tuple) else preds[1]
            save_feats = getattr(self, "_feats", None) is not None
            preds = SegmentationProcessor.non_max_suppression(
                preds,
                self.args.conf,
                self.args.iou,
                self.args.classes,
                self.args.agnostic_nms,
                max_det=self.args.max_det,
                nc=0 if self.args.task == "detect" else len(self.model.names),
                end2end=getattr(self.model, "end2end", False),
                rotated=self.args.task == "obb",
                return_idxs=save_feats,
                per_class_conf=self.per_class_conf,
                per_class_max_det=self.per_class_max_det,
            )

            if not isinstance(orig_imgs, list):  # input images are a torch.Tensor, not a list
                orig_imgs = convert_torch2numpy_batch(orig_imgs)

            if save_feats:
                obj_feats = self.get_obj_feats(self._feats, preds[1])
                preds = preds[0]
            
            results = self.construct_results(preds, img, orig_imgs, protos=protos)

            if save_feats:
                for r, f in zip(results, obj_feats):
                    r.feats = f  # add object features to results

            return results

    def non_max_suppression(
            prediction,
            conf_thres: float = 0.25,
            iou_thres: float = 0.45,
            classes=None,
            agnostic: bool = False,
            multi_label: bool = False,
            labels=(),
            max_det: int = 300,
            nc: int = 0,  # number of classes (optional)
            max_time_img: float = 0.05,
            max_nms: int = 30000,
            max_wh: int = 7680,
            in_place: bool = True,
            rotated: bool = False,
            end2end: bool = False,
            return_idxs: bool = False,
            per_class_conf: Optional[list] = None,
            per_class_max_det: Optional[list] = None
        ):

        # Checks
        assert 0 <= conf_thres <= 1, f"Invalid Confidence threshold {conf_thres}, valid values are between 0.0 and 1.0"
        assert 0 <= iou_thres <= 1, f"Invalid IoU {iou_thres}, valid values are between 0.0 and 1.0"
        if isinstance(prediction, (list, tuple)):  # YOLOv8 model in validation model, output = (inference_out, loss_out)
            prediction = prediction[0]  # select only inference output
        if classes is not None:
            classes = torch.tensor(classes, device=prediction.device)

        if prediction.shape[-1] == 6 or end2end:  # end-to-end model (BNC, i.e. 1,300,6)
            output = [pred[pred[:, 4] > conf_thres][:max_det] for pred in prediction]
            if classes is not None:
                output = [pred[(pred[:, 5:6] == classes).any(1)] for pred in output]
            return output

        bs = prediction.shape[0]  # batch size (BCN, i.e. 1,84,6300)
        nc = nc or (prediction.shape[1] - 4)  # number of classes
        extra = prediction.shape[1] - nc - 4  # number of extra info
        mi = 4 + nc  # mask start index
        xc = prediction[:, 4:mi].amax(1) > conf_thres  # candidates
        xinds = torch.stack([torch.arange(len(i), device=prediction.device) for i in xc])[..., None]  # to track idxs

        # Settings
        # min_wh = 2  # (pixels) minimum box width and height
        time_limit = 2.0 + max_time_img * bs  # seconds to quit after
        multi_label &= nc > 1  # multiple labels per box (adds 0.5ms/img)

        prediction = prediction.transpose(-1, -2)  # shape(1,84,6300) to shape(1,6300,84)
        if not rotated:
            if in_place:
                prediction[..., :4] = xywh2xyxy(prediction[..., :4])  # xywh to xyxy
            else:
                prediction = torch.cat((xywh2xyxy(prediction[..., :4]), prediction[..., 4:]), dim=-1)  # xywh to xyxy

        t = time.time()
        output = [torch.zeros((0, 6 + extra), device=prediction.device)] * bs
        keepi = [torch.zeros((0, 1), device=prediction.device)] * bs  # to store the kept idxs
        for xi, (x, xk) in enumerate(zip(prediction, xinds)):  # image index, (preds, preds indices)
            # Apply constraints
            # x[((x[:, 2:4] < min_wh) | (x[:, 2:4] > max_wh)).any(1), 4] = 0  # width-height
            filt = xc[xi]  # confidence
            x, xk = x[filt], xk[filt]

            # Cat apriori labels if autolabelling
            if labels and len(labels[xi]) and not rotated:
                lb = labels[xi]
                v = torch.zeros((len(lb), nc + extra + 4), device=x.device)
                v[:, :4] = xywh2xyxy(lb[:, 1:5])  # box
                v[range(len(lb)), lb[:, 0].long() + 4] = 1.0  # cls
                x = torch.cat((x, v), 0)

            # If none remain process next image
            if not x.shape[0]:
                continue

            # Detections matrix nx6 (xyxy, conf, cls)
            box, cls, mask = x.split((4, nc, extra), 1)

            if multi_label:
                if per_class_conf is not None:
                    i, j = torch.where(cls > 0)  # Consider all, filter below
                    conf_vals = cls[i, j]
                    class_conf_thres = torch.tensor(per_class_conf, device=cls.device)[j]
                    keep = conf_vals > class_conf_thres
                    i, j = i[keep], j[keep]
                    x = torch.cat((box[i], x[i, 4 + j, None], j[:, None].float(), mask[i]), 1)
                    xk = xk[i]
                else:
                    i, j = torch.where(cls > conf_thres)
                    x = torch.cat((box[i], x[i, 4 + j, None], j[:, None].float(), mask[i]), 1)
                    xk = xk[i]
            else:  # best class only
                conf, j = cls.max(1, keepdim=True)
                if per_class_conf is not None:
                    class_conf_thres = torch.tensor(per_class_conf, device=conf.device)[j.view(-1).long()]
                    filt = conf.view(-1) > class_conf_thres
                else:
                    filt = conf.view(-1) > conf_thres
                x = torch.cat((box, conf, j.float(), mask), 1)[filt]
                xk = xk[filt]

            # Filter by class
            if classes is not None:
                filt = (x[:, 5:6] == classes).any(1)
                x, xk = x[filt], xk[filt]

            # Check shape
            n = x.shape[0]  # number of boxes
            if not n:  # no boxes
                continue
            if n > max_nms:  # excess boxes
                filt = x[:, 4].argsort(descending=True)[:max_nms]  # sort by confidence and remove excess boxes
                x, xk = x[filt], xk[filt]

            # Batched NMS
            c = x[:, 5:6] * (0 if agnostic else max_wh)  # classes
            scores = x[:, 4]  # scores
            if rotated:
                boxes = torch.cat((x[:, :2] + c, x[:, 2:4], x[:, -1:]), dim=-1)  # xywhr
                i = nms_rotated(boxes, scores, iou_thres)
            else:
                boxes = x[:, :4] + c  # boxes (offset by class)
                i = torchvision.ops.nms(boxes, scores, iou_thres)  # NMS

            # Límite por clase si per_class_max_det está definido
            if per_class_max_det is not None:
                # Filtrado por clase
                keep_idx = []
                for class_id in torch.unique(x[i, 5].long()):
                    class_mask = (x[i, 5].long() == class_id)
                    class_indices = i[class_mask]
                    max_det_class = per_class_max_det[class_id] if class_id < len(per_class_max_det) else max_det
                    keep_idx.extend(class_indices[:max_det_class].tolist())
                i = torch.tensor(keep_idx, device=i.device, dtype=i.dtype)
            else:
                i = i[:max_det]  # limit detections

            output[xi], keepi[xi] = x[i], xk[i].reshape(-1)
            if (time.time() - t) > time_limit:
                break  # time limit exceeded

        return (output, keepi) if return_idxs else output
        