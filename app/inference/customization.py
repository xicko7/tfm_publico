
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import torch
from PIL import Image
from sys import argv as ARGV

from ultralytics.cfg import get_cfg, get_save_dir
from ultralytics.utils import (
    ARGV,
    LOGGER,
    colorstr,
    ops,
)
from ultralytics.engine.results import Results
from ultralytics.models import yolo
from ultralytics.nn.tasks import SegmentationModel
from ultralytics.engine.model import Model

class CustomModel(Model):

    def __init__(self, model: Union[str, Path] = "yolo11n.pt", task: Optional[str] = None, verbose: bool = False):
        path = Path(model if isinstance(model, (str, Path)) else "")
        # Continue with default YOLO initialization
        super().__init__(model=model, task=task, verbose=verbose)
        if hasattr(self.model, "model") and "RTDETR" in self.model.model[-1]._get_name():  # if RTDETR head
            from ultralytics import RTDETR
            new_instance = RTDETR(self)
            self.__class__ = type(new_instance)
            self.__dict__ = new_instance.__dict__

    @property
    def task_map(self) -> Dict[str, Dict[str, Any]]:
        """Map head to model, trainer, validator, and predictor classes."""
        return {
            "segment": {
                "model": SegmentationModel,
                "trainer": yolo.segment.SegmentationTrainer,
                "validator": yolo.segment.SegmentationValidator,
                "predictor": CustomPredictor,
            }
        }

    def predict(
        self,
        source: Union[str, Path, int, Image.Image, list, tuple, np.ndarray, torch.Tensor] = None,
        confidences: dict = None,
        stream: bool = False,
        predictor=None,
        **kwargs: Any,
    ) -> List[Results]:
        """
        Igual que predict, pero permite pasar un dict de confidencias por clase.
        confidences: dict {class_id: conf_threshold}
        """
        if source is None:
            source = "https://ultralytics.com/images/boats.jpg" if self.task == "obb" else ASSETS
            LOGGER.warning(f"'source' is missing. Using 'source={source}'.")

        is_cli = (ARGV[0].endswith("yolo") or ARGV[0].endswith("ultralytics")) and any(
            x in ARGV for x in ("predict", "track", "mode=predict", "mode=track")
        )

        custom = {"conf": 0.25, "batch": 1, "save": is_cli, "mode": "predict", "rect": True}  # method defaults
        args = {**self.overrides, **custom, **kwargs}
        prompts = args.pop("prompts", None)

        if not self.predictor:
            self.predictor = (predictor or self._smart_load("predictor"))(overrides=args, _callbacks=self.callbacks)
            self.predictor.setup_model(model=self.model, verbose=is_cli)
        else:
            self.predictor.args = get_cfg(self.predictor.args, args)
        if "project" in args or "name" in args:
            self.predictor.save_dir = get_save_dir(self.predictor.args)
        if prompts and hasattr(self.predictor, "set_prompts"):
            self.predictor.set_prompts(prompts)
        # Llama al nuevo método del predictor
        return self.predictor.predict(source=source, confidences=confidences, stream=stream)
    
class CustomPredictor(yolo.segment.SegmentationPredictor):
    def predict(self, source=None, confidences=None, stream: bool = False, *args, **kwargs):
        """
        Igual que __call__, pero permite pasar un dict de confidencias por clase.
        confidences: dict {class_id: conf_threshold}
        """
        self.stream = stream
        if stream:
            return self.stream_inference(source, confidences, *args, **kwargs)
        else:
            return list(self.stream_inference(source, confidences, *args, **kwargs))

    def stream_inference(self, source=None, confidences=None, *args, **kwargs):
        """
        Igual que stream_inference, pero filtra usando el dict de confidencias por clase.
        """
        if self.args.verbose:
            LOGGER.info("")

        if not self.model:
            self.setup_model(kwargs.get("model", None))

        with self._lock:
            self.setup_source(source if source is not None else self.args.source)
            if self.args.save or self.args.save_txt:
                (self.save_dir / "labels" if self.args.save_txt else self.save_dir).mkdir(parents=True, exist_ok=True)
            if not self.done_warmup:
                self.model.warmup(
                    imgsz=(1 if self.model.pt or self.model.triton else self.dataset.bs, self.model.ch, *self.imgsz)
                )
                self.done_warmup = True
            self.seen, self.windows, self.batch = 0, [], None
            profilers = (
                ops.Profile(device=self.device),
                ops.Profile(device=self.device),
                ops.Profile(device=self.device),
            )
            self.run_callbacks("on_predict_start")
            for self.batch in self.dataset:
                self.run_callbacks("on_predict_batch_start")
                paths, im0s, s = self.batch
                with profilers[0]:
                    im = self.preprocess(im0s)
                with profilers[1]:
                    preds = self.inference(im, *args, **kwargs)
                    if self.args.embed:
                        yield from [preds] if isinstance(preds, torch.Tensor) else preds
                        continue
                with profilers[2]:
                    results = self.postprocess(preds, im, im0s)
                    # Filtrado por confidencia por clase
                    if confidences is not None:
                        from ultralytics.engine.results import Boxes
                        for r in results:
                            if hasattr(r, "boxes") and hasattr(r.boxes, "data"):
                                boxes = r.boxes.data
                                mask = torch.zeros(boxes.shape[0], dtype=torch.bool)
                                for idx, box in enumerate(boxes):
                                    cls = int(box[5].item())
                                    conf = box[4].item()
                                    conf_thr = confidences.get(cls, self.args.conf)
                                    if conf >= conf_thr:
                                        mask[idx] = True
                                # Crear nuevo objeto Boxes filtrado
                                r.boxes = Boxes(boxes[mask], boxes.device)
                                # Filtrar masks si existen y tienen el mismo número de elementos
                                if hasattr(r, "masks") and r.masks is not None and hasattr(r.masks, "data"):
                                    if r.masks.data.shape[0] == len(mask):
                                        r.masks.data = r.masks.data[mask]
                                # Filtrar probs si existen
                                if hasattr(r, "probs") and r.probs is not None and hasattr(r.probs, "data"):
                                    if r.probs.data.shape[0] == len(mask):
                                        r.probs.data = r.probs.data[mask]
                                # Filtrar keypoints si existen
                                if hasattr(r, "keypoints") and r.keypoints is not None and hasattr(r.keypoints, "data"):
                                    if r.keypoints.data.shape[0] == len(mask):
                                        r.keypoints.data = r.keypoints.data[mask]
                    self.results = results
                self.run_callbacks("on_predict_postprocess_end")
                n = len(im0s)
                for i in range(n):
                    self.seen += 1
                    # Protección: asegurarse de que el resultado es un objeto Results
                    result = self.results[i]
                    result.speed = {
                        "preprocess": profilers[0].dt * 1e3 / n,
                        "inference": profilers[1].dt * 1e3 / n,
                        "postprocess": profilers[2].dt * 1e3 / n,
                    }
                    if self.args.verbose or self.args.save or self.args.save_txt or self.args.show:
                        s[i] += self.write_results(i, Path(paths[i]), im, s)
                if self.args.verbose:
                    LOGGER.info("\n".join(s))
                self.run_callbacks("on_predict_batch_end")
                yield from self.results
        for v in self.vid_writer.values():
            if isinstance(v, cv2.VideoWriter):
                v.release()
        if self.args.verbose and self.seen:
            t = tuple(x.t / self.seen * 1e3 for x in profilers)
            LOGGER.info(
                f"Speed: %.1fms preprocess, %.1fms inference, %.1fms postprocess per image at shape "
                f"{(min(self.args.batch, self.seen), getattr(self.model, 'ch', 3), *im.shape[2:])}" % t
            )
        if self.args.save or self.args.save_txt or self.args.save_crop:
            nl = len(list(self.save_dir.glob("labels/*.txt")))
            s = f"\n{nl} label{'s' * (nl > 1)} saved to {self.save_dir / 'labels'}" if self.args.save_txt else ""
            LOGGER.info(f"Results saved to {colorstr('bold', self.save_dir)}{s}")
        self.run_callbacks("on_predict_end")
