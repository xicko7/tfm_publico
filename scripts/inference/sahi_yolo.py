import cv2
from types import SimpleNamespace
import numpy as np
from tqdm import tqdm
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from sahi import AutoDetectionModel
import torch
import os
import matplotlib.pyplot as plt

# Parámetros configurables

from dotenv import load_dotenv
load_dotenv()
VIDEO_PATH = os.getenv("VIDEO_PATH")
YOLO_MODEL_PATH = os.getenv("SEG_MODEL_PATH")

CLASSES = [i for i in range(4)]
CLASS_NAMES = ['ball', 'goal', 'player', 'court']
SAHI_CLASSES = [0, 1, 2, 3]
NON_SAHI_CLASSES = list(set(CLASSES) - set(SAHI_CLASSES))
CONFIDENCE_THRESHOLD = 0.05
PROCESS_FPS = 30

# Inicializar modelo YOLO para SAHI
model = YOLO(model=YOLO_MODEL_PATH)

model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=YOLO_MODEL_PATH,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    image_size=1024,
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
)

# Procesar vídeo frame por frame
cap = cv2.VideoCapture(VIDEO_PATH)
frame_id = 0
video_fps = cap.get(cv2.CAP_PROP_FPS)
STRIDE = max(1, int(video_fps // PROCESS_FPS))

from ultralytics.engine.results import Results, Boxes, Masks
import torch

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

cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    exit(1)

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

for frame_idx in range(0, total_frames, STRIDE):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if not ret or frame is None:
        if frame_idx >= total_frames:
            print(f"Fin del vídeo alcanzado en el frame {frame_idx}.")
            break
        else:
            print(f"Frame {frame_idx} corrupto o no leído, saltando...")
            continue

    w, h = frame.shape[1], frame.shape[0]
    result = get_sliced_prediction(
            frame,
            detection_model=model,
            slice_height=int(h),
            slice_width=int(w//1.5),
            overlap_height_ratio=0,
            overlap_width_ratio=0.15,
            exclude_classes_by_id=NON_SAHI_CLASSES,
    )

    cv2.imshow("Result", sahi_to_ultralytics_result(result, frame).plot())
    cv2.waitKey(1)


cap.release()
print("Procesamiento completado.")
