import cv2
from types import SimpleNamespace
import numpy as np
from tqdm import tqdm
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from sahi import AutoDetectionModel
import torch

# Parámetros configurables
VIDEO_PATH = "../test/im_naron_trim.mp4"
YOLO_MODEL_PATH = "../train/HD/weights/best.pt"
CLASSES = [i for i in range(4)]
SAHI_CLASSES = [0, 1, 2]
NON_SAHI_CLASSES = list(set(CLASSES) - set(SAHI_CLASSES))
CONFIDENCE_THRESHOLD = 0.05
PROCESS_FPS = 0.05

# Inicializar modelo YOLO para SAHI
model = YOLO(model=YOLO_MODEL_PATH)

sahi_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path=YOLO_MODEL_PATH,
    confidence_threshold=CONFIDENCE_THRESHOLD,
    device='cuda:0' if torch.cuda.is_available() else 'cpu'
)

print("Model loaded successfully. Device used:", "GPU" if torch.cuda.is_available() else "CPU")

# Inicializar ByteTrack
tracker_args = SimpleNamespace(
    track_thresh=0.5,
    match_thresh=0.8,
    track_buffer=30,
    frame_rate=30,
    mot20=False
)
tracker = BYTETracker(tracker_args, frame_rate=30)

# Procesar vídeo frame por frame
cap = cv2.VideoCapture(VIDEO_PATH)
frame_id = 0
video_fps = cap.get(cv2.CAP_PROP_FPS)
frame_interval = int(round(video_fps / PROCESS_FPS)) if PROCESS_FPS > 0 else 1

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Procesar vídeo frame por frame
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_id = 0
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(round(video_fps / PROCESS_FPS)) if PROCESS_FPS > 0 else 1
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    processed_frames = total_frames // frame_interval + 1

    with tqdm(total=processed_frames, desc="Procesando vídeo") as pbar:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Procesar solo cada frame_interval frames
            if frame_id % frame_interval == 0:
                # SAHI detección
                sahi_result = get_sliced_prediction(
                    frame,
                    detection_model=sahi_model,
                    slice_height=1024,
                    slice_width=1024,
                    overlap_height_ratio=0.5,
                    overlap_width_ratio=0.1,
                    exclude_classes_by_id=NON_SAHI_CLASSES,
                )
                sahi_result.export_visuals(export_dir="sahi_results/", file_name=f"frame_{frame_id}_sahi.jpg")

                # Detección normal
                normal_result = model.predict(frame, classes=[2, 3])

                
            
                # Preparar detecciones para ByteTrack
                # online_targets = tracker.update(normal_result, frame)

                pbar.update(1)
            frame_id += 1

    cap.release()
    print("Procesamiento completado.")
