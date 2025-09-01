

# --- LIBRERÍAS ---
import os
import cv2
import torch
from types import SimpleNamespace
from tqdm import tqdm
from ultralytics.trackers.byte_tracker import BYTETracker

from customize import CustomModel

# --- PARÁMETROS CONFIGURABLES ---
# YOLO_MODEL_PATH = "C:/Users/xicof/python/video_analysis_project/train/yolo-x-based/weights/best.pt" # 83 balls 6:14/1fps
# YOLO_MODEL_PATH = "C:/Users/xicof/python/video_analysis_project/train/yolo-l-based/weights/best.pt" # 39 balls 4:44/1fps 
# YOLO_MODEL_PATH = "C:/Users/xicof/python/video_analysis_project/train/yolo-m-based/weights/best.pt" # 50 balls 4:16/1fps
# YOLO_MODEL_PATH = "C:/Users/xicof/python/video_analysis_project/train/yolo-s-based/weights/best.pt" # 53 balls 2:41/1fps
YOLO_MODEL_PATH = "C:/Users/xicof/python/video_analysis_project/train/yolo-n-based/weights/best.pt" 
YOLO_MODEL_PATH = "C:/Users/xicof/python/video_analysis_project/train/yolo-n-based-1024/weights/best.pt" 
VIDEO_PATH = "C:/Users/xicof/python/video_analysis_project/test/im_naron_trim.mp4"
CONFIDENCES_THRESHOLD = {0: 0.1, 1: 0.2, 2: 0.35, 3: 0.8}
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
# DEVICE = 'cpu'
PROCESS_FPS = 1
INFERENCE_BATCH = 1
IMG_SIZE = 1024
IOU_THRESHOLD = 0.1
SHOW_OUTPUT = True
CLASSES = [0, 1, 2, 3]
USE_SAHI = False

# --- COMPROBACIONES DE ARCHIVOS ---
if not os.path.exists(VIDEO_PATH):
    raise FileNotFoundError(f"El archivo de vídeo no existe: {VIDEO_PATH}")
if not os.path.exists(YOLO_MODEL_PATH):
    raise FileNotFoundError(f"El archivo del modelo YOLO no existe: {YOLO_MODEL_PATH}")

# --- INICIALIZACIÓN DE MODELO Y TRACKER ---
model = CustomModel(model=YOLO_MODEL_PATH)
print(f"Model loaded successfully. Device used: {DEVICE}")
tracker_args = SimpleNamespace(track_thresh=0.5, match_thresh=0.8, track_buffer=30, mot20=False)
tracker = BYTETracker(tracker_args, frame_rate=PROCESS_FPS)

# --- PARÁMETROS DE VÍDEO ---
cap = cv2.VideoCapture(VIDEO_PATH)
video_fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
inference_stride = int(video_fps // PROCESS_FPS)
processed_frames = int(total_frames // inference_stride)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

'''
def on_predict_batch_end(predictor):
    paths, images, s = predictor.batch
    images = images if isinstance(images, list) else [images]

    for r, im in zip(predictor.results, images):
        boxes = r.boxes.xyxy
        scores = r.boxes.conf
        labels = r.boxes.cls
        masks = r.masks.data
        start_time = time.time()
        boxes, scores, labels, masks = process_futsal_court(boxes, scores, labels, masks, im, r)
        elapsed = time.time() - start_time
        print(f"[Callback] Tiempo de ejecución: {elapsed:.4f} segundos")



# --- CALLBACKS ---
model.add_callback("on_predict_batch_end", on_predict_batch_end)
'''

# --- INFERENCIA ---
global_results = model.predict(
    VIDEO_PATH,
    classes=CLASSES,
    conf=min(CONFIDENCES_THRESHOLD.values()),
    confidences=CONFIDENCES_THRESHOLD,
    device=DEVICE,
    imgsz=IMG_SIZE,
    iou=IOU_THRESHOLD,
    batch=INFERENCE_BATCH,
    vid_stride=inference_stride,
    save=SHOW_OUTPUT,
    stream=True,
    retina_masks=False,
    verbose=True,
    half=True,
    int8=True,
)

with tqdm(total=processed_frames, desc="Procesando vídeo (stream)", dynamic_ncols=True ) as pbar:
    for r in global_results:
        pbar.update(1)