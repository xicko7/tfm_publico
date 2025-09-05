import torch
from types import SimpleNamespace
from dotenv import load_dotenv
import os
from view import run_app
from inference.inference import InferenceManager
import time

load_dotenv()

# --- PARÁMETROS CONFIGURABLES ---
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
# DEVICE = 'cpu'
SEG_IMG_SIZE = 1024
KP_IMG_SIZE = 1024
IOU_THRESHOLD = 0.1
SEG_CLASSES = [0, 1, 2, 3]
INFERENCE_BATCH = 1

STRIDE = 3
CONFIDENCES_THRESHOLD = {0: 0.01, 1: 0.15, 2: 0.1, 3: 0.7}
KP_CONFIDENCE = 0.99


def format_time(seconds):
    days = int(seconds // 86400)
    hours = int((seconds % 86400) // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    time_str = ""
    if days > 0:
        time_str += f"{days}d "
    if hours > 0 or days > 0:
        time_str += f"{hours}h "
    if minutes > 0 or hours > 0 or days > 0:
        time_str += f"{minutes}min "
    time_str += f"{seconds}segs"
    return time_str


if __name__ == "__main__":
    SEG_MODEL_PATH = os.getenv("SEG_MODEL_PATH")
    KP_MODEL_PATH = os.getenv("KP_MODEL_PATH")
    VIDEO_PATH = os.getenv("VIDEO_PATH")
    SKELETON_PATH = os.getenv("SKELETON_PATH")
    PROJECT_DIR = os.getenv("PROJECT_DIR")
    OUTPUT_DIR = os.getenv("OUTPUT_DIR")
    if not os.path.isfile(SEG_MODEL_PATH):
        raise FileNotFoundError(f"El modelo de segmentación no se encuentra en la ruta especificada: {SEG_MODEL_PATH}")
    if not os.path.isfile(KP_MODEL_PATH):
        raise FileNotFoundError(f"El modelo de keypoints no se encuentra en la ruta especificada: {KP_MODEL_PATH}")
    if not os.path.isfile(VIDEO_PATH):
        raise FileNotFoundError(f"El vídeo no se encuentra en la ruta especificada: {VIDEO_PATH}")
    if not os.path.isfile(SKELETON_PATH):
        raise FileNotFoundError(f"La imagen del esqueleto no se encuentra en la ruta especificada: {SKELETON_PATH}")
    if not os.path.isdir(PROJECT_DIR):
        raise NotADirectoryError(f"El directorio del proyecto no se encuentra en la ruta especificada: {PROJECT_DIR}")
    if not os.path.isdir(OUTPUT_DIR):
        raise NotADirectoryError(f"El directorio de salida no se encuentra en la ruta especificada: {OUTPUT_DIR}")

    print(f"Model loaded successfully. Device used: {'GPU' if DEVICE == 'cuda:0' else 'CPU'}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # run_app(lambda: time.sleep(5), lambda x: None)

    inference_manager = InferenceManager(args=SimpleNamespace(
        seg_model_path=SEG_MODEL_PATH,
        seg_classes=SEG_CLASSES,
        seg_confidences_threshold=CONFIDENCES_THRESHOLD, # TODO get from user
        seg_img_size=SEG_IMG_SIZE,
        iou_threshold=IOU_THRESHOLD,
        kp_model_path=KP_MODEL_PATH,
        kp_confidence=KP_CONFIDENCE,
        kp_img_size=KP_IMG_SIZE,
        batch=INFERENCE_BATCH,
        stride=STRIDE, # TODO get from user
        device=DEVICE,
    ))

    estimated_time = inference_manager.get_estimated_seconds_remaining()
    print(f"Estimated time for full video processing: {format_time(estimated_time)}")

    inference_manager.run_and_save_segmented_video(duration_sec=10, max_threads=os.cpu_count()-1)