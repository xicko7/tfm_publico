import matplotlib.pyplot as plt
import cv2
from ultralytics import YOLO
import supervision as sv
from supervision.draw.color import ColorPalette
import numpy as np


INPUT_PATH = "C:/Users/xicof/python/video_analysis_project/test/im_naron_trim.mp4"
OUTPUT_PATH = "output_cenital.mp4"
OUTPUT_WIDTH = 800
OUTPUT_HEIGHT = 400
OUTPUT_SIZE = (OUTPUT_WIDTH, OUTPUT_HEIGHT)
IMG_SIZE = 640


global_plots = []

def process_video():
    print(f"[INFO] Abriendo vídeo: {INPUT_PATH}")
    cap = cv2.VideoCapture(INPUT_PATH)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir el vídeo: {INPUT_PATH}")
        return
    stride = 10000  # Puedes ajustar el stride aquí
    model = YOLO('C:/Users/xicof/python/video_analysis_project/train/yolo-n-based/weights/best.pt')
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frame_idx in range(0, total_frames, stride):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"[INFO] Fin del vídeo o error al leer el frame en el índice {frame_idx}.")
            break
        print(f"[INFO] Procesando frame {frame_idx}. Dimensiones: {frame.shape}")
        print("[INFO] Detectando esquinas automáticamente en el frame actual...")
        # --- Detección YOLO con supervision ---
        results = model.predict(frame, imgsz=IMG_SIZE, conf=0.3, iou=0.3, verbose=False, classes=[3], max_det=1)
        detections = sv.Detections.from_ultralytics(results[0])
        yolo_annotator = sv.MaskAnnotator(color=ColorPalette.LEGACY, opacity=0.8)
        yolo_img = yolo_annotator.annotate(
            scene=frame.copy(),
            detections=detections,
        )
        global_plots.append(yolo_img)
        court_mask = normalize_court(frame, results[0])
    cap.release()

def normalize_court(frame, result):
    global global_plots
    masks = result.masks
    scores = result.boxes.conf.cpu().numpy() if hasattr(result.boxes, 'conf') else []
    mask = None
    max_score = -1
    for i, score in enumerate(scores):
        if score > max_score:
            mask = masks.data[i].cpu().numpy()
            max_score = score
    if mask is not None:
        # Asegurar que la máscara tenga el mismo tamaño que el frame
        if mask.shape[:2] != frame.shape[:2]:
            mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mask_rgb = (mask_rgb > 0).astype(np.uint8)
        overlay = frame.copy()
        alpha = 0.4
        overlay = frame.copy()
        mask_indices = mask_rgb[...,0] == 1  # Solo donde la máscara es 1
        for c in range(3):
            overlay[...,c][mask_indices] = ((1 - alpha) * frame[...,c][mask_indices] + alpha * mask_color[...,c][mask_indices]).astype(np.uint8)
        global_plots.append(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    return mask



if __name__ == "__main__":
    process_video()

    for idx, img in enumerate(global_plots):
        plt.figure(figsize=(img.shape[1] / 100, img.shape[0] / 100))
        if img.shape[2] == 4:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA))
        else:
            plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title(f'Frame {idx}')
        plt.show()