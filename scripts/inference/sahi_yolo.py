import os
import cv2
import torch
from dotenv import load_dotenv
from sahi.slicing import slice_image
from sahi.prediction import ObjectPrediction, PredictionResult
from sahi.postprocess.combine import (
    GreedyNMMPostprocess,
    NMMPostprocess,
    NMSPostprocess,
    LSNMSPostprocess,
)
from ultralytics import YOLO
from ultralytics.engine.results import Results
from tqdm import tqdm

# =================== PARÁMETROS CONFIGURABLES ===================
load_dotenv()
VIDEO_PATH = os.getenv("VIDEO_PATH")
YOLO_MODEL_PATH = os.getenv("SEG_MODEL_PATH")

CLASSES = [i for i in range(4)]
CLASS_NAMES = ['ball', 'goal', 'player', 'court']
SAHI_CLASSES = [0, 1, 2, 3]
NON_SAHI_CLASSES = list(set(CLASSES) - set(SAHI_CLASSES))
CONFIDENCE_THRESHOLD = 0.05
PROCESS_FPS = 30


# =================== INICIALIZACIÓN DE MODELO ===================
model = YOLO(model=YOLO_MODEL_PATH)

# =================== PROCESAMIENTO DE VÍDEO ===================
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("No se pudo abrir el vídeo.")
    exit(1)
video_fps = cap.get(cv2.CAP_PROP_FPS)
STRIDE = max(1, int(video_fps // PROCESS_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
# =================== LOOP PRINCIPAL (stride + SAHI + tqdm) ===================
print("Procesando vídeo con stride y SAHI...")
frame_idx = 0
num_frames = (total_frames + STRIDE - 1) // STRIDE
with tqdm(total=num_frames, desc="Procesando frames", unit="frame") as pbar:
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            if frame_idx >= total_frames:
                print(f"Fin del vídeo alcanzado en el frame {frame_idx}.")
                break
            else:
                print(f"Frame {frame_idx} corrupto o no leído, saltando...")
                frame_idx += STRIDE
                pbar.update(1)
                continue

        w, h = frame.shape[1], frame.shape[0]
        # 1. Divide la imagen en slices usando SAHI
        slice_result = slice_image(
            image=frame,
            slice_height=1024,
            slice_width=1024,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            auto_slice_resolution=True
        )

        object_prediction_list = []

        # 3. Aplica el modelo a cada slice y convierte los resultados a ObjectPrediction
        for img, shift in zip(slice_result.images, slice_result.starting_pixels):
            results = model.predict(img)
            for result in results:
                for box in result.boxes:
                    bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
                    # Ajusta la bbox al espacio de la imagen original
                    bbox[0] += shift[0]
                    bbox[2] += shift[0]
                    bbox[1] += shift[1]
                    bbox[3] += shift[1]
                    score = float(box.conf[0])
                    category_id = int(box.cls[0])
                    mask = box.masks[0] if hasattr(box, "masks") else None

                    obj_pred = ObjectPrediction(
                        bbox=bbox,
                        score=score,
                        category_id=category_id,
                        segmentation=mask,
                        category_name=CLASS_NAMES[category_id] if category_id < len(CLASS_NAMES) else str(category_id),
                    )
                    object_prediction_list.append(obj_pred)

        # 4. (Opcional) Aplica posprocesado para fusionar detecciones solapadas
        postprocess = GreedyNMMPostprocess(match_threshold=0.5, match_metric="IOS", class_agnostic=False)
        object_prediction_list = postprocess(object_prediction_list)

        # 5. Crea un PredictionResult final
        prediction_result = PredictionResult(
            image=frame,
            object_prediction_list=object_prediction_list,
            durations_in_seconds={}
        )

        if torch.cuda.is_available() and frame_idx % STRIDE*3 == 0:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        frame_idx += STRIDE
        pbar.update(1)
cap.release()
cv2.destroyAllWindows()
print("Procesamiento completado.")
