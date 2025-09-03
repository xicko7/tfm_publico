import matplotlib.pyplot as plt
import cv2
from ultralytics import YOLO
import supervision as sv
from supervision.draw.color import ColorPalette
import numpy as np
from dotenv import load_dotenv
import os

load_dotenv()


INPUT_PATH = os.getenv("VIDEO_PATH")
IMG_SIZE = 1024
STRIDE = 500  # Puedes ajustar el STRIDE aquí


def process_video():
    print(f"[INFO] Abriendo vídeo: {INPUT_PATH}")
    cap = cv2.VideoCapture(INPUT_PATH)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir el vídeo: {INPUT_PATH}")
        return
    model = YOLO('C:/Users/xicof/python/video_analysis_project/train/yolo-n-based-1024/weights/best.pt')
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frame_idx in range(0, total_frames, STRIDE):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"[INFO] Fin del vídeo o error al leer el frame en el índice {frame_idx}.")
            break
        print(f"[INFO] Procesando frame {frame_idx}. Dimensiones: {frame.shape}")
        # --- Detección YOLO con supervision ---
        results = model.predict(frame, imgsz=IMG_SIZE, conf=0.3, iou=0.3, verbose=False, classes=[3], max_det=1)
        court_mask = normalize_court(results[0])
        # Crear el masked_frame multiplicando el frame por la máscara
        if court_mask is not None:
            # Asegurarse de que la máscara tenga el mismo tamaño que el frame y sea booleana
            mask = court_mask.astype(bool)
            if mask.shape != frame.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            # Expandir la máscara a 3 canales si es necesario
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                mask_3c = np.stack([mask]*3, axis=-1)
            else:
                mask_3c = mask
            masked_frame = frame * mask_3c
            print(f"[INFO] masked_frame creado para el frame {frame_idx}.")
            # Ejecutar ORB sobre el masked_frame
            # ORB con todos los argumentos por defecto:
            orb = cv2.ORB_create(
                nfeatures=100,           # Número máximo de keypoints a detectar
                scaleFactor=1.2,         # Factor de escala entre niveles de la pirámide
                nlevels=8,               # Número de niveles de la pirámide
                edgeThreshold=10,        # Tamaño del borde donde no se detectan keypoints
                firstLevel=0,            # Primer nivel de la pirámide
                WTA_K=2,                 # Número de puntos usados para el test de comparación
                scoreType=cv2.ORB_HARRIS_SCORE, # Tipo de puntuación (HARRIS o FAST)
                patchSize=31,            # Tamaño del patch usado por el descriptor
                fastThreshold=40         # Umbral para el detector FAST
            )
            imgGray = cv2.cvtColor(masked_frame, cv2.COLOR_BGR2GRAY)
            imgGray = cv2.Canny(imgGray, 800, 20)
            keypoints, descriptors = orb.detectAndCompute(imgGray, None)
            print(f"[INFO] Detectados {len(keypoints)} keypoints ORB en el frame {frame_idx}.")
            # Dibujar los keypoints sobre el masked_frame
            orb_frame = cv2.drawKeypoints(
                imgGray,
                keypoints,
                imgGray,
                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
            )
            # Mostrar subplot con original, masked y orb
            fig, axs = plt.subplots(1, 3, figsize=(18, 6))
            axs[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            axs[0].set_title(f"Original {frame_idx}")
            axs[0].axis('off')
            axs[1].imshow(cv2.cvtColor(masked_frame, cv2.COLOR_BGR2RGB))
            axs[1].set_title(f"Masked {frame_idx}")
            axs[1].axis('off')
            axs[2].imshow(cv2.cvtColor(orb_frame, cv2.COLOR_BGR2RGB))
            axs[2].set_title(f"ORB {frame_idx}")
            axs[2].axis('off')
            plt.tight_layout()
            plt.show()

    cap.release()

def normalize_court(result):
    masks = result.masks
    scores = result.boxes.conf.cpu().numpy() if hasattr(result.boxes, 'conf') else []
    mask = None
    max_score = -1
    for i, score in enumerate(scores):
        if score > max_score:
            mask = masks.data[i].cpu().numpy()
            max_score = score
    
    if mask is not None:
        # Dilatar la máscara 5 píxeles
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((50, 50), np.uint8), iterations=1)
        # Rellenar huecos internos
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((100, 100), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((150, 150), np.uint8))
        # Encontrar contornos
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = mask.shape
        diag = np.sqrt(h**2 + w**2)
        min_len = 0.3 * diag
        approx_polys = []
        for cnt in contours:
            epsilon = 0.03 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            # Filtrar líneas cortas que no estén en el borde
            filtered = [approx[0]]
            for i in range(1, len(approx)):
                p1 = approx[i-1][0]
                p2 = approx[i][0]
                dist = np.linalg.norm(p1 - p2)
                # Si ambos puntos están cerca del borde, no filtrar
                on_border = (
                    (p1[0] <= 2 or p1[0] >= w-3 or p1[1] <= 2 or p1[1] >= h-3) and
                    (p2[0] <= 2 or p2[0] >= w-3 or p2[1] <= 2 or p2[1] >= h-3)
                )
                if dist >= min_len or on_border:
                    filtered.append(approx[i])
            filtered = np.array(filtered)
            if len(filtered) >= 4:
                approx_polys.append(filtered)
        # Crear nueva máscara poligonal
        mask_poly = np.zeros_like(mask)
        cv2.fillPoly(mask_poly, approx_polys, 1)
        mask = mask_poly.astype(bool)
    return mask



if __name__ == "__main__":
    process_video()