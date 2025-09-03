import numpy as np
import cv2
from ultralytics import YOLO
from dotenv import load_dotenv
import os

load_dotenv()

# Ruta al modelo YOLO pose (exportado, por ejemplo, en formato .pt)
YOLO_MODEL_PATH = os.getenv("KP_MODEL_PATH")  # Cambia esta ruta
VIDEO_PATH = os.getenv("VIDEO_PATH")
STRIDE = 100  # Procesar cada N frames
SKELETON_PATH = os.getenv("SKELETON_PATH")  # Ruta a la imagen de la plantilla del esqueleto

# Cargar modelo YOLO pose
model = YOLO(YOLO_MODEL_PATH)
# Lista global para almacenar las últimas 3 homografías
last_homographies = []
# Lista global para almacenar todas las homografías calculadas
all_homographies = []
sum_ratio = []

def analizar_homografias():
    """Analiza estadísticamente todas las homografías calculadas y muestra subplots 3x3 para cada métrica."""
    import numpy as np
    import matplotlib.pyplot as plt

    if len(all_homographies) == 0:
        print("No hay homografías almacenadas.")
        return

    arr = np.array(all_homographies)  # shape: (N, 3, 3)
    print(f"Total de homografías almacenadas: {arr.shape[0]}")

    metrics = {
        "Media": np.mean,
        "Desviación estándar": np.std,
        "Varianza": np.var,
        "Q1": lambda x: np.percentile(x, 25),
        "Q3": lambda x: np.percentile(x, 75),
        "IQR": lambda x: np.percentile(x, 75) - np.percentile(x, 25),
        "Outliers": lambda x: x[(x < np.percentile(x, 25) - 1.5*(np.percentile(x, 75) - np.percentile(x, 25))) | 
                                (x > np.percentile(x, 75) + 1.5*(np.percentile(x, 75) - np.percentile(x, 25)))]
    }

    # Para cada métrica, crear un subplot 3x3
    for metric_name, func in metrics.items():
        fig, axes = plt.subplots(3, 3, figsize=(12, 10))
        fig.suptitle(f"Matriz de {metric_name} de homografías", fontsize=16)
        for i in range(3):
            for j in range(3):
                vals = arr[:, i, j]
                ax = axes[i, j]
                if metric_name == "Outliers":
                    outliers = func(vals)
                    ax.hist(outliers, bins=10, alpha=0.7, color='r')
                    ax.set_title(f"({i},{j}) Outliers\nN={len(outliers)}")
                else:
                    value = func(vals)
                    ax.hist(vals, bins=20, alpha=0.7)
                    ax.axvline(value, color='r', linestyle='dashed', linewidth=1)
                    ax.set_title(f"({i},{j}) {metric_name}: {value:.4f}")
                ax.set_xlabel("Valor")
                ax.set_ylabel("Frecuencia")
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.show()

def apply_homography(frame, keypoints):
    ref_points = [
        [0, 0], [0, 64], [0, 221], [0, 298], [0, 450], [0, 516],
        [156, 258], [258, 258], [516, 1], [516, 180], [516, 258], [516, 334], [516, 516],
        [1031, 0], [1031, 64], [1031, 221], [1031, 298], [1031, 450], [1031, 516], [876, 258], [774, 258]
    ]

    global last_homographies, all_homographies
    # Obtener los índices de los keypoints cuyo tercer elemento (confianza) no es 0
    valid_indices = [i for i, kp in enumerate(keypoints) if kp[2] != 0]
    ref_pts = np.array([ref_points[i] for i in valid_indices], dtype=np.float32)
    img_pts = np.array([[x, y] for (x, y, v) in keypoints if v != 0], dtype=np.float32)
    if len(ref_pts) == len(img_pts) and len(ref_pts) >= 4:
        H, mask = cv2.findHomography(img_pts, ref_pts, cv2.RANSAC)
        if H is not None:
            # Guardar todas las homografías para análisis estadístico
            all_homographies.append(H.copy())
            # # Guardar las últimas 5 homografías
            # if len(last_homographies) > 5:
            #     last_homographies.pop(0)

            # # Calcular tendencia ponderada (más peso a las recientes)
            # n = len(last_homographies)

            # if n == 5:
            #     # Pesos: más peso a las más recientes
            #     weights = np.array([i+1 for i in range(n)], dtype=np.float32)
            #     weights = weights / weights.sum()
            #     H_trend = np.zeros_like(H)
            #     for i, h in enumerate(last_homographies):
            #         H_trend += weights[i] * h
            #     # Calcular matriz de ratios de cambio componente a componente
            #     with np.errstate(divide='ignore', invalid='ignore'):
            #         ratio_matrix = np.where(np.abs(H_trend) > 1e-8, (H - H_trend) / H_trend, 0)
            #     print("Matriz de ratios de cambio (H_predicha vs tendencia):\n", np.round(ratio_matrix, 4))
            #     # Si el ratio de cambio de un componente es >1, sustituir solo ese componente por el de H predicha
            #     H_corr = H_trend.copy()
            #     mask = np.abs(ratio_matrix) > 1
            #     H_corr[mask] = (H[mask] + H_corr[mask])/2
            #     # H = last_homographies[-1]
            # else:
            #     # H_trend = H
            #     pass

            # last_homographies.append(H)

        # img_skel = cv2.imread(SKELETON_PATH)
        # h_skel, w_skel = img_skel.shape[:2]
        # try:
        #     warped = cv2.warpPerspective(frame, H, (w_skel, h_skel))
        # except cv2.error as e:
        #     print(f"Error al aplicar warpPerspective.")
        #     return
    # Mostrar el frame alineado como vídeo en tiempo real
    # overlay = img_skel.copy()
    # alpha = 0.5
    # mask_warped = (warped.sum(axis=2) > 0).astype(np.uint8) * 255
    # warped_masked = cv2.bitwise_and(warped, warped, mask=mask_warped)
    # overlay = cv2.addWeighted(overlay, alpha, warped_masked, 1-alpha, 0)
    # cv2.imshow('Frame alineado sobre plantilla', overlay)
    # cv2.waitKey(1)
    return


def process_single_frame(frame, model):
    """Procesa un frame con el modelo YOLO pose y dibuja solo keypoints con confianza suficiente."""
    CONFIDENCE_THRESHOLD = 0.97  # Puedes ajustar este valor
    results = model(frame, imgsz=1024, max_det=1, verbose=False)
    # Parse keypoints y confianzas
    kpts = results[0].keypoints.xy.cpu().numpy()  # [num_persons, num_keypoints, 2]
    kpts_conf = results[0].keypoints.conf.cpu().numpy()  # [num_persons, num_keypoints]
    # Solo tomamos la primera persona detectada (si hay)
    if kpts.shape[0] == 0:
        return frame
    det_kpts = kpts[0]
    det_conf = kpts_conf[0]
    keypoints = []
    for (x, y), conf in zip(det_kpts, det_conf):
        if conf >= CONFIDENCE_THRESHOLD:
            keypoints.append((x, y, conf))
        else:
            keypoints.append((0, 0, 0))
    # Si hay suficientes puntos válidos, aplicar homografía y mostrar alineación
    num_valid = sum(1 for kp in keypoints if kp[2] > 0)
    if num_valid >= 4:
        apply_homography(frame, keypoints)
    return

def process_video_frames(model):
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        exit(1)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frame_idx in range(0, total_frames, STRIDE):
        print(f"Procesando frame {frame_idx+1}/{total_frames}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            if frame_idx >= total_frames:
                print(f"Fin del vídeo alcanzado en el frame {frame_idx}.")
                break
            else:
                print(f"Frame {frame_idx} corrupto o no leído, saltando...")
                continue
        process_single_frame(frame, model)

    cap.release()

if __name__ == "__main__":
    process_video_frames(model)
    analizar_homografias()
