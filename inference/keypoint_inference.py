import cv2
from ultralytics import YOLO

# Ruta al modelo YOLO pose (exportado, por ejemplo, en formato .pt)
YOLO_MODEL_PATH = "C:/Users/xicof/python/video_analysis_project/train/pose/weights/best.pt"  # Cambia esta ruta
VIDEO_PATH = "C:/Users/xicof/python/video_analysis_project/test/im_naron_trim.mp4"
STRIDE = 30  # Procesar cada N frames
SKELETON_PATH = "C:/Users/xicof/python/video_analysis_project/preprocess/keypoints/skeleton.png"

# Cargar modelo YOLO pose
model = YOLO(YOLO_MODEL_PATH)

# Lista global para almacenar las últimas 3 homografías
last_homographies = []

def apply_homography(frame, keypoints):
    ref_points = [
        [0, 0], [0, 64], [0, 221], [0, 298], [0, 450], [0, 516],
        [156, 258], [258, 258], [516, 1], [516, 180], [516, 258], [516, 334], [516, 516],
        [1031, 0], [1031, 64], [1031, 221], [1031, 298], [1031, 450], [1031, 516], [876, 258], [774, 258]
    ]
    import numpy as np
    global last_homographies
    # Obtener los índices de los keypoints cuyo tercer elemento (confianza) no es 0
    valid_indices = [i for i, kp in enumerate(keypoints) if kp[2] != 0]
    ref_pts = np.array([ref_points[i] for i in valid_indices], dtype=np.float32)
    img_pts = np.array([[x, y] for (x, y, v) in keypoints if v != 0], dtype=np.float32)
    if len(ref_pts) == len(img_pts) and len(ref_pts) >= 4:
        H, mask = cv2.findHomography(img_pts, ref_pts, method=0)
        # --- Comparar con las últimas 3 homografías ---
        if H is not None:
            print(H)
            if len(last_homographies) == 5:
                # Analizar tendencias de cambio entre las últimas homografías
                H_prev1, H_prev2, H_prev3 = last_homographies
                # Calcular diferencias sucesivas
                delta1 = H_prev2 - H_prev1
                delta2 = H_prev3 - H_prev2
                # Estimar tendencia (promedio de los cambios)
                trend = (delta1 + delta2) / 2
                # Predecir la siguiente homografía según la tendencia
                H_pred = H_prev3 + trend
                # Calcular la diferencia entre la homografía actual y la predicha
                diff_pred = np.linalg.norm(H - H_pred, ord='fro')
                # Calcular la diferencia entre la homografía actual y la media
                H_mean = np.mean(last_homographies, axis=0)
                diff_mean = np.linalg.norm(H - H_mean, ord='fro')
                # Definir umbrales relativos
                THRESHOLD_RATIO = 2  # Ratio aceptable respecto al cambio promedio
                avg_delta = (np.linalg.norm(delta1, ord='fro') + np.linalg.norm(delta2, ord='fro')) / 2
                # Si el cambio es mucho mayor que la tendencia, rechazar
                print(f"Diferencia con tendencia: {diff_pred:.2f}, con media: {diff_mean:.2f}, cambio promedio: {avg_delta:.2f}")
                if avg_delta > 0 and diff_pred > THRESHOLD_RATIO * avg_delta:
                    print(f"Homografía fuera de tendencia, usando predicción basada en tendencia.")
                    H = H_pred
                elif diff_mean > THRESHOLD_RATIO * avg_delta:
                    print(f"Homografía fuera de media, usando media de las últimas 3.")
                    H = H_mean
            
            last_homographies.append(H)
            if len(last_homographies) > 5:
                last_homographies.pop(0)
        img_skel = cv2.imread(SKELETON_PATH)
        h_skel, w_skel = img_skel.shape[:2]
        try:
            warped = cv2.warpPerspective(frame, H, (w_skel, h_skel))
        except cv2.error as e:
            print(f"Error al aplicar warpPerspective.")
            return
        # Sobreponer el frame alineado sobre la plantilla (mezcla simple)
        overlay = img_skel.copy()
        alpha = 0.5
        mask_warped = (warped.sum(axis=2) > 0).astype(np.uint8) * 255
        warped_masked = cv2.bitwise_and(warped, warped, mask=mask_warped)
        overlay = cv2.addWeighted(overlay, alpha, warped_masked, 1-alpha, 0)
        cv2.imshow('Frame alineado sobre plantilla', overlay)
        cv2.waitKey(0)
    return


def process_single_frame(frame, model):
    """Procesa un frame con el modelo YOLO pose y dibuja solo keypoints con confianza suficiente."""
    CONFIDENCE_THRESHOLD = 0.95  # Puedes ajustar este valor
    results = model(frame, imgsz=1024, max_det=1)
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
    return frame

def process_video_frames(model):
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        exit(1)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frame_idx in range(0, total_frames, STRIDE):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        keypoints = process_single_frame(frame, model)

    cap.release()

if __name__ == "__main__":
    process_video_frames(model)
