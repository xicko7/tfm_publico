from matplotlib.patches import Polygon as MplPolygon
from scipy.ndimage import binary_fill_holes

def process_video():
    print(f"[INFO] Abriendo vídeo: {INPUT_PATH}")
    cap = cv2.VideoCapture(INPUT_PATH)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir el vídeo: {INPUT_PATH}")
        return
    frame_idx = 0
    stride = 1000
    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[INFO] Fin del vídeo o error al leer el frame en el índice {frame_idx}.")
            break
        if frame_idx % stride == 0:
            print(f"[INFO] Procesando frame {frame_idx}. Dimensiones: {frame.shape}")
            print("[INFO] Detectando esquinas automáticamente en el frame actual...")
            src_pts = auto_detect_corners(frame)
            print(f"[DEBUG] src_pts: {src_pts}")
            temp_corners = frame.copy()
            for i, p in enumerate(src_pts):
                cv2.circle(temp_corners, tuple(p.astype(int)), 15, (0,255,255), -1)
                cv2.putText(temp_corners, str(i), tuple(p.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,0,0), 3)
            corners_img = np.zeros_like(frame)
            pts_int = src_pts.astype(int)
            cv2.polylines(corners_img, [pts_int], isClosed=True, color=(0,255,0), thickness=4)
            for i, p in enumerate(pts_int):
                cv2.circle(corners_img, tuple(p), 15, (0,255,255), -1)
                cv2.putText(corners_img, str(i), tuple(p), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,0,0), 3)
            dst_pts = np.array([
                [0, 0],
                [OUTPUT_SIZE[0] - 1, 0],
                [OUTPUT_SIZE[0] - 1, OUTPUT_SIZE[1] - 1],
                [0, OUTPUT_SIZE[1] - 1]
            ], dtype="float32")
            print(f"[DEBUG] dst_pts: {dst_pts}")
            H, _ = cv2.findHomography(src_pts, dst_pts)
            print(f"[DEBUG] Matriz de homografía H:\n{H}")
            print(f"[INFO] Mostrando proyección cenital del frame {frame_idx}...")
            warped = cv2.warpPerspective(frame, H, OUTPUT_SIZE, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

            # Mostrar todo en una sola ventana con subplots
            fig, axs = plt.subplots(1, 3, figsize=(18, 6))
            axs[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            axs[0].set_title(f'Frame original {frame_idx}')
            axs[0].axis('off')
            axs[1].imshow(cv2.cvtColor(corners_img, cv2.COLOR_BGR2RGB))
            axs[1].set_title(f'Esquinas detectadas {frame_idx}')
            axs[1].axis('off')
            axs[2].imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
            axs[2].set_title(f'Frame cenital {frame_idx}')
            axs[2].axis('off')
            plt.tight_layout()
            plt.show()
            # Si quieres guardar el resultado:
            # cv2.imwrite(f"frame_cenital_debug_{frame_idx}.png", warped)
            print(f"[INFO] Imagen cenital guardada como frame_cenital_debug_{frame_idx}.png")
        frame_idx += 1
    cap.release()
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO


INPUT_PATH = "C:/Users/xicof/python/video_analysis_project/test/im_naron_trim.mp4"
OUTPUT_PATH = "output_cenital.mp4"
OUTPUT_WIDTH = 800
OUTPUT_HEIGHT = 400
OUTPUT_SIZE = (OUTPUT_WIDTH, OUTPUT_HEIGHT)
IMG_SIZE = 640
width = None
height = None


def auto_detect_corners(frame):
    global width, height   
    width = frame.shape[1]
    height = frame.shape[0] 
    print("[INFO] Segmentando cancha con modelo YOLO...")
    model = YOLO('C:/Users/xicof/python/video_analysis_project/train/yolo-n-based/weights/best.pt')
    results = model.predict(frame, imgsz=IMG_SIZE, conf=0.3, iou=0.3, verbose=False, classes=[3])
    masks = results[0].masks
    classes = results[0].boxes.cls.cpu().numpy() if hasattr(results[0].boxes, 'cls') else []
    scores = results[0].boxes.conf.cpu().numpy() if hasattr(results[0].boxes, 'conf') else []
    print(f"[DEBUG] Detecciones: {len(classes)}")
    mask = None
    max_score = -1
    for i, score in enumerate(scores):
        if score > max_score:
            mask = masks.data[i].cpu().numpy()
            max_score = score
    mask_bin = None
    all_contours_img = None
    if mask is None:
        print("[WARN] No se encontró máscara de clase 3 (cancha), usando esquinas de la imagen.")
        h, w = frame.shape[:2]
        ordered = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")
        return ordered, None, None, None
    print(f"[INFO] Máscara de cancha encontrada con score {max_score:.3f}")
    mask_bin = (mask > 0.5).astype(np.uint8)
    if mask_bin.shape != frame.shape[:2]:
        mask_bin = cv2.resize(mask_bin, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask_bin = normalize_court(mask_bin)
    mask_bin = (mask_bin > 0.5).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("[WARN] No se encontró contorno en la máscara, usando esquinas de la imagen.")
        h, w = frame.shape[:2]
        ordered = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")
        return ordered, mask_bin, None, None
    all_contours_img = frame.copy()
    cv2.drawContours(all_contours_img, contours, -1, (0,128,255), 2)
    main_contour = max(contours, key=cv2.contourArea)
    cv2.drawContours(all_contours_img, [main_contour], -1, (0,255,0), 4)
    if not cv2.isContourConvex(main_contour):
        print("[INFO] El main_contour no es convexo, aplicando cierre morfológico para intentar cerrarlo.")
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31,31))
        mask_bin_closed = cv2.morphologyEx(mask_bin, cv2.MORPH_CLOSE, kernel)
        contours_closed, _ = cv2.findContours(mask_bin_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours_closed:
            main_contour = max(contours_closed, key=cv2.contourArea)
            print("[INFO] main_contour actualizado tras cierre morfológico.")
    epsilon = 0.01 * cv2.arcLength(main_contour, True)
    approx = cv2.approxPolyDP(main_contour, epsilon, True)
    approx = approx.reshape(-1, 2)
    def angle_between(p1, p2, p3):
        v1 = p1 - p2
        v2 = p3 - p2
        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
        return np.degrees(angle)
    angles = []
    n = len(approx)
    for i in range(n):
        p1 = approx[(i-1)%n]
        p2 = approx[i]
        p3 = approx[(i+1)%n]
        ang = angle_between(p1, p2, p3)
        angles.append((ang, p2))
    angles.sort(key=lambda x: x[0])
    selected = []
    min_dist = 0.15 * np.sqrt(width**2 + height**2)
    for ang, pt in angles:
        if len(selected) == 0:
            selected.append(pt)
            print(f"[DEBUG] Primer punto seleccionado: {pt} con ángulo {ang:.2f}")
        else:
            dists = [np.linalg.norm(pt - s) for s in selected]
            if all(d > min_dist for d in dists):
                print(f"[DEBUG] Punto seleccionado: {pt} con ángulo {ang:.2f} y distancias {dists}")
                selected.append(pt)
        if len(selected) == 4:
            break
    if len(selected) < 4:
        print(f"[WARN] Solo se encontraron {len(selected)} vértices válidos, usando esquinas de la imagen.")
        h, w = frame.shape[:2]
        ordered = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]], dtype="float32")
        return ordered, mask_bin, all_contours_img, approx
    selected = np.array(selected, dtype="float32")
    idx_left = np.argsort(selected[:, 0])[:2]
    idx_right = np.argsort(selected[:, 0])[::-1][:2]
    left_pts = selected[idx_left]
    right_pts = selected[idx_right]
    if left_pts[0][1] < left_pts[1][1]:
        tl, bl = left_pts[0], left_pts[1]
    else:
        tl, bl = left_pts[1], left_pts[0]
    if right_pts[0][1] < right_pts[1][1]:
        tr, br = right_pts[0], right_pts[1]
    else:
        tr, br = right_pts[1], right_pts[0]
    ordered = np.array([tl, tr, br, bl], dtype="float32")
    print(f"[DEBUG] Vértices seleccionados (ordenados): {ordered}")
    return ordered, mask_bin, all_contours_img, approx

def process_video():
    print(f"[INFO] Abriendo vídeo: {INPUT_PATH}")
    cap = cv2.VideoCapture(INPUT_PATH)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir el vídeo: {INPUT_PATH}")
        return
    frame_idx = 0
    stride = 1000
    while True:
        ret, frame = cap.read()
        if not ret:
            print(f"[INFO] Fin del vídeo o error al leer el frame en el índice {frame_idx}.")
            break
        if frame_idx % stride == 0:
            print(f"[INFO] Procesando frame {frame_idx}. Dimensiones: {frame.shape}")
            print("[INFO] Detectando esquinas automáticamente en el frame actual...")
            src_pts, mask_bin, all_contours_img, approx = auto_detect_corners(frame)
            print(f"[DEBUG] src_pts: {src_pts}")
            temp_corners = frame.copy()
            for i, p in enumerate(src_pts):
                cv2.circle(temp_corners, tuple(p.astype(int)), 15, (0,255,255), -1)
                cv2.putText(temp_corners, str(i), tuple(p.astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,0,0), 3)
            corners_img = np.zeros_like(frame)
            pts_int = src_pts.astype(int)
            cv2.polylines(corners_img, [pts_int], isClosed=True, color=(0,255,0), thickness=4)
            for i, p in enumerate(pts_int):
                cv2.circle(corners_img, tuple(p), 15, (0,255,255), -1)
                cv2.putText(corners_img, str(i), tuple(p), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,0,0), 3)
            dst_pts = np.array([
                [0, 0],
                [OUTPUT_SIZE[0] - 1, 0],
                [OUTPUT_SIZE[0] - 1, OUTPUT_SIZE[1] - 1],
                [0, OUTPUT_SIZE[1] - 1]
            ], dtype="float32")
            print(f"[DEBUG] dst_pts: {dst_pts}")
            H, _ = cv2.findHomography(src_pts, dst_pts)
            print(f"[DEBUG] Matriz de homografía H:\n{H}")
            print(f"[INFO] Mostrando proyección cenital del frame {frame_idx}...")
            warped = cv2.warpPerspective(frame, H, OUTPUT_SIZE, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

            # Mostrar resultados en una matriz 2x2 (sin el frame original)
            fig, axs = plt.subplots(2, 2, figsize=(14, 10))

            # 1. Máscara sobre la imagen original con transparencia
            if mask_bin is not None:
                mask_color = np.zeros_like(frame)
                mask_color[..., 1] = 255  # Verde
                mask_rgb = cv2.cvtColor(mask_bin, cv2.COLOR_GRAY2BGR)
                mask_rgb = (mask_rgb > 0).astype(np.uint8)
                overlay = frame.copy()
                alpha = 0.4
                overlay = np.where(mask_rgb == 1, (1 - alpha) * frame + alpha * mask_color, frame).astype(np.uint8)
                axs[0, 0].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
                axs[0, 0].set_title('Máscara sobre imagen')
            else:
                axs[0, 0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                axs[0, 0].set_title('Máscara cancha (no encontrada)')
            axs[0, 0].axis('off')

            # 2. Contornos detectados
            if all_contours_img is not None:
                axs[0, 1].imshow(cv2.cvtColor(all_contours_img, cv2.COLOR_BGR2RGB))
                axs[0, 1].set_title('Contornos detectados')
            else:
                axs[0, 1].imshow(np.zeros_like(frame))
                axs[0, 1].set_title('Contornos detectados (no encontrados)')
            axs[0, 1].axis('off')

            # 3. Esquinas detectadas sobre la imagen original
            corners_overlay = cv2.addWeighted(frame, 0.7, corners_img, 0.7, 0)
            axs[1, 0].imshow(cv2.cvtColor(corners_overlay, cv2.COLOR_BGR2RGB))
            axs[1, 0].set_title(f'Esquinas detectadas {frame_idx}')
            axs[1, 0].axis('off')

            # 4. Frame cenital (warped)
            axs[1, 1].imshow(cv2.cvtColor(warped, cv2.COLOR_BGR2RGB))
            axs[1, 1].set_title(f'Frame cenital {frame_idx}')
            axs[1, 1].axis('off')

            plt.tight_layout()
            plt.show()
            # Si quieres guardar el resultado:
            # cv2.imwrite(f"frame_cenital_debug_{frame_idx}.png", warped)
            print(f"[INFO] Imagen cenital guardada como frame_cenital_debug_{frame_idx}.png")
        frame_idx += 1
    cap.release()

def normalize_court(mask, douglas_peucker_tol=0.03, kernel_size=(15, 20)):
    # 1. Rellenar huecos internos
    mask_filled = binary_fill_holes(mask).astype(np.uint8)

    # 2. Aplicar cierre morfológico con un elemento estructurante grande
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)  # Ajustar tamaño según sea necesario
    mask_closed = cv2.morphologyEx(mask_filled, cv2.MORPH_CLOSE, kernel)

    # 3. Eliminar islas y quedarse con el componente más grande
    contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask_closed

    largest_contour = max(contours, key=cv2.contourArea)
    clean_mask = np.zeros_like(mask_closed)
    cv2.drawContours(clean_mask, [largest_contour], -1, 1, thickness=cv2.FILLED)

    # 4. Extraer contorno exterior y suavizar con Douglas-Peucker
    epsilon = douglas_peucker_tol * cv2.arcLength(largest_contour, True)  # Ajustar tolerancia según sea necesario
    smoothed_contour = cv2.approxPolyDP(largest_contour, epsilon, True)

    # Crear una nueva máscara con el contorno suavizado
    final_mask = np.zeros_like(clean_mask)
    cv2.drawContours(final_mask, [smoothed_contour], -1, 1, thickness=cv2.FILLED)

    final_mask = cv2.dilate(final_mask, kernel, iterations=1)

    return final_mask

def plot_futsalcourt_debug(img, futsal_mask, polygons):
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))
    axs[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axs[0].set_title('Imagen original')
    axs[1].imshow(futsal_mask, cmap='gray')
    axs[1].set_title('Máscara fusionada futsalcourt')
    axs[2].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axs[2].set_title('Polígono futsalcourt')
    if polygons:
        height, width = img.shape[:2]
        for poly in polygons:
            poly_np = np.array(poly).reshape(-1, 2)
            # Si el polígono está normalizado (máximo <= 1.5), escalar a píxeles
            if poly_np.max() <= 1.5:
                poly_np[:, 0] *= width
                poly_np[:, 1] *= height
            patch = MplPolygon(poly_np, closed=True, fill=False, edgecolor='lime', linewidth=2)
            axs[2].add_patch(patch)
    for ax in axs:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    process_video()