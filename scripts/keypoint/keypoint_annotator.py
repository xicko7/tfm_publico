import cv2
import os
import random
from dotenv import load_dotenv
import os

load_dotenv()

# Configuración
KEYPOINTS = [
    'left_far_corner',
    'left_far_area',
    'left_far_post',
    'left_near_post',
    'left_near_area',
    'left_near_corner',
    'left_penalty',
    'left_double_penalty',
    'far_mid',
    'far_circle',
    'mid',
    'near_circle',
    'near_mid',
    'right_far_corner',
    'right_far_area',
    'right_far_post',
    'right_near_post',
    'right_near_area',
    'right_near_corner',
    'right_penalty',
    'right_double_penalty',
]
NUM_KEYPOINTS = len(KEYPOINTS)
CLASS_ID = 0  # Cambia si tienes más clases
TRAIN_DIR = "F:/TFM/keypoints_dataset/train/"
VAL_DIR = TRAIN_DIR.replace('/train/', '/val/')
INPUT_PATH = os.getenv("VIDEO_PATH")
STRIDE = 1800  # Puedes ajustar el STRIDE aquí

# Variables globales
current_kpt = 0
keypoints = []
frame = None
img_disp = None
skip_kpt = False
image_path = ""

def mouse_callback(event, x, y, flags, param):
    global current_kpt, keypoints, img_disp, skip_kpt

    if event == cv2.EVENT_LBUTTONDOWN:
        # Click izquierdo: visible (2)
        keypoints[current_kpt] = (x, y, 2)
        current_kpt += 1
        skip_kpt = False
    elif event == cv2.EVENT_RBUTTONDOWN:
        # Click derecho: ocluido (1)
        keypoints[current_kpt] = (x, y, 1)
        current_kpt += 1
        skip_kpt = False
    elif event == cv2.EVENT_MBUTTONDOWN:
        # Click rueda: no visible (0), coords a 0
        keypoints[current_kpt] = (0, 0, 0)
        current_kpt += 1
        skip_kpt = True

    if current_kpt < NUM_KEYPOINTS:
        img_disp = frame.copy()
        for idx, (px, py, v) in enumerate(keypoints):
            if v == 2:
                cv2.circle(img_disp, (int(px), int(py)), 4, (0, 255, 0), -1)  # verde
            elif v == 1:
                cv2.circle(img_disp, (int(px), int(py)), 4, (0, 0, 255), -1)  # rojo
        cv2.putText(img_disp, f'Selecciona: {KEYPOINTS[current_kpt]}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    else:
        cv2.destroyAllWindows()

def annotate_image(frame):
    global current_kpt, keypoints, img_disp, skip_kpt
    h, w = frame.shape[:2]
    img_disp = frame.copy()
    keypoints = [(0, 0, 0)] * NUM_KEYPOINTS
    current_kpt = 0
    skip_kpt = False

    cv2.namedWindow('Annotate Keypoints')
    cv2.setMouseCallback('Annotate Keypoints', mouse_callback)

    while current_kpt < NUM_KEYPOINTS:
        img_disp = frame.copy()
        for idx, (px, py, v) in enumerate(keypoints):
            if v == 2:
                cv2.circle(img_disp, (int(px), int(py)), 4, (0, 255, 0), -1)  # verde
            elif v == 1:
                cv2.circle(img_disp, (int(px), int(py)), 4, (0, 0, 255), -1)  # rojo
        cv2.putText(img_disp, f'Selecciona: {KEYPOINTS[current_kpt]}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow('Annotate Keypoints', img_disp)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:  # ESC para salir
            return
        elif key == 13:  # ENTER para marcar el resto como no visibles
            for i in range(current_kpt, NUM_KEYPOINTS):
                keypoints[i] = (0, 0, 0)
            current_kpt = NUM_KEYPOINTS
            break
        elif key == 8:  # Retroceso (Backspace) para deshacer último punto
            if current_kpt > 0:
                current_kpt -= 1
                keypoints[current_kpt] = (0, 0, 0)

    cv2.destroyAllWindows()

    # Normalizar y guardar en formato YOLO pose
    yolo_kpts = []
    for px, py, v in keypoints:
        x_norm = px / w if v > 0 else 0
        y_norm = py / h if v > 0 else 0
        yolo_kpts.extend([x_norm, y_norm, v])

    # Bounding box (puedes ajustar esto si tienes bbox real)
    xs = [px for px, py, v in keypoints if v > 0]
    ys = [py for px, py, v in keypoints if v > 0]
    if xs and ys:
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        xc = ((x_min + x_max) / 2) / w
        yc = ((y_min + y_max) / 2) / h
        bw = (x_max - x_min) / w
        bh = (y_max - y_min) / h
    else:
        xc, yc, bw, bh = 0, 0, 0, 0

    yolo_line = f"{CLASS_ID} {xc} {yc} {bw} {bh} " + " ".join([f"{x:.6f} {y:.6f} {v}" for x, y, v in zip(yolo_kpts[::3], yolo_kpts[1::3], yolo_kpts[2::3])])

    # Guardar anotación
    base = os.path.splitext(os.path.basename(image_path))[0]
    label_path = os.path.join(TRAIN_DIR + "labels/", base + '.txt')
    with open(label_path, 'w') as f:
        f.write(yolo_line + '\n')
    print(f"Anotación guardada en {label_path}")

import shutil
import glob
import numpy as np

def move_val_to_train():
    """Mueve todos los archivos de val/images y val/labels a train/images y train/labels."""
    for subfolder in ["images", "labels"]:
        val_subdir = os.path.join(VAL_DIR, subfolder)
        train_subdir = os.path.join(TRAIN_DIR, subfolder)
        if os.path.exists(val_subdir):
            for file in os.listdir(val_subdir):
                src = os.path.join(val_subdir, file)
                dst = os.path.join(train_subdir, file)
                shutil.move(src, dst)
            print(f"Movidos todos los archivos de {val_subdir} a {train_subdir}")

def split_train_val():
    """Hace un split de train a val al finalizar."""
    # Solo split por imágenes, y mover la label asociada
    train_img_dir = os.path.join(TRAIN_DIR, "images")
    train_lbl_dir = os.path.join(TRAIN_DIR, "labels")
    val_img_dir = os.path.join(VAL_DIR, "images")
    val_lbl_dir = os.path.join(VAL_DIR, "labels")
    os.makedirs(val_img_dir, exist_ok=True)
    os.makedirs(val_lbl_dir, exist_ok=True)
    img_files = sorted([f for f in os.listdir(train_img_dir) if os.path.isfile(os.path.join(train_img_dir, f))])
    n_total = len(img_files)
    n_val = int(n_total * 0.25)
    val_imgs = set(np.random.choice(img_files, n_val, replace=False))
    for img in val_imgs:
        # Mover imagen
        shutil.move(os.path.join(train_img_dir, img), os.path.join(val_img_dir, img))
        # Mover label asociada (mismo nombre pero .txt)
        label = os.path.splitext(img)[0] + ".txt"
        src_label = os.path.join(train_lbl_dir, label)
        dst_label = os.path.join(val_lbl_dir, label)
        if os.path.exists(src_label):
            shutil.move(src_label, dst_label)
    print(f"Split: {n_total-n_val} train, {n_val} val (imágenes y labels asociadas)")

if __name__ == "__main__":
    # Unificar todo en train antes de procesar
    move_val_to_train()

    cap = cv2.VideoCapture(INPUT_PATH)
    if not cap.isOpened():
        exit(1)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for frame_idx in range(0, total_frames, STRIDE):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
        # Generate a unique filename for each frame
        image_filename = f"frame_{frame_idx:06d}.jpg"
        image_path = os.path.join(TRAIN_DIR + "images/", image_filename)
        if os.path.exists(image_path):
            print(f"Imagen ya existe, saltando: {image_path}")
            continue
        annotate_image(frame)
        # Save image into output dir
        cv2.imwrite(image_path, frame)
    cap.release()

    # Split 70/30 al terminar
    split_train_val()