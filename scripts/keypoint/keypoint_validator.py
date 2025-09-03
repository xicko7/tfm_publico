
import os
import cv2
import yaml
import sys
sys.path.append(os.path.dirname(__file__))
from keypoint_annotator import KEYPOINTS

# Cargar configuración desde data.yaml
def load_config(yaml_path):
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    train_dir = data['train']
    val_dir = data['val']
    kpt_shape = data['kpt_shape']
    class_names = [v for k, v in sorted(data['names'].items())]
    return train_dir, val_dir, kpt_shape, class_names

# Leer keypoints de un archivo label YOLO pose
def read_keypoints(label_path, num_kpts):
    with open(label_path, 'r') as f:
        line = f.readline().strip().split()
    # Saltar class_id y bbox (5 primeros)
    kpts = line[5:]
    keypoints = []
    for i in range(num_kpts):
        x = float(kpts[i*3])
        y = float(kpts[i*3+1])
        v = int(float(kpts[i*3+2]))
        keypoints.append((x, y, v))
    return keypoints

# Visualización

def get_reference_points(skeleton_path, num_kpts):
    img = cv2.imread(skeleton_path)
    h, w = img.shape[:2]
    ref_points = []
    idx = 0
    def mouse_callback(event, x, y, flags, param):
        nonlocal idx
        if event == cv2.EVENT_LBUTTONDOWN and idx < num_kpts:
            ref_points.append([x, y])
            cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(img, str(idx), (x+8, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            idx += 1
    cv2.namedWindow('Selecciona keypoints de referencia sobre la pista total')
    cv2.setMouseCallback('Selecciona keypoints de referencia sobre la pista total', mouse_callback)
    while idx < num_kpts:
        cv2.imshow('Selecciona keypoints de referencia sobre la pista total', img)
        cv2.putText(img, f'Selecciona: {KEYPOINTS[idx]}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        if cv2.waitKey(20) & 0xFF == 27:
            break
    cv2.destroyAllWindows()
    print("Puntos de referencia seleccionados (orden):")
    for i, pt in enumerate(ref_points):
        print(f"{i}: {pt}")
    return ref_points

if __name__ == "__main__":
    # Ajusta la ruta a tu data.yaml
    yaml_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'F:/TFM/keypoints_dataset/data.yaml'))
    train_dir, val_dir, kpt_shape, class_names = load_config(yaml_path)
    num_kpts = kpt_shape[0]
    print(f"Configuración cargada: {num_kpts} keypoints, clases: {class_names}")

    # Obtener puntos de referencia sobre la pista total
    skeleton_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'skeleton.png'))
    # print("Por favor, selecciona los keypoints de referencia sobre la pista total (skeleton.png) en el orden de las clases...")
    # ref_points = get_reference_points(skeleton_path, num_kpts)
    ref_points = [
        [0, 0],
        [0, 64],
        [0, 221],
        [0, 298],
        [0, 450],
        [0, 516],
        [156, 258],
        [258, 258],
        [516, 1],
        [516, 180],
        [516, 258],
        [516, 334],
        [516, 516],
        [1031, 0],
        [1031, 64],
        [1031, 221],
        [1031, 298],
        [1031, 450],
        [1031, 516],
        [876, 258],
        [774, 258]
    ]

    corruptos = []
    # Usar train y val
    for split in [train_dir, val_dir]:
        img_dir = os.path.abspath(os.path.join(os.path.dirname(yaml_path), split))
        lbl_dir = img_dir.replace('images', 'labels')
        img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png'))]
        img_files.sort()  # Para orden consistente
        idx = 0
        while idx < len(img_files):
            img_file = img_files[idx]
            img_path = os.path.join(img_dir, img_file)
            print(f"Procesando {img_path}...")
            label_path = os.path.join(lbl_dir, os.path.splitext(img_file)[0] + '.txt')
            if not os.path.exists(label_path):
                print(f"No label para {img_file}")
                idx += 1
                continue
            keypoints = read_keypoints(label_path, num_kpts)
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            visibles = []
            not_visibles = []
            puntos_visibles = []
            puntos_img = []
            for kidx, (x, y, v) in enumerate(keypoints):
                if v > 0:
                    px = int(x * w)
                    py = int(y * h)
                    cv2.circle(img, (px, py), 4, (0, 255, 0), -1)
                    cv2.putText(img, str(kidx), (px+6, py-6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
                    visibles.append(kidx)
                    puntos_visibles.append((px, py, kidx))
                    puntos_img.append([px, py])
                else:
                    not_visibles.append(kidx)

            for i in range(len(puntos_visibles)-1):
                x1, y1, idx1 = puntos_visibles[i]
                x2, y2, idx2 = puntos_visibles[i+1]
                cv2.line(img, (x1, y1), (x2, y2), (255, 200, 0), 2)

            if len(puntos_img) >= 4:
                import numpy as np
                ref_pts = np.array([ref_points[i] for i in visibles], dtype=np.float32)
                img_pts = np.array(puntos_img, dtype=np.float32)
                if len(ref_pts) == len(img_pts) and len(img_pts) >= 4:
                    H, mask = cv2.findHomography(img_pts, ref_pts, method=0)
                    img_skel = cv2.imread(skeleton_path)
                    img_real = cv2.imread(img_path)
                    h_skel, w_skel = img_skel.shape[:2]
                    warped = cv2.warpPerspective(img_real, H, (w_skel, h_skel))
                    cv2.imshow('Imagen real alineada sobre plantilla', warped)

                while True:
                    key = cv2.waitKey(0)
                    if key == 27:
                        cv2.destroyAllWindows()
                        exit()
                    elif key == 13:  # Enter
                        idx += 1
                        break
                    elif key == 8:  # Borrar
                        idx = max(0, idx-1)
                        break
                    elif key == 32:  # Espacio
                        print(f"Frame corrupto: {img_file}")
                        corruptos.append(img_path)
                        idx += 1
                        break
        cv2.destroyAllWindows()
    if corruptos:
        print("Frames corruptos:")
        for f in corruptos:
            print(os.path.split(f)[-1])
            # Eliminar imagen y anotación
            try:
                c_path = f
                label_path = c_path.replace('images', 'labels').replace('.jpg', '.txt').replace('.png', '.txt')
                if os.path.exists(c_path):
                    os.remove(c_path)
                    print(f"Imagen eliminada: {c_path}")
                if os.path.exists(label_path):
                    os.remove(label_path)
                    print(f"Anotación eliminada: {label_path}")
            except Exception as e:
                print(f"Error eliminando {f}: {e}")
