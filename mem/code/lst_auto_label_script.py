import sys
MAIN_DIR = "/workspace/"
sys.path.append(MAIN_DIR + "Grounded-SAM-2")

import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # or ':16:8'

import torch
torch.use_deterministic_algorithms(True)

import os
import cv2
import json
import torch
import numpy as np
import supervision as sv
import pycocotools.mask as mask_util
from pathlib import Path
from supervision.draw.color import ColorPalette
from tqdm import tqdm

from utils.supervision_utils import CUSTOM_COLOR_MAP
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import zipfile
from datetime import date
import shutil

"""
Hyper parameters
"""

# --- Configuración de estructura YOLO ---
OUTPUT_DIR = Path("dataset")
IMAGES_DIR = OUTPUT_DIR / "images"
LABELS_DIR = OUTPUT_DIR / "labels"
TRAIN_IMAGES_DIR = IMAGES_DIR / "train"
VAL_IMAGES_DIR = IMAGES_DIR / "val"
TRAIN_LABELS_DIR = LABELS_DIR / "train"
VAL_LABELS_DIR = LABELS_DIR / "val"

GENERATE_ANNOTATED_IMAGES = False
GROUNDING_MODEL = "IDEA-Research/grounding-dino-base" # From hugging face
SAM2_CHECKPOINT = "Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt"
SAM2_MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
TEXT_PROMPT = "sportsball. goal. player. futsalcourt."
DEVICE = "cuda"
BOX_THRESHOLD = 0.2
TEXT_THRESHOLD = 0.2
FUTSALCOURT_THRESHOLD = 0.2
GOAL_THRESHOLD = 0.4
BALL_THRESHOLD = 0.25
PLAYER_THRESHOLD = 0.35
IOU_THRESHOLD = 0.1
SLICE_WH = (512, 512)
OVERLAP_RATIO = (0.1, 0.1)
SKIP_UNZIP = False

# Crear estructura de carpetas YOLO
for d in [TRAIN_IMAGES_DIR, VAL_IMAGES_DIR, TRAIN_LABELS_DIR, VAL_LABELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# build SAM2 image predictor
sam2_model = build_sam2(SAM2_MODEL_CONFIG, SAM2_CHECKPOINT, device=DEVICE)
sam2_predictor = SAM2ImagePredictor(sam2_model)

# build grounding dino from huggingface
processor = AutoProcessor.from_pretrained(GROUNDING_MODEL)
grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(GROUNDING_MODEL).to(DEVICE)

# Procesar todos los ZIP
workspace_dir = Path(MAIN_DIR)

if not SKIP_UNZIP:
    zip_files = sorted(workspace_dir.glob("*.zip"))
    print(f"ZIPs encontrados: {[str(z) for z in zip_files]}")

    all_image_paths = []
    for zip_path in zip_files:
        extract_dir = workspace_dir / f"extracted_{zip_path.stem}"
        print(f"Extrayendo {zip_path} en {extract_dir}")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        # Recopilar rutas de imágenes de este ZIP
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        zip_image_paths = [str(p) for p in extract_dir.rglob('*') if p.suffix.lower() in image_extensions]
        all_image_paths.extend(zip_image_paths)
        os.remove(zip_path)

    print(f"Total de imágenes encontradas en todos los ZIP: {len(all_image_paths)}")

    # Dividir en train/val (80/20)
    from sklearn.model_selection import train_test_split
    train_imgs, val_imgs = train_test_split(all_image_paths, test_size=0.2, random_state=42)

    # Copiar imágenes a carpetas YOLO
    def copy_images_to_yolo_folder(image_paths, dest_dir):
        for img_path in image_paths:
            dest_path = Path(dest_dir) / Path(img_path).name
            if not dest_path.exists():
                shutil.copy2(img_path, dest_path)

    copy_images_to_yolo_folder(train_imgs, TRAIN_IMAGES_DIR)
    copy_images_to_yolo_folder(val_imgs, VAL_IMAGES_DIR)

    # Remove original extracted images after copying
    for img_path in train_imgs + val_imgs:
        os.remove(img_path)

# Separar clases para futsalcourt y las demas
all_classes = [x.strip().lower() for x in TEXT_PROMPT.split('.') if x]
non_sahi_classes = ["futsalcourt"]
sahi_classes = [c for c in all_classes if not(c in non_sahi_classes)]

# --- Modularización y arquitectura limpia ---

def mask_to_yolo_polygon(mask, img_w, img_h):
    # Encuentra contornos (polígonos) en la mascara binaria
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if len(contour) < 6:  # YOLO requiere al menos 3 puntos (6 valores)
            continue
        # Normaliza los puntos
        poly = contour.squeeze(1)
        poly = poly.astype(np.float32)
        poly[:, 0] /= img_w
        poly[:, 1] /= img_h
        polygons.append(poly.flatten().tolist())
    return polygons

def get_class_dicts(text_prompt):
    all_classes = [x.strip().lower() for x in text_prompt.split('.') if x]
    class_name_to_id = {name: idx for idx, name in enumerate(all_classes)}
    class_id_to_name = {idx: name for name, idx in class_name_to_id.items()}
    return all_classes, class_name_to_id, class_id_to_name

def detect_objects(img, processor, grounding_model, class_name_to_id, non_sahi_classes, sahi_classes, device):
    detections_list = []
    def run_detection(image, classes):
        with torch.no_grad():
            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            inputs = processor(images=pil_img, text=". ".join(classes)+".", return_tensors="pt").to(device)
            outputs = grounding_model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=BOX_THRESHOLD,
                text_threshold=TEXT_THRESHOLD,
                target_sizes=[pil_img.size[::-1]]
)
            input_boxes = result[0]["boxes"].cpu().numpy() if result[0]["boxes"] is not None else np.zeros((0, 4), dtype=np.float32)
            confidences = result[0]["scores"].cpu().numpy() if result[0]["scores"] is not None else np.array([], dtype=np.float32)
            class_names = result[0]["labels"]
            class_ids = np.array([class_name_to_id.get(name, -1) for name in class_names], dtype=np.int32)
            return sv.Detections(xyxy=input_boxes, confidence=confidences, class_id=class_ids) if input_boxes.shape[0] > 0 else sv.Detections(xyxy=np.zeros((0,4), dtype=np.float32), confidence=np.array([], dtype=np.float32), class_id=np.array([], dtype=np.int32))

    if non_sahi_classes:
        detections = run_detection(img, non_sahi_classes)
        if detections.xyxy.shape[0] > 0:
            detections_list.append(detections)
    if sahi_classes:
        def callback(slice_img: np.ndarray) -> sv.Detections:
            return run_detection(slice_img, sahi_classes)
        slicer = sv.InferenceSlicer(
            callback=callback,
            slice_wh=SLICE_WH,
            overlap_ratio_wh=None,
            overlap_wh=OVERLAP_RATIO,
            iou_threshold=IOU_THRESHOLD,
            overlap_filter=sv.OverlapFilter.NON_MAX_MERGE
)
        detections = slicer(img)
        if detections.xyxy.shape[0] > 0:
            detections_list.append(detections)
    return detections_list

def filter_and_prepare_detections(detections_list, class_id_to_name, class_name_to_id):
    if not detections_list:
        return None, None, None, None, None
    all_xyxy = np.concatenate([d.xyxy for d in detections_list], axis=0) if any(d.xyxy.shape[0] > 0 for d in detections_list) else np.zeros((0,4), dtype=np.float32)
    all_conf = np.concatenate([d.confidence for d in detections_list], axis=0) if any(d.confidence.shape[0] > 0 for d in detections_list) else np.array([], dtype=np.float32)
    all_class_id = np.concatenate([d.class_id for d in detections_list], axis=0) if any(d.class_id.shape[0] > 0 for d in detections_list) else np.array([], dtype=np.int32)
    if all_xyxy.shape[0] == 0:
        return None, None, None, None, None
    detections = sv.Detections(xyxy=all_xyxy, confidence=all_conf, class_id=all_class_id)
    valid_indices = np.where(detections.class_id >= 0)[0]
    if len(valid_indices) == 0:
        return None, None, None, None, None
    class_ids = detections.class_id[valid_indices]
    confidences = detections.confidence[valid_indices]
    input_boxes = detections.xyxy[valid_indices]
    class_names = [class_id_to_name[int(cid)] for cid in class_ids]
    return input_boxes, class_names, confidences, detections, valid_indices

def apply_thresholds(input_boxes, class_names, confidences):
    keep = []
    for i, name in enumerate(class_names):
        conf = confidences[i]
        if (name == "futsalcourt" and conf < FUTSALCOURT_THRESHOLD) or \
           (name == "goal" and conf < GOAL_THRESHOLD) or \
           (name == "sportsball" and conf < BALL_THRESHOLD) or \
           (name == "player" and conf < PLAYER_THRESHOLD):
            continue
        keep.append(i)
    if not keep:
        return np.empty((0,4)), [], []
    input_boxes = input_boxes[keep]
    class_names = [class_names[i] for i in keep]
    confidences = [confidences[i] for i in keep]
    return input_boxes, class_names, confidences

def process_image_yolo(img_path, processor, grounding_model, sam2_predictor, class_name_to_id, class_id_to_name, non_sahi_classes, sahi_classes, labels_dir):
    img = cv2.imread(img_path)
    detections_list = detect_objects(img, processor, grounding_model, class_name_to_id, non_sahi_classes, sahi_classes, DEVICE)
    input_boxes, class_names, confidences, _, _ = filter_and_prepare_detections(detections_list, class_id_to_name, class_name_to_id)
    if input_boxes is None or len(input_boxes) == 0:
        print(f"No objetos validos en {img_path}. Se omite.")
        return
    input_boxes, class_names, confidences = apply_thresholds(input_boxes, class_names, confidences)
    if len(input_boxes) == 0:
        print(f"No objetos tras umbrales en {img_path}. Se omite.")
        return
    valid_mask = np.array([class_name_to_id.get(name, -1) != -1 for name in class_names])
    if not np.any(valid_mask):
        print(f"No clases validas en {img_path}. Se omite.")
        return
    input_boxes = input_boxes[valid_mask]
    class_names = [name for i, name in enumerate(class_names) if valid_mask[i]]
    confidences = [conf for i, conf in enumerate(confidences) if valid_mask[i]]

    image = Image.open(img_path)
    img_w, img_h = image.size
    sam2_predictor.set_image(np.array(image.convert("RGB")))
    masks, scores, _ = sam2_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )
    if masks.ndim == 4:
        masks = masks.squeeze(1)

    # Guardar anotaciones en formato YOLO
    label_file = os.path.join(labels_dir, os.path.splitext(os.path.basename(img_path))[0] + '.txt')
    with open(label_file, 'w') as f:
        for idx, (class_name, mask) in enumerate(zip(class_names, masks)):
            polygons = mask_to_yolo_polygon(mask, img_w, img_h)
            if not polygons:
                continue
            class_id = class_name_to_id[class_name]
            for poly in polygons:
                # YOLOv8: class_id x1 y1 x2 y2 ... xn yn (todos normalizados)
                line = f"{class_id} " + " ".join(f"{v:.6f}" for v in poly)
                f.write(line + "\n")

    if GENERATE_ANNOTATED_IMAGES:
        detections = sv.Detections(
            xyxy=input_boxes,
            confidence=np.array(confidences),
            mask=masks.astype(bool),
            class_id=np.array([class_name_to_id[name] for name in class_names], dtype=np.int32)
)
        box_annotator = sv.BoxAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
        annotated_frame = box_annotator.annotate(scene=img.copy(), detections=detections)
        label_annotator = sv.LabelAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
        labels = [f"{n} {c:.2f}" for n, c in zip(class_names, confidences)]
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
        mask_annotator = sv.MaskAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
        annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=detections)
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"annotated_{os.path.basename(img_path)}"), annotated_frame)

def main():
    all_classes, class_name_to_id, class_id_to_name = get_class_dicts(TEXT_PROMPT)
    non_sahi_classes = ["futsalcourt"]
    sahi_classes = [c for c in all_classes if c not in non_sahi_classes]

    print(f"Procesando {len(train_imgs)} imágenes para entrenamiento y {len(val_imgs)} para validación...")

    # Procesar imágenes de entrenamiento
    for img_path in tqdm(train_imgs, desc="Entrenamiento", unit="img"):
        torch.cuda.empty_cache()
        process_image_yolo(
            str(Path(TRAIN_IMAGES_DIR) / Path(img_path).name),
            processor,
            grounding_model,
            sam2_predictor,
            class_name_to_id,
            class_id_to_name,
            non_sahi_classes,
            sahi_classes,
            str(TRAIN_LABELS_DIR)
)

    # Procesar imágenes de validación
    for img_path in tqdm(val_imgs, desc="Validación", unit="img"):
        torch.cuda.empty_cache()
        process_image_yolo(
            str(Path(VAL_IMAGES_DIR) / Path(img_path).name),
            processor,
            grounding_model,
            sam2_predictor,
            class_name_to_id,
            class_id_to_name,
            non_sahi_classes,
            sahi_classes,
            str(VAL_LABELS_DIR)
)

    print(f"\nAnotaciones YOLO guardadas en: {LABELS_DIR}")

if __name__ == "__main__":
    main()
