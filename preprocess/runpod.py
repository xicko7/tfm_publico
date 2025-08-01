import os
import tempfile
import cv2
import json
import torch
import numpy as np
import supervision as sv
import pycocotools.mask as mask_util
from pathlib import Path
from supervision.draw.color import ColorPalette

from utils.supervision_utils import CUSTOM_COLOR_MAP
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
import zipfile

"""
Hyper parameters
"""
OUTPUT_DIR = Path("outputs/grounded_sam2_hf_demo")
GROUNDING_MODEL = "IDEA-Research/grounding-dino-base" # From hugging face
SAM2_CHECKPOINT = "Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt"
SAM2_MODEL_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
TEXT_PROMPT = "sportsball. goal. player. futsalcourt."
DEVICE = "cuda"

BOX_THRESHOLD = 0.2
IOU_THRESHOLD = 0.8
FUTSALCOURT_THRESHOLD = 0.3
GOAL_THRESHOLD = 0.25
PLAYER_THRESHOLD = 0.3
SLICE_WH = (480, 480)
OVERLAP_RATIO = (0.2, 0.2)

DUMP_JSON_RESULTS = True

# create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# use bfloat16
torch.autocast(device_type=DEVICE, dtype=torch.bfloat16).__enter__()

if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# build SAM2 image predictor
sam2_checkpoint = SAM2_CHECKPOINT
model_cfg = SAM2_MODEL_CONFIG
sam2_model = build_sam2(model_cfg, sam2_checkpoint, device=DEVICE)
sam2_predictor = SAM2ImagePredictor(sam2_model)

# build grounding dino from huggingface
model_id = GROUNDING_MODEL
processor = AutoProcessor.from_pretrained(model_id)
grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(DEVICE)


# setup the input image and text prompt for SAM 2 and Grounding DINO
# VERY important: text queries need to be lowercased + end with a dot
text = TEXT_PROMPT


ZIP_FILE_PATH = "video_1_frames.zip"
EXTRACT_DIR = "extracted_images"

# Unzip image files
with zipfile.ZipFile(ZIP_FILE_PATH, 'r') as zip_ref:
    zip_ref.extractall(EXTRACT_DIR)

# Collect image paths
image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
image_paths = [str(p) for p in Path(EXTRACT_DIR).rglob('*') if p.suffix.lower() in image_extensions]


# Separar clases para futsalcourt y las demás
all_classes = [x.strip().lower() for x in TEXT_PROMPT.split('.') if x]
futsalcourt_class = [c for c in all_classes if c == "futsalcourt"]
other_classes = [c for c in all_classes if c != "futsalcourt"]

for img_path in image_paths:
    print(f"Analyzing {img_path}")
    torch.cuda.empty_cache()

    img = cv2.imread(img_path)
    detections_list = []
    class_name_to_id = {name: id for id, name in enumerate(all_classes)}
    class_id_to_name = {id: name for name, id in class_name_to_id.items()}

    # 1. Procesar futsalcourt sobre la imagen completa (sin slicing)
    if futsalcourt_class:
        with torch.no_grad():
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            inputs = processor(images=pil_img, text=". ".join(futsalcourt_class)+".", return_tensors="pt").to(DEVICE)
            outputs = grounding_model(**inputs)
            result = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=0.10,
                text_threshold=0.10,
                target_sizes=[pil_img.size[::-1]]
            )
            input_boxes = result[0]["boxes"].cpu().numpy()
            confidences = result[0]["scores"].cpu().numpy().tolist()
            if input_boxes is None or len(input_boxes) == 0:
                input_boxes = np.zeros((0, 4), dtype=np.float32)
                confidences = np.array([], dtype=np.float32)
            else:
                input_boxes = np.array(input_boxes)
                confidences = np.array(confidences)
            class_names = result[0]["labels"]
            class_ids = np.array([class_name_to_id.get(name, -1) for name in class_names], dtype=np.int32)
            detections = sv.Detections(xyxy=input_boxes, confidence=confidences, class_id=class_ids)
            detections_list.append(detections)

    # 2. Procesar las demás clases usando slicing (SAHI)
    if other_classes:
        def callback(slice: np.ndarray) -> sv.Detections:
            slice_rgb = cv2.cvtColor(slice, cv2.COLOR_BGR2RGB)
            slice_image = Image.fromarray(slice_rgb)
            with torch.no_grad():
                inputs = processor(images=slice_image, text=". ".join(other_classes)+".", return_tensors="pt").to(DEVICE)
                outputs = grounding_model(**inputs)
                result = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs.input_ids,
                    threshold=0.10,
                    text_threshold=0.10,
                    target_sizes=[slice_image.size[::-1]]
                )
                input_boxes = result[0]["boxes"].cpu().numpy()
                confidences = result[0]["scores"].cpu().numpy().tolist()
                if input_boxes is None or len(input_boxes) == 0:
                    input_boxes = np.zeros((0, 4), dtype=np.float32)
                    confidences = np.array([], dtype=np.float32)
                else:
                    input_boxes = np.array(input_boxes)
                    confidences = np.array(confidences)
                class_names = result[0]["labels"]
                class_ids = np.array([class_name_to_id.get(name, -1) for name in class_names], dtype=np.int32)
                return sv.Detections(xyxy=input_boxes, confidence=confidences, class_id=class_ids)

        slicer = sv.InferenceSlicer(
            callback=callback,
            slice_wh=SLICE_WH,
            overlap_ratio_wh=OVERLAP_RATIO,
            iou_threshold=IOU_THRESHOLD,
            overlap_filter=sv.OverlapFilter.NON_MAX_SUPPRESSION
        )
        detections = slicer(img)
        detections_list.append(detections)

    # Unir todas las detecciones
    if not detections_list:
        print(f"No detections for {img_path}. Skipping.")
        continue
    # Concatenar resultados
    all_xyxy = np.concatenate([d.xyxy for d in detections_list if d.xyxy.shape[0] > 0], axis=0) if any(d.xyxy.shape[0] > 0 for d in detections_list) else np.zeros((0,4), dtype=np.float32)
    all_conf = np.concatenate([d.confidence for d in detections_list if d.confidence.shape[0] > 0], axis=0) if any(d.confidence.shape[0] > 0 for d in detections_list) else np.array([], dtype=np.float32)
    all_class_id = np.concatenate([d.class_id for d in detections_list if d.class_id.shape[0] > 0], axis=0) if any(d.class_id.shape[0] > 0 for d in detections_list) else np.array([], dtype=np.int32)
    detections = sv.Detections(xyxy=all_xyxy, confidence=all_conf, class_id=all_class_id)

    # Filtrar detecciones inválidas (class_id == -1)
    valid_indices = [i for i, cid in enumerate(detections.class_id) if cid >= 0]
    if len(valid_indices) == 0:
        print(f"No valid objects detected for {img_path}. Skipping.")
        continue
    class_ids = detections.class_id[valid_indices]
    confidences = detections.confidence[valid_indices]
    input_boxes = detections.xyxy[valid_indices]
    class_names = [class_id_to_name[int(cid)] for cid in class_ids]

    filtered_boxes = []
    filtered_class_names = []
    filtered_confidences = []
    for i in range(len(class_names)):
        if (class_names[i] == "futsalcourt" and confidences[i] < FUTSALCOURT_THRESHOLD) \
        or (class_names[i] == "goal" and confidences[i] < GOAL_THRESHOLD) \
        or (class_names[i] == "player" and confidences[i] < PLAYER_THRESHOLD):
            continue  # Skip this annotation
        else:
            filtered_boxes.append(input_boxes[i])
            filtered_class_names.append(class_names[i])
            filtered_confidences.append(confidences[i])

    input_boxes = np.array(filtered_boxes)
    class_names = filtered_class_names
    confidences = filtered_confidences

    # Check if input_boxes is empty before calling sam2_predictor.predict
    if len(input_boxes) == 0:
        print(f"No objects detected for {img_path}. Skipping segmentation.")
        continue

    # Crear nuevo objeto Detections solo con las válidas
    valid_detections = sv.Detections(
        xyxy=input_boxes,
        confidence=np.array(confidences),
        class_id=np.array([class_name_to_id[name] for name in class_names], dtype=np.int32)
    )

    image = Image.open(img_path)
    sam2_predictor.set_image(np.array(image.convert("RGB")))
    masks, scores, logits = sam2_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=input_boxes,
        multimask_output=False,
    )

    """
    Post-process the output of the model to get the masks, scores, and logits for visualization
    """
    # convert the shape to (n, H, W)
    if masks.ndim == 4:
        masks = masks.squeeze(1)

    labels = [
        f"{class_name} {confidence:.2f}"
        for class_name, confidence
        in zip(class_names, confidences)
    ]

    box_annotator = sv.BoxAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
    annotated_frame = box_annotator.annotate(scene=img.copy(), detections=valid_detections)

    label_annotator = sv.LabelAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=valid_detections, labels=labels)

    mask_annotator = sv.MaskAnnotator(color=ColorPalette.from_hex(CUSTOM_COLOR_MAP))
    annotated_frame = mask_annotator.annotate(scene=annotated_frame, detections=valid_detections)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "mask_annotated_"+img_path.split("/")[-1]), annotated_frame)


    """
    Dump the results in standard format and save as json files
    """

    def single_mask_to_rle(mask):
        rle = mask_util.encode(np.array(mask[:, :, None], order="F", dtype="uint8"))[0]
        rle["counts"] = rle["counts"].decode("utf-8")
        return rle

    if DUMP_JSON_RESULTS:
        # convert mask into rle format
        mask_rles = [single_mask_to_rle(mask) for mask in masks]

        input_boxes = input_boxes.tolist()
        scores = scores.tolist()
        # save the results in standard format
        results = {
            "image_path": img_path,
            "annotations" : [
                {
                    "class_name": class_name,
                    "bbox": box,
                    "segmentation": mask_rle,
                    "score": score,
                }
                for class_name, box, mask_rle, score in zip(class_names, input_boxes, mask_rles, scores)
            ],
            "box_format": "xyxy",
            "img_width": image.width,
            "img_height": image.height,
        }

        with open(os.path.join(OUTPUT_DIR, "grounded_sam2_hf_model_demo_results.json"), "w") as f:
            json.dump(results, f, indent=4)