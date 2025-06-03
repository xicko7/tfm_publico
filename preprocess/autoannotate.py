import os
from tqdm import tqdm
from ultralytics.data.annotator import auto_annotate
import random
import shutil

# Configura tus rutas
image_dir = "../../frames_aleatorios/"
label_output = "../../frames_cvat/labels/train"
image_output = "../../frames_cvat/images/train"

os.makedirs(label_output, exist_ok=True)
os.makedirs(image_output, exist_ok=True)

image_files = [f for f in os.listdir(image_dir) if f.endswith((".jpg", ".png"))]
random.shuffle(image_files)

# Filtrar imágenes que ya tienen label
image_files = [f for f in image_files if not os.path.exists(os.path.join(label_output, os.path.splitext(f)[0] + ".txt"))]

if image_files:
    # Procesar todas las imágenes de una vez en la GPU
    auto_annotate(
        data=[os.path.join(image_dir, f) for f in image_files],
        det_model="yolo11x-seg.pt",
        sam_model="sam2.1_l.pt",
        output_dir=label_output,
        classes=[0, 32],
        device="cuda",
        verbose=True
    )
    # Copiar imágenes procesadas a la carpeta de salida
    for image_file in tqdm(image_files, desc="Copiando imágenes procesadas"):
        shutil.copy(os.path.join(image_dir, image_file), os.path.join(image_output, image_file))
    print(f"✅ Anotaciones completadas para {len(image_files)} imágenes")
else:
    print("No hay imágenes nuevas para procesar.")
