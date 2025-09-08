from ultralytics import YOLO
from pathlib import Path
from tqdm import tqdm
import os
import random

MAIN_DIR = "/workspace/"
# model = YOLO(f"/workspace/runs/segment/train31/weights/best.pt")  # Cargar modelo preentrenado
model = YOLO(f"yolo11n-seg.pt")  # Cargar modelo preentrenado
# model.model.float()  # Forzar float32 para evitar errores de tipo Half/Float
model.train(data=f"{MAIN_DIR}dataset/data.yaml",
    imgsz=1024,                    # Coincidir con el tamaño de corte de SAHI
    epochs=100,                   # Suficiente para convergencia
    batch=16,                     # Ajustar según la GPU
    optimizer="AdamW",            # Mejor para segmentación
    lr0=0.001,                    # Tasa de aprendizaje inicial
    lrf=0.01,                     # Fracción final de la tasa de aprendizaje
    patience=7,                   # Paciencia para early stopping
    amp=True,                     # Entrenamiento con precisión mixta
    cos_lr=True,                  # Scheduler de coseno
    augment=True,                 # Habilitar aumentos integrados
    save=True,                    # Guardar checkpoints
    project="tfm",                # Carpeta de proyecto personalizada
    name="nano",                  # Nombre de la ejecución
    val=True,                     # Validación durante el entrenamiento
    multi_scale=True,             # Habilitar entrenamiento multiescala
    verbose=True,                 # Salida detallada
    half=True,                    # Usar FP16
    cls=10.0,                     # Peso de la pérdida de clasificación (mayor para segmentación
)

# Recopilar todas las imágenes de validación
val_images_dir = Path(f"{MAIN_DIR}dataset/images/val")
val_image_paths = sorted([str(p) for p in val_images_dir.glob("*.*") if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]])
print(f"Total imágenes de validación: {len(val_image_paths)}")

# Elegir 25 rutas aleatorias
sample_paths = random.sample(val_image_paths, min(25, len(val_image_paths)))
print("Imágenes seleccionadas:", sample_paths)

# Inferencia sobre las 25 imágenes seleccionadas
for img_path in tqdm(sample_paths, desc="Inferencia", unit="img"):
    results = model([img_path])  # Devuelve una lista de objetos Results
    for result in results:
        result.show()