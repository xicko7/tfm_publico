import os, glob, random, yaml
from pathlib import Path
from ultralytics import YOLO
from sklearn.model_selection import KFold  # o StratifiedKFold/GroupKFold si aplica

# --- Configuración ---
ROOT = Path("/keypoints_dataset")               # raíz del dataset
IMG_DIR = ROOT / "images" / "train"                     # carpeta con todas las imágenes
LAB_DIR = ROOT / "labels" / "train"
K = 5                                                   # número de folds
BASE_YAML = ROOT / "data.yaml"                     # YAML base (names, kpt_shape, etc.)
FOLDS_DIR = "/workspace/kp_folds"                           # aquí guardaremos listas y yamls
FOLDS_DIR.mkdir(parents=True, exist_ok=True)

# --- Cargar lista de imágenes con label correspondiente ---
imgs = sorted([p for p in IMG_DIR.glob("*.*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
paired = []
for im in imgs:
    lab = LAB_DIR / (im.stem + ".txt")
    if lab.exists():
        paired.append(im)
    # si quieres, reporta los que no tienen label

print(f"Imágenes con label: {len(paired)}")

# --- Partición en KFold (si sólo tienes 1 clase o pose 'persona') ---
kf = KFold(n_splits=K, shuffle=True, random_state=42)
folds = list(kf.split(paired))

# --- Para cada fold, escribir train/val .txt y YAML correspondiente ---
fold_yamls = []
for i, (tr_idx, va_idx) in enumerate(folds, start=1):
    train_list = [str(paired[j]) for j in tr_idx]
    val_list   = [str(paired[j]) for j in va_idx]

    train_txt = FOLDS_DIR / f"train_f{i}.txt"
    val_txt   = FOLDS_DIR / f"val_f{i}.txt"
    train_txt.write_text("\n".join(train_list))
    val_txt.write_text("\n".join(val_list))

    # Cargar YAML base y crear uno específico por fold
    base = yaml.safe_load(open(BASE_YAML, "r"))
    # Sustituimos 'train' y 'val' por ficheros .txt (YOLO soporta file lists)
    base["train"] = str(train_txt)
    base["val"]   = str(val_txt)

    fold_yaml = FOLDS_DIR / f"data_fold_{i}.yaml"
    with open(fold_yaml, "w") as f:
        yaml.safe_dump(base, f, sort_keys=False)
    fold_yamls.append(fold_yaml)

# --- Entrenamiento por fold ---
all_metrics = []
for i, yml in enumerate(fold_yamls, start=1):
    print(f"\n=== Fold {i}/{K} ===")
    model = YOLO("/runs/pose/train4/weights/best.pt")  # o tu checkpoint de partida

    # Mantén las mismas augmentations y argumentos que usas normalmente
    model.train(
        data='/keypoints_dataset/data.yaml',
        epochs=300,            # Fewer epochs to avoid overfitting
        imgsz=1024,            # Standard size
        batch=32,             # Adjusted for T4 (can try 16 or 32)
        device=0,             # Use GPU
        lr0=0.001,            # Initial learning rate
        lrf=0.00001,           # Final learning rate
        cos_lr=True,         # Disable cosine learning rate
        optimizer='AdamW',    # More stable optimizer for small datasets
        patience=250,          # Early stopping if no improvement
        pretrained=True,      # Transfer learning
        dropout=0.1,         # Light regularization
        val=True,             # Validation during training

        # Augmentations específicas para tu caso
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
        degrees=20.0,
        translate=0.15,
        scale=0.6,
        shear=5.0,
        perspective=0.001,
        fliplr=0.0,  # no flip
        flipud=0.0,  # no flip
        mosaic=0.0,  # desactivado
        mixup=0.0,   # desactivado
        erasing=0.1,

    )

    # Validar explícitamente sobre el val de este fold (opcional: cargar best.pt)
    metrics = model.val(data=str(yml))
    # Métricas de pose típicas:
    print("pose mAP50-95:", metrics.pose.map, " | mAP50:", metrics.pose.map50)
    all_metrics.append((metrics.pose.map, metrics.pose.map50))

# --- Agregación de resultados ---
import numpy as np

# Extraer métricas individuales
maps      = np.array([m[0] for m in all_metrics])
maps50    = np.array([m[1] for m in all_metrics])
mprec     = np.array([m[2] if len(m) > 2 else np.nan for m in all_metrics])  # Precisión media
mrec      = np.array([m[3] if len(m) > 3 else np.nan for m in all_metrics])  # Recall medio
f1s       = np.array([m[4] if len(m) > 4 else np.nan for m in all_metrics])  # F1-score medio

print("\n========== Resumen K-Fold ==========")
print(f"mAP50-95: mean={maps.mean():.4f}  std={maps.std():.4f}")
print(f"mAP50:    mean={maps50.mean():.4f} std={maps50.std():.4f}")
if not np.isnan(mprec).all():
    print(f"Precisión media: mean={mprec.mean():.4f} std={mprec.std():.4f}")
if not np.isnan(mrec).all():
    print(f"Recall medio:    mean={mrec.mean():.4f} std={mrec.std():.4f}")
if not np.isnan(f1s).all():
    print(f"F1-score medio:  mean={f1s.mean():.4f} std={f1s.std():.4f}")
