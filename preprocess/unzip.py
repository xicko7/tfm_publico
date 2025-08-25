import os
import zipfile
import random
import shutil
from tqdm import tqdm

# Rutas
zips_dir = r"E:/TFM/frames"
train_dir = r"F:/TFM/frames/dataset/images/train"
val_dir = r"F:/TFM/frames/dataset/images/val"
tmp_dir = r"F:/TFM/frames/tmp_unzip"

# Crear carpetas destino si no existen
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)
os.makedirs(tmp_dir, exist_ok=True)

# Listar todos los zips
zip_files = [f for f in os.listdir(zips_dir) if f.lower().endswith('.zip')]

for filename in tqdm(zip_files, desc="Procesando ZIPs"):
    zip_path = os.path.join(zips_dir, filename)
    # Extraer zip a carpeta temporal
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(tmp_dir)
    # Listar imágenes extraídas
    images = [f for f in os.listdir(tmp_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)
    n_total = len(images)
    n_train = int(n_total * 0.8)
    # Selección aleatoria sin reemplazo
    train_imgs = set(random.sample(images, n_train))
    val_imgs = set(images) - train_imgs
    # Mover imágenes
    for img in tqdm(train_imgs, desc=f"Moviendo a train ({filename})", leave=False):
        shutil.move(os.path.join(tmp_dir, img), os.path.join(train_dir, img))
    for img in tqdm(val_imgs, desc=f"Moviendo a val ({filename})", leave=False):
        shutil.move(os.path.join(tmp_dir, img), os.path.join(val_dir, img))
    # Limpiar carpeta temporal
    for f in os.listdir(tmp_dir):
        os.remove(os.path.join(tmp_dir, f))

print("¡Proceso completado!")