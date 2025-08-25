import os
import random
import shutil
import zipfile
from tqdm import tqdm

train_dir = r"F:/TFM/frames/dataset/images/train"
tmp_dir = r"F:/TFM/frames/runpod"
zip_dest = r"C:/Users/xicof/python/runpod.zip"
num_files = 25000

# Crear el directorio temporal si no existe
os.makedirs(tmp_dir, exist_ok=True)

# Listar todos los archivos en el directorio de entrenamiento
all_files = [f for f in os.listdir(train_dir)]

# Seleccionar 500 archivos aleatorios
selected_files = random.sample(all_files, min(num_files, len(all_files)))

# Copiar los archivos seleccionados al directorio temporal con barra de progreso
for filename in tqdm(selected_files, desc="Copiando archivos"):
    src = os.path.join(train_dir, filename)
    dst = os.path.join(tmp_dir, filename)
    shutil.copy2(src, dst)

# Comprimir los archivos copiados en un ZIP
with zipfile.ZipFile(zip_dest, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for filename in selected_files:
        file_path = os.path.join(tmp_dir, filename)
        zipf.write(file_path, arcname=filename)

print(f"Se han copiado y comprimido {len(selected_files)} archivos en {zip_dest}")