import os
import zipfile
from collections import defaultdict
from tqdm import tqdm  # Añadido tqdm

# Configuración
carpeta_frames = "E:/TFM/frames/"  # Carpeta donde están los frames extraídos
carpeta_destino_zip = "E:/TFM/frames/"

# Agrupar frames por nombre de vídeo
frames_por_video = defaultdict(list)
for archivo in os.listdir(carpeta_frames):
    if archivo.startswith("frame_") and archivo.endswith(".png"):
        partes = archivo.split("_")
        if len(partes) >= 3:
            nombre_video = "_".join(partes[1:-1])  # Soporta nombres con guiones bajos
            frames_por_video[nombre_video].append(archivo)

# Crear un ZIP por cada grupo de frames con barra de progreso
for nombre_video, lista_frames in tqdm(frames_por_video.items(), desc="Zipeando vídeos", unit="vídeo"):
    # if (len(lista_frames) < 700):
    #     print(f"No hay frames suficientes para el vídeo {nombre_video}. Saltando.")
    #     continue
    zip_path = os.path.join(carpeta_destino_zip, f"{nombre_video}_frames.zip")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for frame_file in tqdm(lista_frames, desc=f"{nombre_video}", unit="frame", leave=False):
            frame_path = os.path.join(carpeta_frames, frame_file)
            zipf.write(frame_path, arcname=frame_file)
            
        print(f"ZIP creado: {zip_path}")
        for frame_file in lista_frames:
            frame_path = os.path.join(carpeta_frames, frame_file)
            if os.path.exists(frame_path):
                os.remove(frame_path)

print("Compresión de frames completada.")
