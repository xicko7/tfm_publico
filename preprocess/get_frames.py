import cv2
import os
import random
from tqdm import tqdm  # Barra de progreso

# Variables de configuración
carpetas_videos = [
    "E:/TFM/",  # Primera carpeta de vídeos
    "F:/TFM/"   # Segunda carpeta de vídeos
]
num_frames = 700  # Número de frames aleatorios por vídeo
carpeta_salida = "E:/TFM/frames/"  # Carpeta donde se guardarán los frames

# Crear carpeta de salida si no existe
os.makedirs(carpeta_salida, exist_ok=True)

# Extensiones de vídeo soportadas
extensiones = ('.mp4', '.avi', '.mov', '.mkv')

for carpeta_videos in carpetas_videos:
    print(f"Procesando carpeta: {carpeta_videos}")
    for archivo in os.listdir(carpeta_videos):
        if archivo.lower().endswith(extensiones):
            ruta_video = os.path.join(carpeta_videos, archivo)
            nombre_video = os.path.splitext(archivo)[0]
            # Comprobar cuántos frames ya existen
            frames_existentes = [f for f in os.listdir(carpeta_salida) if f.startswith(f"frame_{nombre_video}_") and f.endswith('.png')]
            num_existentes = len(frames_existentes)
            if num_existentes >= num_frames:
                print(f"Ya existen {num_existentes} frames para {archivo}. Saltando vídeo.")
                continue
            cap = cv2.VideoCapture(ruta_video)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            start_idx = 50000
            end_idx = max(total_frames - 10000, start_idx + 1)
            if end_idx <= start_idx:
                print(f"El vídeo {archivo} no tiene suficientes frames para el rango solicitado. (total: {total_frames})")
                cap.release()
                continue
            rango_indices = range(start_idx, end_idx)
            faltan = num_frames - num_existentes
            if len(rango_indices) < faltan:
                print(f"El rango de frames disponible ({len(rango_indices)}) es menor que los solicitados ({faltan}) en {archivo}.")
                indices = list(rango_indices)
            else:
                indices = sorted(random.sample(rango_indices, faltan))
            # Barra de progreso para la extracción de frames
            for idx, frame_idx in enumerate(tqdm(indices, desc=f"Extrayendo frames de {archivo}", unit="frame")):
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    nombre_frame = f"frame_{nombre_video}_{num_existentes+idx:03d}.png"
                    ruta_frame = os.path.join(carpeta_salida, nombre_frame)
                    cv2.imwrite(ruta_frame, frame)
                else:
                    print(f"No se pudo leer el frame {frame_idx} de {archivo}")
            cap.release()
            # Eliminar el vídeo tras procesarlo
            try:
                os.remove(ruta_video)
                print(f"Vídeo {archivo} eliminado tras procesar.")
            except Exception as e:
                print(f"No se pudo eliminar el vídeo {archivo}: {e}")

print("Extracción de frames completada.")