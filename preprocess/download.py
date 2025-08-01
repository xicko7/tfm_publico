import requests
import os
import cv2
import random
from tqdm import tqdm

frame_count = 12400

def download_video(url, filename):
    """
    Descarga un vídeo desde una URL y lo guarda localmente con una barra de progreso.
    """

    if not os.path.exists(filename):
        print(f"Iniciando descarga de: {url}")
        response = requests.get(url, stream=True)
        # Lanza un HTTPError para respuestas de estado de error (4xx o 5xx)
        response.raise_for_status()

        # Intenta obtener el tamaño total del contenido para la barra de progreso
        total_size_in_bytes = int(response.headers.get('content-length', 0))
        block_size = 8192 # 8 Kibibytes

        if total_size_in_bytes == 0:
            print("Advertencia: No se pudo determinar el tamaño total del vídeo. La barra de progreso no será precisa.")

        # Inicializa la barra de progreso
        progress_bar = tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True, desc=f"Descargando '{filename}'")
        with open(filename, 'wb') as f:
            for chunk in response.iter_content(chunk_size=block_size):
                # Asegura que se escribe solo el chunk si existe
                if chunk:
                    progress_bar.update(len(chunk))
                    f.write(chunk)
        progress_bar.close()
        print(f"Descarga de '{filename}' completada.")

def extract_random_frames(video_path, num_frames, output_folder):
    """
    Extrae y guarda frames aleatorios de un vídeo con una barra de progreso.
    """
    global frame_count
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Carpeta de salida creada: {output_folder}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise Exception(f"No se pudo abrir el vídeo: {video_path}. Asegúrate de que el archivo existe y es un vídeo válido.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        cap.release()
        raise ValueError(f"No se encontraron frames en el vídeo o el vídeo está corrupto: {video_path}")

    print(f"Total de frames en el vídeo: {total_frames}")

    if num_frames > total_frames:
        print(f"Advertencia: El número de frames solicitados ({num_frames}) excede el total de frames del vídeo ({total_frames}). Se extraerán todos los frames disponibles ({total_frames}).")
        num_frames_to_extract = total_frames
    else:
        num_frames_to_extract = num_frames

    # Genera un conjunto de índices aleatorios únicos y los ordena para una extracción eficiente
    # random.sample garantiza que los índices son únicos.
    random_indices = sorted(random.sample(range(total_frames), num_frames_to_extract))

    print(f"Extrayendo {num_frames_to_extract} frames aleatorios...")
    # Inicializa la barra de progreso para la extracción de frames
    progress_bar = tqdm(total=num_frames_to_extract, unit='frame', desc="Procesando frames")

    for i, frame_idx in enumerate(random_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx) # Salta al frame deseado
        ret, frame = cap.read() # Lee el frame
        if ret:
            frame_filename = os.path.join(output_folder, f"frame_{frame_count}.jpg")
            cv2.imwrite(frame_filename, frame)
            frame_count+=1
        else:
            print(f"Advertencia: No se pudo leer el frame en el índice {frame_idx}. Esto podría indicar un vídeo corrupto o un índice fuera de rango inesperado.")
        progress_bar.update(1) # Actualiza la barra de progreso
    progress_bar.close()
    cap.release() # Libera el objeto VideoCapture
    print(f"Extracción de frames completada. Guardados en: {output_folder}")


def eliminar_video(video_path):
    """Elimina el archivo de vídeo especificado."""
    if os.path.exists(video_path):
        os.remove(video_path)
        print(f"Vídeo '{video_path}' eliminado.")
    else:
        print(f"Advertencia: El vídeo '{video_path}' no existe para ser eliminado.")


num_frames_to_extract = 200 # Cantidad de frames a extraer
output_directory = "frames_aleatorios" # Carpeta donde se guardarán los frames

urls_file_path = "urls.txt"
if os.path.exists(urls_file_path):
    with open(urls_file_path, 'r') as f:
        urls = f.readlines()

    for idx, video_url in enumerate(urls):
        video_url = video_url.strip()
        if idx < 132:
            continue
        try:
            video_filename = "E:/TFM/video_" + str(idx) + ".mp4" # Nombre temporal para el archivo de vídeo descargado
            if not os.path.exists(os.path.dirname(video_filename)):
                os.makedirs(os.path.dirname(video_filename), exist_ok=True)
            print(f"\n--- Procesando URL: {video_url} ---")
            download_video(video_url, video_filename)
            # extract_random_frames(video_filename, num_frames_to_extract, output_directory)
        except Exception as e:
            print(f"Error al procesar {video_url}: {e}")
        # finally:
            # eliminar_video(video_filename) # Asegura la limpieza del archivo incluso si hay errores
