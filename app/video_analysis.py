import os
from easydict import EasyDict # For DeepSORT config
import random
import torch
from tqdm import tqdm # Usar tqdm estándar
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np
from ultralytics import YOLO

YOLO_MODEL_PATH = 'yolov8x.pt'
DEEPSORT_WEIGHTS_PATH = "ckpt.t7" # DeepSORT ReID model weights
DEEPSORT_REPO_PATH = './deep_sort_pytorch'
OUTPUT_VIDEO_PATH = '/mnt/c/Users/xicof/OneDrive - Universidade da Coruña/Escritorio/output.mp4'
CONFIDENCE_THRESHOLD = 0.00001  # Umbral muy bajo para aceptar más detecciones
MAX_AGE = 600  # Max number of frames a track can be lost before being deleted
N_INIT = 5    # Min number of consecutive detections to start a new track
MAX_IOU_DISTANCE = 5 # Max IoU distance for matching detections with tracks
CLASSES_TO_TRACK = [0, 32] # COCO: Persona, sportsball

def get_device():
    """Devuelve 'cuda' si hay GPU disponible, si no 'cpu'."""
    if torch.cuda.is_available():
        print(f"[INFO] GPU detectada: {torch.cuda.get_device_name(0)}")
        return 'cuda'
    print("[WARNING] No se detectó GPU, se usará CPU.")
    return 'cpu'
device = get_device()
print(f"YOLO_MODEL_PATH: {YOLO_MODEL_PATH}")
print(f"DEEPSORT_WEIGHTS_PATH: {DEEPSORT_WEIGHTS_PATH}")
print(f"OUTPUT_VIDEO_PATH: {OUTPUT_VIDEO_PATH}")

# Importaciones de DeepSORT (del repo clonado)
try:
    from deep_sort import DeepSort
    from utils.parser import get_config # utils.parser is in deep_sort_pytorch/utils/parser.py
    print("DeepSort y utils.parser importados exitosamente.")
except ImportError as e:
    print(f"[FATAL ERROR] Error al importar DeepSort o utils.parser: {e}")
    print(f"Asegúrate de que el repositorio 'deep_sort_pytorch' fue clonado en '{DEEPSORT_REPO_PATH}' y que esta ruta fue añadida a sys.path.")
    raise e # Re-lanzar el error para detener la ejecución

def get_color_for_track(track_id):
    """
    Genera un color único y consistente para cada track_id.
    """
    random.seed(track_id)
    r = random.randint(64, 255)
    g = random.randint(64, 255)
    b = random.randint(64, 255)
    return (int(r), int(g), int(b))

def initialize_yolo(model_path):
    """Carga el modelo YOLOv8 desde el path indicado."""
    print(f"[INFO] Cargando modelo YOLO desde {model_path}...")
    if not os.path.exists(model_path):
        print(f"[ERROR] Archivo del modelo YOLO '{model_path}' NO ENCONTRADO.")
        return None
    try:
        model = YOLO(model_path)
        if device == 'cuda':
            model.to('cuda')
        print(f"[INFO] Modelo YOLO cargado en dispositivo: {device}")
        return model
    except Exception as e:
        print(f"[ERROR] Cargando modelo YOLO: {e}")
        print(traceback.format_exc())
        return None
    
def initialize_deepsort(weights_path):
    """Inicializa el tracker DeepSORT con los pesos indicados."""
    print(f"[INFO] Inicializando DeepSORT con pesos desde {weights_path}...")
    if not os.path.exists(weights_path):
        print(f"[ERROR] Archivo de pesos DeepSORT '{weights_path}' NO ENCONTRADO.")
        return None

    try:
        cfg = get_config() # Returns an EasyDict

        # Path to the DeepSORT YAML config file within the cloned repository
        config_deepsort_yaml_path = os.path.join(DEEPSORT_REPO_PATH, "configs/deep_sort.yaml")

        if not os.path.exists(config_deepsort_yaml_path):
            print(f"[WARNING] El archivo YAML de DeepSort '{config_deepsort_yaml_path}' no se encontró. Se usará la configuración por defecto y se sobrescribirán los parámetros clave manualmente.")
        else:
             print(f"[INFO] Cargando configuración DeepSORT desde {config_deepsort_yaml_path}")
             cfg.merge_from_file(config_deepsort_yaml_path)

        # Ensure DEEPSORT section exists in cfg
        if 'DEEPSORT' not in cfg:
             print("[WARNING] La sección DEEPSORT no se encontró en la configuración. Creando estructura DEEPSORT.")
             cfg.DEEPSORT = EasyDict()

        # Override/set important parameters
        cfg.DEEPSORT.REID_CKPT = weights_path
        cfg.DEEPSORT.MAX_DIST = cfg.DEEPSORT.get('MAX_DIST', 0.2) # Default if not in YAML
        cfg.DEEPSORT.MAX_IOU_DISTANCE = MAX_IOU_DISTANCE
        cfg.DEEPSORT.MAX_AGE = MAX_AGE
        cfg.DEEPSORT.N_INIT = N_INIT
        cfg.DEEPSORT.NN_BUDGET = cfg.DEEPSORT.get('NN_BUDGET', 100) # Default if not in YAML

        # Forzar uso de GPU si está disponible
        use_cuda = (device == 'cuda')
        if use_cuda:
            print("[INFO] DeepSORT usará la GPU para la extracción de características.")
        else:
            print("[WARNING] DeepSORT usará la CPU. El rendimiento será menor.")

        deepsort_tracker = DeepSort(
            cfg.DEEPSORT.REID_CKPT,
            max_dist=cfg.DEEPSORT.MAX_DIST,
            max_iou_distance=cfg.DEEPSORT.MAX_IOU_DISTANCE,
            max_age=cfg.DEEPSORT.MAX_AGE,
            n_init=cfg.DEEPSORT.N_INIT,
            nn_budget=cfg.DEEPSORT.NN_BUDGET,
            use_cuda=use_cuda
        )
        print("[INFO] DeepSORT inicializado exitosamente.")
        return deepsort_tracker
    except AttributeError as e:
        print(f"[ERROR] Inicializando DeepSORT (AttributeError): {e}.")
        print("Esto podría indicar un problema con la estructura de la configuración 'cfg' o la implementación de DeepSort.")
        print(traceback.format_exc())
        return None
    except Exception as e:
        print(f"[ERROR] Excepción general inicializando DeepSORT: {e}")
        print(traceback.format_exc())
        return None
    


def process_frame_for_video(frame, yolo_model, deepsort_tracker, class_names_map, tracked_objects_info, frame_num, current_time):
    # YOLOv8 inference
    results = yolo_model(frame, verbose=False, device=device)

    detections_for_deepsort = []
    if results and results[0].boxes:
        if results[0].boxes.data is not None:
            for det_data in results[0].boxes.data.cpu().numpy(): # [x1, y1, x2, y2, conf, class_id]
                x1, y1, x2, y2, confidence, class_id_float = det_data
                class_id = int(class_id_float)

                if confidence > CONFIDENCE_THRESHOLD:
                    if not CLASSES_TO_TRACK or class_id in CLASSES_TO_TRACK:
                        w, h = x2 - x1, y2 - y1
                        center_x = x1 + w / 2
                        center_y = y1 + h / 2
                        detections_for_deepsort.append(([center_x, center_y, w, h], confidence, class_id))
        else:
             print("[WARNING] results[0].boxes.data is None. No bounding box data from YOLO.")

    # Prepare data for DeepSORT update
    if detections_for_deepsort:
        bboxes_xywh = np.array([d[0] for d in detections_for_deepsort])
        confs = np.array([d[1] for d in detections_for_deepsort])
        clss = np.array([d[2] for d in detections_for_deepsort])
        outputs = deepsort_tracker.update(bboxes_xywh, confs, clss, frame)
    else:
        outputs = deepsort_tracker.update(np.empty((0,4)), np.empty((0,)), np.empty((0,)), frame)

    # --- Procesamiento de la Salida de DeepSORT (Tupla) ---
    tracked_objects_array = outputs[0] if isinstance(outputs, tuple) and len(outputs) > 0 else np.empty((0, 6))

    # --- ACTUALIZAR INFORMACIÓN DE TRACKS ---
    # Keep track of which tracks were seen in the current frame
    current_frame_track_ids = set()

    if tracked_objects_array is not None and len(tracked_objects_array) > 0:
        for single_track_result in tracked_objects_array:

            if not isinstance(single_track_result, np.ndarray) or len(single_track_result) < 6:
                print(f"[WARNING] Fila de resultado de seguimiento inesperada: {single_track_result}. Ignorando.")
                continue

            try:
                x1_track = int(float(single_track_result[0]))
                y1_track = int(float(single_track_result[1]))
                x2_track = int(float(single_track_result[2]))
                y2_track = int(float(single_track_result[3]))
                class_id_track = int(float(single_track_result[4]))
                track_id = int(float(single_track_result[5]))

                current_frame_track_ids.add(track_id) # Add this track ID to the set of tracks seen in this frame

                # Check if this track_id is already in our info dictionary
                if track_id not in tracked_objects_info:
                    # This is a new track
                    # Use the class_id from the first detection that initiated this track
                    # (DeepSORT's output includes the class_id from the matching detection)
                    tracked_objects_info[track_id] = TrackInfo(track_id, class_id_track, frame_num, current_time)

                # Update the information for the track
                # Store the bounding box coordinates (x1, y1, x2, y2)
                tracked_objects_info[track_id].update([x1_track, y1_track, x2_track, y2_track], frame_num, current_time)


            except (TypeError, ValueError, IndexError) as e:
                print(f"[ERROR] Error processing track result row for info update: {single_track_result}. Error: {e}")
                continue # Continue to next track result

            # ... (rest of the drawing code using the successfully extracted variables) ...

            class_name = "Objeto"
            if class_id_track in class_names_map:
                class_name = class_names_map[class_id_track]
            else:
                 class_name = f"Clase {class_id_track}"

            color = get_color_for_track(track_id)
            text_color = (0, 0, 0) # Black text
            bg_color = color # Use the same color for background

            label = f"ID:{track_id} {class_name}"

            # Draw bounding box
            if x1_track >= 0 and y1_track >= 0 and x2_track >= x1_track and y2_track >= y1_track:
                 cv2.rectangle(frame, (x1_track, y1_track), (x2_track, y2_track), color, 2)
            else:
                 print(f"[WARNING] Coordenadas de bounding box no válidas para dibujar: ({x1_track}, {y1_track}, {x2_track}, {y2_track}). Saltando dibujo.")
                 continue

            # Prepare text properties
            font_scale = 0.6
            font_thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)

            # Position text box
            text_x = x1_track
            text_y = y1_track - baseline - 2
            if text_y - text_height < 0:
                text_y = y2_track + text_height + baseline + 2

            # Draw background for text
            bg_rect_x1 = text_x
            bg_rect_y1 = text_y - text_height - baseline
            bg_rect_x2 = text_x + text_width
            bg_rect_y2 = text_y + baseline

            frame_h, frame_w = frame.shape[:2]

            bg_rect_x1 = max(0, bg_rect_x1)
            bg_rect_y1 = max(0, bg_rect_y1)
            bg_rect_x2 = min(frame_w, bg_rect_x2)
            bg_rect_y2 = min(frame_h, bg_rect_y2)

            if bg_rect_x2 > bg_rect_x1 and bg_rect_y2 > bg_rect_y1:
                 cv2.rectangle(frame, (bg_rect_x1, bg_rect_y1), (bg_rect_x2, bg_rect_y2), bg_color, -1)

            # Draw text
            text_put_x = text_x
            text_put_y = text_y - (baseline // 2)

            text_put_x = max(0, text_put_x)
            text_put_y = max(text_height + baseline, text_put_y)


            cv2.putText(frame, label, (text_put_x, text_put_y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, font_thickness, cv2.LINE_AA)

    # --- Marcar tracks que NO fueron vistos en este frame como inactivos ---
    # Iterate through all tracks currently stored
    # If a track is active (was seen in the previous frame) but not in the current_frame_track_ids set, deactivate it
    for track_id, info in tracked_objects_info.items():
         if info.is_active and track_id not in current_frame_track_ids:
              info.deactivate(frame_num, current_time)

    return frame


class TrackInfo:
    def __init__(self, track_id, class_id, start_frame, start_time):
        self.track_id = track_id
        self.class_id = class_id
        self.start_frame = start_frame
        self.start_time = start_time
        self.end_frame = None
        self.end_time = None
        self.positions = [] # Store history of bounding box positions [x1, y1, x2, y2]
        self.is_active = True # Flag to indicate if the track is currently being tracked

    def update(self, bbox, frame_num, timestamp):
        self.end_frame = frame_num
        self.end_time = timestamp
        self.positions.append(bbox)
        self.is_active = True

    def deactivate(self, frame_num, timestamp):
        if self.is_active:
            self.end_frame = frame_num
            self.end_time = timestamp
            self.is_active = False


def process_frame_parallel(args):
    frame_b, result, frame_num, current_time_b, deepsort_tracker, class_names_map, tracked_objects_info = args
    detections_for_deepsort = []
    if result and result.boxes:
        if result.boxes.data is not None:
            for det_data in result.boxes.data.cpu().numpy():
                x1, y1, x2, y2, confidence, class_id_float = det_data
                class_id = int(class_id_float)
                if confidence > CONFIDENCE_THRESHOLD:
                    if not CLASSES_TO_TRACK or class_id in CLASSES_TO_TRACK:
                        w, h = x2 - x1
                        center_x = x1 + w / 2
                        center_y = y1 + h / 2
                        detections_for_deepsort.append(([center_x, center_y, w, h], confidence, class_id))
    if detections_for_deepsort:
        bboxes_xywh = np.array([d[0] for d in detections_for_deepsort])
        confs = np.array([d[1] for d in detections_for_deepsort])
        clss = np.array([d[2] for d in detections_for_deepsort])
        outputs = deepsort_tracker.update(bboxes_xywh, confs, clss, frame_b)
    else:
        outputs = deepsort_tracker.update(np.empty((0,4)), np.empty((0,)), np.empty((0,)), frame_b)
    tracked_objects_array = outputs[0] if isinstance(outputs, tuple) and len(outputs) > 0 else np.empty((0, 6))
    current_frame_track_ids = set()
    if tracked_objects_array is not None and len(tracked_objects_array) > 0:
        for single_track_result in tracked_objects_array:
            if not isinstance(single_track_result, np.ndarray) or len(single_track_result) < 6:
                continue
            try:
                x1_track = int(float(single_track_result[0]))
                y1_track = int(float(single_track_result[1]))
                x2_track = int(float(single_track_result[2]))
                y2_track = int(float(single_track_result[3]))
                class_id_track = int(float(single_track_result[4]))
                track_id = int(float(single_track_result[5]))
                current_frame_track_ids.add(track_id)
                if track_id not in tracked_objects_info:
                    tracked_objects_info[track_id] = TrackInfo(track_id, class_id_track, frame_num, current_time_b)
                tracked_objects_info[track_id].update([x1_track, y1_track, x2_track, y2_track], frame_num, current_time_b)
            except (TypeError, ValueError, IndexError):
                continue
            class_name = class_names_map.get(class_id_track, f"Clase {class_id_track}")
            color = get_color_for_track(track_id)
            text_color = (0, 0, 0)
            bg_color = color
            label = f"ID:{track_id} {class_name}"
            if x1_track >= 0 and y1_track >= 0 and x2_track >= x1_track and y2_track >= y1_track:
                cv2.rectangle(frame_b, (x1_track, y1_track), (x2_track, y2_track), color, 2)
            font_scale = 0.6
            font_thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            text_x = x1_track
            text_y = y1_track - baseline - 2
            if text_y - text_height < 0:
                text_y = y2_track + text_height + baseline + 2
            bg_rect_x1 = max(0, text_x)
            bg_rect_y1 = max(0, text_y - text_height - baseline)
            bg_rect_x2 = min(frame_b.shape[1], text_x + text_width)
            bg_rect_y2 = min(frame_b.shape[0], text_y + baseline)
            if bg_rect_x2 > bg_rect_x1 and bg_rect_y2 > bg_rect_y1:
                cv2.rectangle(frame_b, (bg_rect_x1, bg_rect_y1), (bg_rect_x2, bg_rect_y2), bg_color, -1)
            text_put_x = max(0, text_x)
            text_put_y = max(text_height + baseline, text_y - (baseline // 2))
            cv2.putText(frame_b, label, (text_put_x, text_put_y),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, font_thickness, cv2.LINE_AA)
    for track_id, info in tracked_objects_info.items():
        if info.is_active and track_id not in current_frame_track_ids:
            info.deactivate(frame_num, current_time_b)
    return frame_b, tracked_objects_info

def run_video_analysis(video_path, batch_size=4):
    global OUTPUT_VIDEO_PATH

    video_source_path = video_path

    yolo_model = initialize_yolo(YOLO_MODEL_PATH)
    if yolo_model is None:
        print("[FATAL ERROR] Falló la inicialización del modelo YOLO. Abortando.")
        if 'video_source_path' in locals() and os.path.exists(video_source_path): os.remove(video_source_path); print(f"[INFO] Archivo temporal recortado eliminado: {video_source_path}")
        return
    class_names_map = yolo_model.names
    if not class_names_map:
        print("[WARNING] No se pudieron obtener los nombres de las clases del modelo YOLO. Se usarán IDs numéricos.")
        class_names_map = {}

    deepsort_tracker = initialize_deepsort(DEEPSORT_WEIGHTS_PATH)
    if deepsort_tracker is None:
        print("[FATAL ERROR] Falló la inicialización de DeepSORT. Abortando.")
        if 'video_source_path' in locals() and os.path.exists(video_source_path): os.remove(video_source_path); print(f"[INFO] Archivo temporal recortado eliminado: {video_source_path}")
        return

    cap = cv2.VideoCapture(video_source_path)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir el video para análisis: {video_source_path}")
        if 'video_source_path' in locals() and os.path.exists(video_source_path): os.remove(video_source_path); print(f"[INFO] Archivo temporal recortado eliminado: {video_source_path}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    trimmed_duration_sec = total_frames / fps if fps > 0 else 0

    if fps <= 0:
        print(f"[WARNING] FPS del video de análisis no válido ({fps}), usando 25 FPS por defecto para el video de salida.")
        fps = 25
    else:
        print(f"[INFO] FPS del video para análisis: {fps:.2f}, Dimensiones: {frame_width}x{frame_height}, Total frames: {total_frames}, Duración: {trimmed_duration_sec:.2f}s")

    current_output_path = OUTPUT_VIDEO_PATH
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = None
    try:
        out_video = cv2.VideoWriter(current_output_path, fourcc, int(fps), (frame_width, frame_height))
        if not out_video.isOpened():
            print(f"[WARNING] No se pudo inicializar VideoWriter con 'mp4v' para {current_output_path}. Intentando con 'XVID'...")
            original_output_path = current_output_path
            current_output_path = original_output_path.rsplit('.', 1)[0] + '.avi'
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out_video = cv2.VideoWriter(current_output_path, fourcc, int(fps), (frame_width, frame_height))
            if not out_video.isOpened():
                print(f"[FATAL ERROR] Tampoco se pudo inicializar VideoWriter con 'XVID' para {current_output_path}. Abortando.")
                cap.release()
                if 'video_source_path' in locals() and os.path.exists(video_source_path): os.remove(video_source_path); print(f"[INFO] Archivo temporal recortado eliminado: {video_source_path}")
                return
            else:
                print(f"[INFO] VideoWriter inicializado con 'XVID'. La salida será: {current_output_path}")
                OUTPUT_VIDEO_PATH = current_output_path
        else:
            print(f"[INFO] VideoWriter inicializado con 'mp4v'. La salida será: {current_output_path}")
    except Exception as e:
        print(f"[FATAL ERROR] Excepción al inicializar VideoWriter: {e}")
        print(traceback.format_exc())
        cap.release()
        if 'video_source_path' in locals() and os.path.exists(video_source_path): os.remove(video_source_path); print(f"[INFO] Archivo temporal recortado eliminado: {video_source_path}")
        return

    tracked_objects_info = {}
    print(f"[INFO] Procesando video (recortado en duración) en lotes de {batch_size} (paralelo). Salida se guardará en: {OUTPUT_VIDEO_PATH}")
    frame_count = 0
    try:
        with tqdm(total=total_frames, desc="Procesando Frames (Batch Paralelo)", unit="frames", leave=True) as pbar:
            frames_batch = []
            times_batch = []
            frame_nums_batch = []
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                current_time = frame_count / fps if fps > 0 else 0
                if frame is not None:
                    frames_batch.append(frame.copy())
                    times_batch.append(current_time)
                    frame_nums_batch.append(frame_count)
                frame_count += 1
                if len(frames_batch) == batch_size or (frame_count == total_frames):
                    results = yolo_model(frames_batch, verbose=False, device=device)
                    args_list = [
                        (frames_batch[idx], results[idx], frame_nums_batch[idx], times_batch[idx], deepsort_tracker, class_names_map, tracked_objects_info)
                        for idx in range(len(results))
                    ]
                    processed_frames = []
                    with ThreadPoolExecutor() as executor:
                        future_to_idx = {executor.submit(process_frame_parallel, args): idx for idx, args in enumerate(args_list)}
                        for future in as_completed(future_to_idx):
                            idx = future_to_idx[future]
                            try:
                                frame_b, _ = future.result()
                                processed_frames.append((idx, frame_b))
                            except Exception as exc:
                                print(f"[ERROR] Procesando frame en paralelo: {exc}")
                    processed_frames.sort(key=lambda x: x[0])
                    for _, frame_b in processed_frames:
                        out_video.write(frame_b)
                        pbar.update(1)
                    frames_batch = []
                    times_batch = []
                    frame_nums_batch = []
        last_frame_processed = frame_count
        last_time_processed = (frame_count - 1) / fps if fps > 0 and frame_count > 0 else 0
        for track_id, info in tracked_objects_info.items():
            if info.is_active:
                info.deactivate(last_frame_processed, last_time_processed)
    except Exception as e:
        print(f"[ERROR] Durante el procesamiento del video recortado (batch) en el frame {frame_count}: {e}")
        traceback.print_exc()
    finally:
        cap.release()
        if out_video and out_video.isOpened():
            out_video.release()
        if 'video_source_path' in locals() and os.path.exists(video_source_path):
            try:
                os.remove(video_source_path)
                print(f"[INFO] Archivo temporal recortado eliminado: {video_source_path}")
            except Exception as e:
                print(f"[WARNING] No se pudo eliminar el archivo temporal recortado '{video_source_path}': {e}")
        print(f"[INFO] Procesamiento completado. Total frames procesados: {frame_count}. Video guardado en {OUTPUT_VIDEO_PATH}")
        print("\n--- Resumen de Tracks Recopilados ---")
        if tracked_objects_info:
            print(f"Total tracks únicos identificados: {len(tracked_objects_info)}")
            count = 0
            for track_id, info in tracked_objects_info.items():
                class_name = class_names_map.get(info.class_id, f"Clase {info.class_id}")
                duration = (info.end_time - info.start_time) if info.end_time is not None else "N/A"
                print(f"  Track ID {track_id}: Clase='{class_name}', Start Frame={info.start_frame}, End Frame={info.end_frame}, Duration={duration:.2f}s (approx), Positions Count={len(info.positions)}")
                count += 1
                if count >= 5:
                    print("  ...")
                    break
        else:
            print("No se recopiló información de tracks (posiblemente no se detectaron objetos).")