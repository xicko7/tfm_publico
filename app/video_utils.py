import cv2
import threading
import os

def get_middle_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    middle_frame_idx = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    return frame

def read_video(callback, stride=1, max_duration_sec=None, offset_secs=0, max_threads=0, batch_size=1):
    """
    Lee el vídeo desde VIDEO_PATH, llamando a callback(frame, frame_idx) en cada frame.
    Permite limitar la duración máxima en segundos y el segundo de inicio.
    """
    VIDEO_PATH = os.getenv("VIDEO_PATH")
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_frame = int(offset_secs * fps)

    if max_threads >= 1:
        asynch = True
    else:
        asynch = False
        max_threads = 1

    if not cap.isOpened():
        exit(1)
    cap.release()

    if max_duration_sec is not None:
        end_frame = min(total_frames, start_frame + int(max_duration_sec * fps))
    else:
        end_frame = total_frames
    frame_indices = list(range(start_frame, end_frame, stride))

    max_cpu = os.cpu_count() or 1
    if max_threads > max_cpu:
        print(f"[WARNING] max_threads ({max_threads}) supera el número de CPUs disponibles ({max_cpu}). Usando max_threads={max_cpu}.")
        max_threads = max_cpu

    def worker(indices, stop_event):
        cap_local = cv2.VideoCapture(VIDEO_PATH)
        batch = []
        for frame_idx in indices:
            if stop_event.is_set():
                break
            cap_local.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap_local.read()
            if not ret or frame is None:
                print(f"Frame {frame_idx} corrupto...")
                frame = None # Procesar igualmente
            batch.append((frame, frame_idx//stride))
            if len(batch) == batch_size:
                callback(batch)
                batch = []
        cap_local.release()

    # Dividir los índices en round-robin por lotes (batch)
    chunks = [[] for _ in range(max_threads)]
    batch_indices = [frame_indices[i:i+batch_size] for i in range(0, len(frame_indices), batch_size)]
    for idx, batch in enumerate(batch_indices):
        thread_id = idx % max_threads
        chunks[thread_id].extend(batch)

    stop_event = threading.Event()
    threads = []
    for indices in chunks:
        if indices:
            t = threading.Thread(target=worker, args=(indices, stop_event))
            t.start()
            threads.append(t)
    if not(asynch):
        for t in threads:
            t.join()
    return threads, stop_event

get_video_properties = lambda: {
    "path": os.getenv("VIDEO_PATH"),
    "fps": cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FPS),
    "total_frames": int(cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FRAME_COUNT)),
    "width": int(cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FRAME_WIDTH)),
    "height": int(cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FRAME_HEIGHT)),
    "fourcc": int(cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FOURCC)),
    "duration_sec": float(
        cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FRAME_COUNT) /
        max(cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FPS), 1)
    ),
    "bitrate": int(cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_BITRATE)) if hasattr(cv2, 'CAP_PROP_BITRATE') else None,
    "codec": "".join([chr((int(cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FOURCC)) >> 8 * i) & 0xFF) for i in range(4)])
}


