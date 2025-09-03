import numpy as np
import cv2
from ultralytics import YOLO
from dotenv import load_dotenv
import os

load_dotenv()

def read_video(callback, stride=100):
    VIDEO_PATH = os.getenv("VIDEO_PATH")

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        exit(1)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    for frame_idx in range(0, total_frames, stride):
        print(f"Procesando frame {frame_idx+1}/{total_frames}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            if frame_idx >= total_frames:
                print(f"Fin del vídeo alcanzado en el frame {frame_idx}.")
                break
            else:
                print(f"Frame {frame_idx} corrupto o no leído, saltando...")
                continue
        callback(frame, frame_idx)
    cap.release()

get_video_properties = lambda: {
    "video_path": os.getenv("VIDEO_PATH"),
    "video_fps": cv2.VideoCapture(os.getenv("VIDEO_PATH")).get(cv2.CAP_PROP_FPS),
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


