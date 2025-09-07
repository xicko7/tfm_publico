import torch
from dotenv import load_dotenv
import os
from view import run_app
import cv2
import time

import sys

load_dotenv()

if __name__ == "__main__":
    SEG_MODEL_PATH = os.getenv("SEG_MODEL_PATH")
    KP_MODEL_PATH = os.getenv("KP_MODEL_PATH")
    SKELETON_PATH = os.getenv("SKELETON_PATH")
    PROJECT_DIR = os.getenv("PROJECT_DIR")
    OUTPUT_DIR = os.getenv("OUTPUT_DIR")
    if not os.path.isfile(SEG_MODEL_PATH):
        raise FileNotFoundError(f"El modelo de segmentación no se encuentra en la ruta especificada: {SEG_MODEL_PATH}")
    if not os.path.isfile(KP_MODEL_PATH):
        raise FileNotFoundError(f"El modelo de keypoints no se encuentra en la ruta especificada: {KP_MODEL_PATH}")
    if not os.path.isfile(SKELETON_PATH):
        raise FileNotFoundError(f"La imagen del esqueleto no se encuentra en la ruta especificada: {SKELETON_PATH}")
    if not os.path.isdir(PROJECT_DIR):
        raise NotADirectoryError(f"El directorio del proyecto no se encuentra en la ruta especificada: {PROJECT_DIR}")
    if not os.path.isdir(OUTPUT_DIR):
        raise NotADirectoryError(f"El directorio de salida no se encuentra en la ruta especificada: {OUTPUT_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    app = run_app()
    sys.exit(app.exec_())

    inference_manager.inference()
    out.release()

    import sys
    import winsound
    if sys.platform == "win32":
        winsound.Beep(500, 1500)
    else:
        print('\a')
