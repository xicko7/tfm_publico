# app/view/constants.py
import os
import torch
from dotenv import load_dotenv
load_dotenv()

PALETTE_PRIMARY = "#" + str(os.getenv("PALETTE_PRIMARY", "11273f"))
PALETTE_SECONDARY = "#" + str(os.getenv("PALETTE_SECONDARY", "b2c4e4"))
PALETTE_ACCENT = "#" + str(os.getenv("PALETTE_ACCENT", "dda11d"))
PALETTE_BG = "#" + str(os.getenv("PALETTE_BG", "ffffff"))
FONT_FAMILY = os.getenv("FONT_FAMILY", "'Inter', 'Segoe UI', 'Arial', sans-serif")
SEG_MODEL_PATH = os.getenv("SEG_MODEL_PATH")
KP_MODEL_PATH = os.getenv("KP_MODEL_PATH")
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
SEG_IMG_SIZE = int(os.getenv("SEG_IMG_SIZE", 1024))
KP_IMG_SIZE = int(os.getenv("KP_IMG_SIZE", 1024))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", 0.1))
SEG_CLASSES = eval(os.getenv("SEG_CLASSES", "[0, 1, 2, 3]"))
INFERENCE_BATCH = int(os.getenv("INFERENCE_BATCH", 1))
STRIDE = int(os.getenv("STRIDE", 3))
SEG_MAX_DETS = eval(os.getenv("SEG_MAX_DETS", "[1, 2, 35, 1]"))
SEG_CONFIDENCES = eval(os.getenv("SEG_CONFIDENCES", "[0.01, 0.1, 0.2, 0.75]"))
KP_CONFIDENCE = float(os.getenv("KP_CONFIDENCE", 0.99))
LOGO_ROUTE = os.getenv("LOGO_ROUTE", "../../assets/logo.png")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./output")
CLASS_NAMES = ['ball', 'goal', 'player', 'court']
