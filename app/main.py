import torch
from types import SimpleNamespace
from dotenv import load_dotenv
import os
from view import run_app
from inference.inference import InferenceManager
import cv2
import time
from video_utils import get_video_properties
from ultralytics.engine.results import Boxes

load_dotenv()

# --- PARÁMETROS CONFIGURABLES ---
DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'
# DEVICE = 'cpu'
SEG_IMG_SIZE = 1024
KP_IMG_SIZE = 1024
IOU_THRESHOLD = 0.1
SEG_CLASSES = [0, 1, 2, 3]
INFERENCE_BATCH = 1


STRIDE = 3
SEG_MAX_DETS = [1, 2, 35, 1]
SEG_CONFIDENCES = [0.01, 0.1, 0.2, 0.75]
KP_CONFIDENCE = 0.99


def format_time(seconds):
    days = int(seconds // 86400)
    hours = int((seconds % 86400) // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    time_str = ""
    if days > 0:
        time_str += f"{days}d "
    if hours > 0 or days > 0:
        time_str += f"{hours}h "
    if minutes > 0 or hours > 0 or days > 0:
        time_str += f"{minutes}min "
    time_str += f"{seconds}segs"
    return time_str

props = get_video_properties()
fps = props['fps']
width = props['width']
height = props['height']

output_path = os.path.join(os.getenv("OUTPUT_DIR"), props['path'].replace("\\", "/").split('/')[-1].split('.')[0] + "_segmented.mp4")
out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'),  fps//STRIDE, (width, height))

def inference_callback(result, idx):
    out.write(
    # cv2.imshow("Inference", 
               result.plot(
                conf = True, # conf (bool): Whether to plot detection confidence scores.
                line_width = 1, # line_width (float | None): Line width of bounding boxes. If None, scaled to image size.
                font_size = 1, # font_size (float | None): Font size for text. If None, scaled to image size.
                font = "Arial.ttf", # font (str): Font to use for text.
                pil = False, # pil (bool): Whether to return the image as a PIL Image.
                img = None, # img (np.ndarray | None): Image to plot on. If None, uses original image.
                im_gpu = None, # im_gpu (torch.Tensor | None): Normalized image on GPU for faster mask plotting.
                kpt_radius = 5, # kpt_radius (int): Radius of drawn keypoints.
                kpt_line = True, # kpt_line (bool): Whether to draw lines connecting keypoints.
                labels = True, # labels (bool): Whether to plot labels of bounding boxes.
                boxes = True, # boxes (bool): Whether to plot bounding boxes.
                masks = True, # masks (bool): Whether to plot masks.
                probs = True, # probs (bool): Whether to plot classification probabilities.
                show = False, # show (bool): Whether to display the annotated image.
                save = False, # save (bool): Whether to save the annotated image.
                filename = None, # filename (str | None): Filename to save image if save is True.
                color_mode = "class", # color_mode (str): Specify the color mode, e.g., 'instance' or 'class'.          
                txt_color = (255, 255, 255),
    ))
    cv2.waitKey(1)


if __name__ == "__main__":
    SEG_MODEL_PATH = os.getenv("SEG_MODEL_PATH")
    KP_MODEL_PATH = os.getenv("KP_MODEL_PATH")
    VIDEO_PATH = os.getenv("VIDEO_PATH")
    SKELETON_PATH = os.getenv("SKELETON_PATH")
    PROJECT_DIR = os.getenv("PROJECT_DIR")
    OUTPUT_DIR = os.getenv("OUTPUT_DIR")
    if not os.path.isfile(SEG_MODEL_PATH):
        raise FileNotFoundError(f"El modelo de segmentación no se encuentra en la ruta especificada: {SEG_MODEL_PATH}")
    if not os.path.isfile(KP_MODEL_PATH):
        raise FileNotFoundError(f"El modelo de keypoints no se encuentra en la ruta especificada: {KP_MODEL_PATH}")
    if not os.path.isfile(VIDEO_PATH):
        raise FileNotFoundError(f"El vídeo no se encuentra en la ruta especificada: {VIDEO_PATH}")
    if not os.path.isfile(SKELETON_PATH):
        raise FileNotFoundError(f"La imagen del esqueleto no se encuentra en la ruta especificada: {SKELETON_PATH}")
    if not os.path.isdir(PROJECT_DIR):
        raise NotADirectoryError(f"El directorio del proyecto no se encuentra en la ruta especificada: {PROJECT_DIR}")
    if not os.path.isdir(OUTPUT_DIR):
        raise NotADirectoryError(f"El directorio de salida no se encuentra en la ruta especificada: {OUTPUT_DIR}")

    print(f"Model loaded successfully. Device used: {'GPU' if DEVICE == 'cuda:0' else 'CPU'}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # run_app(lambda: time.sleep(5), lambda x: None)

    inference_manager = InferenceManager(args=SimpleNamespace(
        seg_model_path=SEG_MODEL_PATH,
        seg_classes=SEG_CLASSES,
        seg_confidences=SEG_CONFIDENCES, # TODO get from user
        seg_img_size=SEG_IMG_SIZE,
        iou_threshold=IOU_THRESHOLD,
        kp_model_path=KP_MODEL_PATH,
        kp_confidence=KP_CONFIDENCE,
        kp_img_size=KP_IMG_SIZE,
        batch=INFERENCE_BATCH,
        max_dets=SEG_MAX_DETS,
        stride=STRIDE, # TODO get from user
        device=DEVICE,
        inference_callback=inference_callback,
    ))

    # estimated_time = inference_manager.get_estimated_seconds_remaining()
    # print(f"Estimated time for full video processing: {format_time(estimated_time)}")

    inference_manager.inference()
    out.release()



    import sys
    import winsound
    if sys.platform == "win32":
        winsound.Beep(500, 1500)
    else:
        print('\a')
