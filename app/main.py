import os
from view import run_app
import sys
from constants import (SEG_CLASSES, SEG_CONFIDENCES, SEG_IMG_SIZE, IOU_THRESHOLD,
                           KP_CONFIDENCE, KP_IMG_SIZE, INFERENCE_BATCH, SEG_MAX_DETS,
                           STRIDE, DEVICE, SEG_MODEL_PATH, KP_MODEL_PATH, OUTPUT_DIR)  


if __name__ == "__main__":
    if not os.path.isfile(SEG_MODEL_PATH):
        raise FileNotFoundError(f"El modelo de segmentación no se encuentra en la ruta especificada: {SEG_MODEL_PATH}")
    if not os.path.isfile(KP_MODEL_PATH):
        raise FileNotFoundError(f"El modelo de keypoints no se encuentra en la ruta especificada: {KP_MODEL_PATH}")
    if not os.path.isdir(OUTPUT_DIR):
        raise NotADirectoryError(f"El directorio de salida no se encuentra en la ruta especificada: {OUTPUT_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
            
    if (os.getenv("VIDEO_PATH") is not None) and (os.path.isfile(os.getenv("VIDEO_PATH"))):
        video_path = os.getenv("VIDEO_PATH")
        import time
        from inference.inference import InferenceManager
        from types import SimpleNamespace
        def inference_callback(result, idx):
            import cv2
            cv2.imshow("Frame", result.plot())
            cv2.waitKey(1)
            time.sleep(0.05)  # Simula un procesamiento que tarda 50 ms por frame
    
        inference_manager = InferenceManager(args=SimpleNamespace(
                seg_model_path=SEG_MODEL_PATH,
                seg_classes=SEG_CLASSES,
                seg_confidences=SEG_CONFIDENCES,
                seg_img_size=SEG_IMG_SIZE,
                iou_threshold=IOU_THRESHOLD,
                kp_model_path=KP_MODEL_PATH,
                kp_confidence=KP_CONFIDENCE,
                kp_img_size=KP_IMG_SIZE,
                batch=INFERENCE_BATCH,
                max_dets=SEG_MAX_DETS,
                stride=STRIDE,
                device=DEVICE,
                inference_callback=inference_callback,
        ))
        inference_manager.inference(video_path, use_sahi=True)
    else:
        app = run_app()
        sys.exit(app.exec_())