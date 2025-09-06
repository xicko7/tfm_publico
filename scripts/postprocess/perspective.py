
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
import random

def random_params():
    # Centrar los valores alrededor del ejemplo proporcionado
    # lower_white: [2, 25, 54]
    # upper_white: [183, 153, 252]
    lower_h = random.randint(0, 5)
    lower_s = random.randint(15, 35)
    lower_v = random.randint(40, 70)
    upper_h = random.randint(175, 190)
    upper_s = random.randint(140, 165)
    upper_v = random.randint(240, 255)
    # Kernel morfología
    kernel_size = 1
    # Canny
    canny1 = random.randint(1000, 1000)
    canny2 = random.randint(1000, 1000)
    # Blur
    blur_size = 3  # Fijar en 3 para ser coherente con el ejemplo
    return {
        'lower_white': np.array([lower_h, lower_s, lower_v]),
        'upper_white': np.array([upper_h, upper_s, upper_v]),
        'kernel_size': kernel_size,
        'canny1': canny1,
        'canny2': canny2,
        'blur_size': blur_size
    }

def get_frame():
    from dotenv import load_dotenv
    load_dotenv()
    VIDEO_PATH = os.getenv("VIDEO_PATH")
    cap = cv2.VideoCapture(VIDEO_PATH)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise Exception("No se pudo leer el primer frame del video.")
    frame = cv2.resize(frame, (960, 540))
    return frame

def process(frame, params):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask_white = cv2.inRange(hsv, params['lower_white'], params['upper_white'])
    kernel = np.ones((params['kernel_size'], params['kernel_size']), np.uint8)
    mask_clean = cv2.morphologyEx(mask_white, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)
    edges = cv2.Canny(mask_clean, params['canny1'], params['canny2'])
    return mask_clean, edges

def params_to_str(params):
    return (f"HSV:[{params['lower_white']}-{params['upper_white']}], "
            f"Kernel:{params['kernel_size']}, Blur:{params['blur_size']}, "
            f"Canny:[{params['canny1']},{params['canny2']}]" )

def main():
    frame = get_frame()
    while True:
        params = random_params()
        mask_clean, edges = process(frame, params)
        # Mostrar imágenes con OpenCV
        # cv2.imshow('Frame original', frame)
        # cv2.imshow('Segmentación', mask_clean)
        cv2.imshow('Canny edges', edges)
        # Mostrar parámetros en el título de la ventana principal
        print(params_to_str(params))
        print('\n')
        # Esperar tecla
        cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
