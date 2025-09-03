import json
import os
import glob
import cv2 # OpenCV para obtener dimensiones de imagen
import numpy as np
from datetime import datetime

def yolo_segmentation_to_coco(images_dir, yolo_labels_dir, class_names_file, output_json_path):
    """
    Convierte etiquetas de segmentación en formato YOLO a formato COCO JSON.

    Args:
        images_dir (str): Ruta al directorio que contiene las imágenes.
        yolo_labels_dir (str): Ruta al directorio que contiene los archivos .txt de YOLO.
        class_names_file (str): Ruta al archivo .txt con los nombres de las clases (uno por línea).
        output_json_path (str): Ruta donde se guardará el archivo COCO JSON resultante.
    """

    coco_output = {
        "info": {
            "description": "Dataset de Futsal Convertido",
            "version": "1.0",
            "year": 2024,
            "contributor": "Usuario",
            "date_created": "" # Se llenará automáticamente
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": []
    }

    # Leer nombres de clases
    with open(class_names_file, 'r') as f:
        class_names = [line.strip() for line in f.readlines()]

    # Crear categorías COCO (los IDs de categoría en COCO suelen empezar en 1)
    for i, name in enumerate(class_names):
        coco_output["categories"].append({
            "id": i + 1, # COCO category_id empieza en 1
            "name": name,
            "supercategory": "object" # Puedes ajustar esto si es necesario
        })

    image_id_counter = 1
    annotation_id_counter = 1

    image_files = []
    # Soportar múltiples extensiones de imagen comunes
    for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']:
        image_files.extend(glob.glob(os.path.join(images_dir, ext)))

    if not image_files:
        print(f"Error: No se encontraron imágenes en {images_dir}")
        return

    print(f"Procesando {len(image_files)} imágenes...")

    for img_path in image_files:
        try:
            img_filename = os.path.basename(img_path)
            label_filename = os.path.splitext(img_filename)[0] + ".txt"
            label_path = os.path.join(yolo_labels_dir, label_filename)

            # Obtener dimensiones de la imagen
            image = cv2.imread(img_path)
            if image is None:
                print(f"Advertencia: No se pudo leer la imagen {img_path}. Omitiendo.")
                continue
            height, width = image.shape[:2]

            coco_output["images"].append({
                "id": image_id_counter,
                "width": width,
                "height": height,
                "file_name": img_filename,
                "license": 0, # Puedes añadir licencias si las tienes
                "flickr_url": "",
                "coco_url": "",
                "date_captured": ""
            })

            if os.path.exists(label_path):
                with open(label_path, 'r') as f_label:
                    for line in f_label:
                        parts = line.strip().split()
                        if not parts:
                            continue

                        yolo_class_id = int(parts[0])
                        coco_category_id = yolo_class_id + 1 # Ajustar a COCO category_id (empieza en 1)

                        # Verificar si coco_category_id es válido
                        if not any(cat['id'] == coco_category_id for cat in coco_output['categories']):
                            print(f"Advertencia: ID de clase YOLO {yolo_class_id} (COCO ID {coco_category_id}) no encontrado en class_names. Omitiendo anotación en {label_filename}.")
                            continue

                        # Coordenadas normalizadas del polígono YOLO
                        normalized_coords = [float(p) for p in parts[1:]]

                        if len(normalized_coords) < 6 or len(normalized_coords) % 2 != 0:
                            print(f"Advertencia: Número incorrecto de coordenadas ({len(normalized_coords)}) para segmentación en {label_filename}. Línea: '{line.strip()}'. Omitiendo anotación.")
                            continue

                        # Convertir a coordenadas absolutas
                        absolute_coords = []
                        for i in range(0, len(normalized_coords), 2):
                            x_abs = normalized_coords[i] * width
                            y_abs = normalized_coords[i+1] * height
                            absolute_coords.extend([x_abs, y_abs])

                        # Calcular bounding box a partir del polígono
                        # (x_min, y_min, x_max, y_max)
                        np_poly = np.array(absolute_coords).reshape(-1, 2)
                        x_min = np.min(np_poly[:, 0])
                        y_min = np.min(np_poly[:, 1])
                        x_max = np.max(np_poly[:, 0])
                        y_max = np.max(np_poly[:, 1])
                        bbox_width = x_max - x_min
                        bbox_height = y_max - y_min
                        bbox = [x_min, y_min, bbox_width, bbox_height]

                        # Calcular área (opcional pero bueno tenerla)
                        # Usando la fórmula de Shoelace si el polígono es simple, o cv2.contourArea
                        # Para simplificar, usaremos cv2.contourArea
                        contour = np_poly.astype(np.float32) # cv2.contourArea espera float32
                        area = cv2.contourArea(contour)

                        coco_output["annotations"].append({
                            "id": annotation_id_counter,
                            "image_id": image_id_counter,
                            "category_id": coco_category_id,
                            "segmentation": [absolute_coords], # COCO espera una lista de polígonos
                            "area": float(area),
                            "bbox": [float(b) for b in bbox], # Asegurar que sean floats
                            "iscrowd": 0
                        })
                        annotation_id_counter += 1
            else:
                print(f"Advertencia: No se encontró el archivo de etiqueta {label_path} para la imagen {img_path}.")

            image_id_counter += 1
        except Exception as e:
            print(f"Error procesando {img_path} o su etiqueta: {e}")
            # Puedes decidir si continuar o parar aquí
            # continue

    coco_output["info"]["date_created"] = datetime.now().isoformat()

    with open(output_json_path, 'w') as f_json:
        json.dump(coco_output, f_json, indent=4)

    print(f"Conversión completada. Archivo COCO JSON guardado en: {output_json_path}")
    print(f"Total de imágenes procesadas: {image_id_counter - 1}")
    print(f"Total de anotaciones creadas: {annotation_id_counter - 1}")

# --- Configuración ---
IMAGES_DIRECTORY = "cvat_test/images/train"          # CAMBIA ESTO
YOLO_LABELS_DIRECTORY = "cvat_test/labels/train" # CAMBIA ESTO
CLASS_NAMES_PATH = "cvat_test/labels.txt"        # CAMBIA ESTO (o labels.txt)
OUTPUT_COCO_JSON = "cvat_test/coco.json"    # Nombre del archivo JSON de salida

# --- Ejecutar la conversión ---
if __name__ == "__main__":
    if not os.path.isdir(IMAGES_DIRECTORY):
        print(f"Error: El directorio de imágenes '{IMAGES_DIRECTORY}' no existe.")
    elif not os.path.isdir(YOLO_LABELS_DIRECTORY):
        print(f"Error: El directorio de etiquetas YOLO '{YOLO_LABELS_DIRECTORY}' no existe.")
    elif not os.path.isfile(CLASS_NAMES_PATH):
        print(f"Error: El archivo de nombres de clases '{CLASS_NAMES_PATH}' no existe.")
    else:
        yolo_segmentation_to_coco(IMAGES_DIRECTORY, YOLO_LABELS_DIRECTORY, CLASS_NAMES_PATH, OUTPUT_COCO_JSON)