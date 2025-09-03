import json
import os
import time
import psutil
from ultralytics import YOLO
from ultralytics.engine.model import Model
import torch
from dotenv import load_dotenv
import os
import re

load_dotenv()

'''
    save_txt: Si es True, guarda los resultados de la detección en archivos de texto, uno por imagen, útil para análisis posterior o integración con otros sistemas1.
    conf: Umbral mínimo de confianza para las detecciones. Valores bajos aumentan el recall pero pueden generar más falsos positivos1.
    task: Tipo de tarea para validar, por ejemplo "detect" para detección de objetos2.
    imgsz: Tamaño de las imágenes de entrada. Todas las imágenes se redimensionan a este valor antes de procesarse1.
    augment: Si es True, activa la augmentación en tiempo de validación (test-time augmentation), lo que puede mejorar la precisión a costa de velocidad de inferencia1.
    half: Si es True, utiliza media precisión (FP16) para reducir uso de memoria y posiblemente aumentar la velocidad, con impacto mínimo en la precisión1.
    plots: Si es True, genera y guarda gráficos de predicciones vs. ground truth, matrices de confusión y curvas PR para evaluación visual del modelo1.
    model: Ruta o nombre del archivo del modelo a validar, por ejemplo "yolo11n.pt" o "path/to/best.pt"1.
    device: Especifica el dispositivo para la validación (por ejemplo, "cpu", "cuda:0"). Si es None, selecciona el mejor dispositivo disponible automáticamente1.
    batch: Número de imágenes por lote. Valores altos usan mejor la memoria GPU pero requieren más VRAM1.
    dnn: Si es True, usa el módulo DNN de OpenCV para inferencia ONNX, alternativa a la inferencia con PyTorch1.
    data: Ruta al archivo de configuración del dataset (por ejemplo, coco8.yaml), que incluye rutas a los datos de validación, nombres de clases y número de clases1.
    split: Indica el split del dataset para validación ("val", "test" o "train")1.
    workers: Número de hilos para carga de datos. Valores altos pueden acelerar la preprocesamiento pero aumentar el uso de CPU1.
    rect: Si es True, utiliza inferencia rectangular para los lotes, reduciendo el padding y potencialmente aumentando la velocidad al procesar imágenes en su relación de aspecto original1.
    save_json: Si es True, guarda los resultados en un archivo JSON para análisis posterior o integración con otros sistemas, o para enviar a servidores de evaluación como COCO1.
'''

# Constantes globales para configuración
MODEL_DIR = os.getenv("VAL_MODEL_DIR")
PROJECT_ROUTE = os.getenv("PROJECT_DIR")
OUTPUT_ROUTE = os.path.join(PROJECT_ROUTE, "val") if PROJECT_ROUTE else None
DATA_PATH = os.getenv("YOLO_YAML_PATH")

# Constantes de validación
VAL_PLOTS = True
VAL_SAVE_JSON = True
VAL_NAME = 'val_results'
INFERENCE_RUNS = 25

def check_env_vars():
    missing = []
    if not MODEL_DIR:
        missing.append('VAL_MODEL_DIR')
    if not PROJECT_ROUTE:
        missing.append('PROJECT_ROUTE')
    if not DATA_PATH:
        missing.append('YOLO_YAML_PATH')
    if missing:
        raise EnvironmentError(f"Faltan variables de entorno requeridas: {', '.join(missing)}")

def get_image_size_from_filename(filename):
    # Busca un número de 3 o 4 dígitos antes de .pt
    match = re.search(r'(\d{3,4})(?=\.pt$)', filename)
    if match:
        return int(match.group(1))
    return 640  # Valor por defecto

def benchmark_inference(model, image_size):
    # CPU
    img_cpu = torch.zeros((1, 3, image_size, image_size))
    start = time.time()
    for _ in range(INFERENCE_RUNS):
        _ = model(img_cpu, imgsz=image_size, device='cpu')
    total_time_cpu = time.time() - start
    avg_infer_time_cpu = total_time_cpu / INFERENCE_RUNS
    fps_cpu = 1.0 / avg_infer_time_cpu if avg_infer_time_cpu > 0 else 0

    # GPU
    if torch.cuda.is_available():
        img_gpu = torch.zeros((1, 3, image_size, image_size)).to('cuda:0')
        _ = model(img_gpu, imgsz=image_size, device='cuda:0')  # Calentar
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(INFERENCE_RUNS):
            _ = model(img_gpu, imgsz=image_size, device='cuda:0')
            torch.cuda.synchronize()
        total_time_gpu = time.time() - start
        avg_infer_time_gpu = total_time_gpu / INFERENCE_RUNS
        fps_gpu = 1.0 / avg_infer_time_gpu if avg_infer_time_gpu > 0 else 0
    else:
        avg_infer_time_gpu = None
        fps_gpu = None
    return avg_infer_time_cpu, fps_cpu, avg_infer_time_gpu, fps_gpu



def validate_model(model_path):
    print(f"Validando modelo: {model_path}")
    try:
        model = YOLO(model_path)
        model_name = os.path.splitext(os.path.basename(model_path))[0]
        output_dir = os.path.join(OUTPUT_ROUTE, model_name)
        os.makedirs(output_dir, exist_ok=True)
        image_size = get_image_size_from_filename(model_path)

        # Validación estándar (precisión, mAP, recall, etc.)
        val_results = model.val(
            data=DATA_PATH,
            task='segment',
            imgsz=image_size,
            device='cuda:0' if torch.cuda.is_available() else 'cpu',
            plots=VAL_PLOTS,
            save_json=VAL_SAVE_JSON,
            project="val",
            name=model_name,
            batch=1,
            half=True,
            verbose=True
        )
        
        # Medir uso de RAM antes (CPU)
        process = psutil.Process(os.getpid())
        ram_before = process.memory_info().rss / (1024 ** 2)  # MB
        # Medir uso de RAM de GPU antes (VRAM)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            vram_before = torch.cuda.memory_allocated(0) / (1024 ** 2)  # MB
            vram_peak_before = torch.cuda.max_memory_allocated(0) / (1024 ** 2)  # MB
        else:
            vram_before = None
            vram_peak_before = None
        model_name = os.path.splitext(os.path.basename(model_path))[0]

        avg_infer_time_cpu, fps_cpu, avg_infer_time_gpu, fps_gpu = benchmark_inference(model, image_size)

        # Medir uso de RAM después (CPU)
        ram_after = process.memory_info().rss / (1024 ** 2)
        # Medir uso de RAM de GPU después (VRAM)
        if torch.cuda.is_available():
            vram_after = torch.cuda.memory_allocated(0) / (1024 ** 2)  # MB
            vram_peak_after = torch.cuda.max_memory_allocated(0) / (1024 ** 2)  # MB
        else:
            vram_after = None
            vram_peak_after = None

        # Recopilar información del modelo
        model_info = model.info(detailed=True, verbose=True)
        model_device = str(model.device) if hasattr(model, 'device') else None
        model_names = model.names if hasattr(model, 'names') else None
        model_task = model.task if hasattr(model, 'task') else None

        # Unificación de métricas para segmentación y detección
        metrics = {
            'model_path': model_path,
            'model_name': model_name,
            'model_info': model_info,
            'model_device': model_device,
            'model_names': model_names,
            'model_task': model_task,
            'ram_before_MB': ram_before,
            'ram_after_MB': ram_after,
            'vram_before_MB': vram_before,
            'vram_after_MB': vram_after,
            'vram_peak_before_MB': vram_peak_before,
            'vram_peak_after_MB': vram_peak_after,
            'avg_inference_time_sec_cpu': avg_infer_time_cpu,
            'fps_cpu': fps_cpu,
            'avg_inference_time_sec_gpu': avg_infer_time_gpu,
            'fps_gpu': fps_gpu,
            'summary': val_results.summary()
        }

        # Métricas principales (compatibilidad con ambos tipos de modelo)
        for k in ['precision', 'recall', 'map50', 'map', 'box_loss', 'f1']:
            v = getattr(val_results, k, None)
            if v is not None:
                metrics[k] = v

        # Métricas avanzadas de segmentación
        if hasattr(val_results, "segment") and val_results.segment is not None:
            seg = val_results.segment
            # Segmentación (máscara)
            if hasattr(seg, 'seg') and seg.seg is not None:
                segm = seg.seg
                metrics['segmentation'] = {
                    'mp': getattr(segm, 'mp', None),
                    'mr': getattr(segm, 'mr', None),
                    'map50': getattr(segm, 'map50', None),
                    'map75': getattr(segm, 'map75', None),
                    'map': getattr(segm, 'map', None),
                    'maps': segm.maps.tolist() if hasattr(segm, 'maps') and hasattr(segm.maps, 'tolist') else None,
                    'mean_results': segm.mean_results() if hasattr(segm, 'mean_results') else None,
                    'f1': getattr(segm, 'f1', None),
                }
            # Detección (caja)
            if hasattr(seg, 'box') and seg.box is not None:
                boxm = seg.box
                metrics['detection'] = {
                    'mp': getattr(boxm, 'mp', None),
                    'mr': getattr(boxm, 'mr', None),
                    'map50': getattr(boxm, 'map50', None),
                    'map75': getattr(boxm, 'map75', None),
                    'map': getattr(boxm, 'map', None),
                    'maps': boxm.maps.tolist() if hasattr(boxm, 'maps') and hasattr(boxm.maps, 'tolist') else None,
                    'mean_results': boxm.mean_results() if hasattr(boxm, 'mean_results') else None,
                    'f1': getattr(boxm, 'f1', None),
                }
            # Métricas globales de segmentación
            metrics['segment_fitness'] = getattr(seg, 'fitness', None)
            metrics['segment_keys'] = seg.keys if hasattr(seg, 'keys') else None
            metrics['segment_curves'] = seg.curves if hasattr(seg, 'curves') else None
            metrics['segment_curves_results'] = seg.curves_results if hasattr(seg, 'curves_results') else None
            metrics['segment_summary'] = seg.summary() if hasattr(seg, 'summary') else None
            metrics['segment_speed'] = seg.speed if hasattr(seg, 'speed') else None
        elif hasattr(val_results, 'speed'):
            metrics['speed'] = val_results.speed

        with open(os.path.join(output_dir, f"{model_name}.json"), "w") as f:
            json.dump(metrics, f, indent=2)

        print(f"\nResumen para {model_name} guardado en {model_name}.json")
        return val_results.summary()
    except Exception as e:
        print(f"[ERROR] Fallo al validar {model_path}: {e}")
    
if __name__ == "__main__":
    check_env_vars()
    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(f"No se encontró el directorio de modelos: {MODEL_DIR}")
    pt_files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.pt')]
    if not pt_files:
        print(f"No se encontraron modelos .pt en {MODEL_DIR}")
    results_summary = []
    for file in pt_files:
        if '-n-640' in file:
            path = os.path.join(MODEL_DIR, file)
            results_summary.append(validate_model(path))
    for result in results_summary:
        print(result)