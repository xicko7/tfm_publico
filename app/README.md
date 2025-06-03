
# Sistema de Videoanálisis con YOLOv8 y DeepSORT

Este proyecto implementa un sistema de videoanálisis en Python utilizando YOLOv8 para la detección de objetos y DeepSORT para el seguimiento de objetos en tiempo real.

## Estructura del Proyecto (Contenido del ZIP)

video_analysis_project/
|-- video_analysis.py             # Script principal
|-- deep_sort/                    # Módulo DeepSORT (**contiene STUBS, requiere la versión completa de ZQPei**)
|   |-- __init__.py
|   |-- deep_sort.py              #   (Stub/Placeholder - DEBES REEMPLAZARLO)
|-- deep_sort_pytorch/            # Archivos de configuración y utilidades de DeepSORT (**contiene STUBS**)
|   |-- __init__.py
|   |-- configs/
|   |   |-- __init__.py
|   |   |-- deep_sort.yaml        #   Configuración de DeepSORT (ejemplo)
|   |-- utils/
|   |   |-- __init__.py
|   |   |-- parser.py             #   (Stub/Placeholder - DEBES REEMPLAZARLO)
|-- ckpt.t7.placeholder           # Placeholder para el modelo Re-ID de DeepSORT (DEBES DESCARGARLO)
|-- test_video.mp4.placeholder    # Placeholder para el video de prueba (DEBES PROPORCIONARLO)
|-- requirements.txt              # Dependencias de Python
|-- README.md                     # Este archivo

## Requisitos Previos (MUY IMPORTANTE)

1.  **Python 3.8+**
2.  **GPU NVIDIA con CUDA y cuDNN configurados** (altamente recomendado para rendimiento en tiempo real).
3.  **Implementación Completa de DeepSORT**:
    Este paquete ZIP incluye versiones *stub/placeholder* de `deep_sort/deep_sort.py` y `deep_sort_pytorch/utils/parser.py` para que el script principal (`video_analysis.py`) no falle en las importaciones inmediatamente. Sin embargo, **NECESITAS** obtener la implementación completa de [deep_sort_pytorch de ZQPei](https://github.com/ZQPei/deep_sort_pytorch).
    *   Clona el repositorio: `git clone https://github.com/ZQPei/deep_sort_pytorch.git`
    *   Desde el repositorio clonado, copia:
        *   El archivo `deep_sort.py` (de la raíz de `deep_sort_pytorch`) a la carpeta `deep_sort/` de este proyecto, reemplazando el stub.
        *   El contenido de la carpeta `deep_sort_pytorch/deep_sort/` (que incluye `tracker.py`, `detection.py`, etc.) a la carpeta `deep_sort/` de este proyecto.
        *   El archivo `deep_sort_pytorch/utils/parser.py` a `deep_sort_pytorch/utils/` de este proyecto, reemplazando el stub.
        *   El archivo `deep_sort_pytorch/configs/deep_sort.yaml` a `deep_sort_pytorch/configs/` si deseas una configuración más completa (la incluida es básica).
    *   **Alternativa (avanzada):** Si prefieres no copiar, puedes añadir la carpeta clonada `deep_sort_pytorch` a tu `PYTHONPATH` o modificar los `sys.path` en `video_analysis.py` para que Python encuentre los módulos. La estructura actual del ZIP está pensada para simplificar los imports si copias los archivos.

4.  **Modelo Re-ID de DeepSORT (`ckpt.t7`)**:
    *   Descarga el archivo `ckpt.t7` desde la sección "Releases" del repositorio de `deep_sort_pytorch` o desde donde indiquen.
    *   Colócalo en la raíz del proyecto (al mismo nivel que `video_analysis.py`) como `ckpt.t7`.
    *   Asegúrate que la variable `DEEPSORT_WEIGHTS` en `video_analysis.py` apunte a este archivo (por defecto es `'ckpt.t7'`).
    *   El archivo `ckpt.t7.placeholder` en este ZIP contiene más información.

5.  **Video de Prueba**:
    *   Proporciona tu propio archivo de video (ej. `test_video.mp4`) y colócalo en la raíz del proyecto.
    *   Alternativamente, puedes usar tu webcam configurando `VIDEO_PATH = '0'` en `video_analysis.py`.
    *   El archivo `test_video.mp4.placeholder` en este ZIP contiene más información.

## Configuración y Ejecución

1.  **Crea un entorno virtual (recomendado):**
    ```bash
    python -m venv venv
    # Linux/macOS:
    source venv/bin/activate
    # Windows (PowerShell):
    # .env\Scripts\Activate.ps1
    # Windows (CMD):
    # venv\Scriptsctivate.bat
    ```

2.  **Instala las dependencias:**
    ```bash
    pip install -r requirements.txt
    ```
    *Asegúrate de que `torch` se instale con soporte CUDA si tienes GPU.*
    *Visita [pytorch.org](https://pytorch.org/) para obtener el comando de instalación correcto para tu sistema y versión de CUDA (ej. `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118`).*

3.  **Prepara los archivos de DeepSORT y `ckpt.t7`** como se describe en "Requisitos Previos". Es crucial reemplazar los stubs por la implementación real.

4.  **Ajusta las configuraciones en `video_analysis.py` (opcional):**
    *   `VIDEO_PATH`: Ruta al video o `'0'` para webcam.
    *   `YOLO_MODEL_PATH`: Modelo de YOLO (e.g., `yolov8n.pt`, `yolov8s.pt`). Se descargará automáticamente si no existe localmente.
    *   `DEEPSORT_WEIGHTS`: Ruta a `ckpt.t7`.
    *   `CONFIDENCE_THRESHOLD`, `CLASSES_TO_TRACK`, etc.

5.  **Ejecuta el script:**
    ```bash
    python video_analysis.py
    ```

    Presiona 'q' en la ventana de visualización para detener el procesamiento.

## Notas Importantes

*   El rendimiento en tiempo real depende en gran medida de tu hardware (GPU es casi esencial).
*   La calidad del seguimiento con DeepSORT puede requerir ajustar sus parámetros (`MAX_AGE`, `N_INIT`, `MAX_IOU_DISTANCE`, etc.) en `video_analysis.py` y/o `deep_sort_pytorch/configs/deep_sort.yaml`.
*   Este proyecto se basa en la implementación `deep_sort_pytorch` de ZQPei. Asegúrate de cumplir con su licencia si modificas o distribuyes su código. Los stubs proporcionados aquí son solo para permitir que el script principal importe sin errores iniciales.
