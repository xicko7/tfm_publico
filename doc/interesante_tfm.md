# Primeros entrenamientos

### GPU, modelo pytorch:
    Probado con 1024 imgsz y 640 imgsz con YOLO-l. 1070ms vs 510ms. Precision aceptable basada en inspección visual.
    Mismos parámetros con YOLO-x, pasa de 0.510 ms de inferencia a 950ms de inferencia.
    Modelos con rendimento aceptable pero mejorable.

### Problemas
    Mask accurracy decae por debajo de 0 tras pocas epochs. Problema descompensación de clases.
    Problema sportsball
    Problema tiempo inferencia
    Problema hw inferencia


# Entrenando small:
29/32GB de RAM
Finaliza en epoch 30 por
170ms de inferencia en GPU con pytorch
300ms de inferencia en cpu con pytorch
510ms de inferencia en cpu con ONNX (NECESARIO pip install --no-cache-dir "onnx" "onnxruntime"), MUY VARIANTE [400ms-950ms] normal [470ms,540ms]

Batch inference (CPU):
    - 4: 270 ms
    - 8: 240 ms
    - 16: 300 ms
    - 32: 315 ms

# Entrenando medium:
<img src="image/interesante_tfm/1756487298397.png" width="400"/>



<img src="image/interesante_tfm/1756487085998.png" width="400"/>

<img src="image/interesante_tfm/1756954546026.png" width="400"/>


=== RESUMEN CPU ===
[PyTorch CPU (FP32, channels-last, MKLDNN)]  Lat media:  728.39 ms | p50: 674.5 ms | p95: 1150.4 ms | FPS:   1.37
[TorchScript CPU]  Lat media: 1183.69 ms | p50: 1145.1 ms | p95: 1368.1 ms | FPS:   0.84
[ONNX (Ultralytics API, CPU)]  Lat media: 1235.50 ms | p50: 1130.5 ms | p95: 1767.7 ms | FPS:   0.81
[ONNX Runtime CPU (RAW forward)]  Lat media:  367.06 ms | p50: 359.6 ms | p95: 473.3 ms | FPS:   2.72
[OpenVINO CPU (via ONNX)]  Lat media:  368.35 ms | p50: 322.2 ms | p95: 673.9 ms | FPS:   2.71

```
        @misc{CSD2013FutbolSala,
            author       = {{Consejo Superior de Deportes}},
            title        = {{Normas Reglamentarias: Fútbol Sala (FTS)}},
            year         = {2013},
            howpublished = {\url{https://www.csd.gob.es/sites/default/files/media/files/2018-10/fts_futbol_sala.pdf}},
            note         = {Norma NIDE para instalaciones deportivas. Aplicación en competiciones de la Real Federación Española de Fútbol y la Federación Española de Deportes para Ciegos}
        }
```

Batch size: 1, Threads: 1, Time taken: 1min 33segs
Batch size: 1, Threads: 3, Time taken: 1min 1segs
Batch size: 1, Threads: 2, Time taken: 1min 3segs

Batch size: 2, Threads: 1, Time taken: 1min 32segs
Batch size: 2, Threads: 2, Time taken: 1min 11segs
Batch size: 2, Threads: 3, Time taken: 1min 8segs

Batch size: 3, Threads: 1, Time taken: 1min 41segs
Batch size: 3, Threads: 2, Time taken: 1min 20segs
Batch size: 3, Threads: 3, Time taken: 1min 14segs

Batch size: 4, Threads: 2, Time taken: 1min 15segs
Batch size: 4, Threads: 3, Time taken: 1min 19segs
Batch size: 4, Threads: 1, Time taken: 1min 39segs

Batch size: 8, Threads: 1, Time taken: 177 segs (2 frames descartados)

Medir tiempos para T4


**tiempos sahi**
Processing frames: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 36/36 [02:50<00:00,  4.74s/frame]
Processing frames: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 36/36 [00:17<00:00,  2.05frame/s]


**TIEMPOS COLAB**
213343 frames, 100 frames measurement

NOSAHI STRIDE=1: 6H 10fps
NOSAHI STRIDE=3: 2H 45MIN 8fps
NOSAHI STRIDE=5: 1H 30MIN 7.5fps

SAHI3 STRIDE=1: 35H 1.7fps
SAHI3 STRIDE=3: 11h 1.8fps
SAHI3 STRIDE=5: 6h 15min 1.9 fps

SAHI4 STRIDE=1: >38h 1.5 fps
SAHI4 STRIDE=3: 16h 1.5fps
SAHI4 STRIDE=5: 8H 30MIN 1.4 fps

SAHI6 STRIDE=1: >38h 1.5fps
SAHI6 STRIDE=3: 15H 1.3fps
SAHI6 STRIDE=5: 9H 30MIN 1.25fps


### Dependencias
VLC, versión python


# Líneas futuras
-  ONNX
-  Fine tuning
-  Etiquetado homografía
-  Comunidad
-  HPC data analysis
-  API web
-  Triton Inference Server with Ultralytics YOLO11
-  SAHI configurable
-  AANS?
-  Recopilación de estadísticas
-  API nube
-  Homografía