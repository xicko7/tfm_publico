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