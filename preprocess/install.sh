#!/bin/bash

# Instala dependencias principales
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install numpy opencv-python supervision pycocotools pillow transformers sahi pyyaml

# Si usas CUDA diferente, ajusta el índice de PyTorch
# pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu121

# Instala dependencias para YOLOv5 (si no tienes el repo)
# git clone https://github.com/ultralytics/yolov5.git
# cd yolov5
# pip install -re requirements.txt
# cd ..

# Instala dependencias para Grounded-SAM-2 (si usas el repo oficial)
! git clone https://github.com/IDEA-Research/Grounded-SAM-2

(cd Grounded-SAM-2/checkpoints && bash download_ckpts.sh)
(cd Grounded-SAM-2/gdino_checkpoints && bash download_ckpts.sh)

pip install supervision addict yapf
pip install -e Grounded-SAM-2
pip install --no-build-isolation -e Grounded-SAM-2/grounding_dino

echo "Instalación completada."