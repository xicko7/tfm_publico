# Instala dependencias principales
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install numpy opencv-python supervision pycocotools pillow transformers sahi pyyaml ultralytics addict yapf scikit-learn

# Instala dependencias para Grounded-SAM-2 (si usas el repo oficial)
git clone https://github.com/IDEA-Research/Grounded-SAM-2 \
  && (cd Grounded-SAM-2/checkpoints && bash download_ckpts.sh) \
  && (cd Grounded-SAM-2/gdi no_checkpoints && bash download_ckpts.sh)

pip install -e Grounded-SAM-2
pip install --no-build-isolation -e Grounded-SAM-2/grounding_dino

echo "Instalacion completada."
