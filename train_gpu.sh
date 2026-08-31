#!/bin/bash
# One-click training for a cloud GPU (Vast.ai / RunPod / Lambda).
#
#   PY=/venv/main/bin/python ./train_gpu.sh          # vastai/pytorch image
#   ./train_gpu.sh --epochs 100                      # extra args go to train.py
#
set -euo pipefail

PY="${PY:-python}"

echo "=== 1. Dependencies ==="
# NOT `pip install -r requirements.txt`: that file pins torch==2.7.1 to match the
# grading image, and re-installing torch on a rented box pulls a ~2.5 GB wheel and
# can break the pre-built CUDA stack. The image already ships torch/torchvision/
# numpy/opencv; only the training-only extras are missing.
"$PY" -m pip install --no-input albumentations==2.0.8 tqdm
"$PY" - <<'PYCHECK'
import torch, torchvision, cv2, numpy, albumentations
print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()} "
      f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
print(f"torchvision {torchvision.__version__}  cv2 {cv2.__version__}  numpy {numpy.__version__}")
PYCHECK

echo "=== 2. Dataset ==="
if [ ! -d ./public/train/images ] || [ -z "$(ls -A ./public/train/images 2>/dev/null)" ]; then
    echo "Images missing -- rebuilding from source_manifest.jsonl"
    "$PY" fetch_dataset.py --workers 64
fi
echo "train: $(ls ./public/train/images | wc -l) images, val: $(ls ./public/val/images | wc -l) images"

echo "=== 3. Training ==="
# The warm-start snapshot is 124 MB -- too big to upload from a slow link, so it
# can be pulled from the same public URL that predict.py uses for the weights:
#     PRETRAIN_URL=https://github.com/<you>/<repo>/releases/download/v0.9/pretrain_v1.pth
# Without it the run still works: the backbone is ImageNet-pretrained, only the
# task-aligned assigner loses its head start.
if [ ! -f ./models/pretrain_v1.pth ] && [ -n "${PRETRAIN_URL:-}" ]; then
    echo "Downloading warm-start checkpoint from $PRETRAIN_URL"
    mkdir -p ./models
    "$PY" -c "import urllib.request,sys;urllib.request.urlretrieve(sys.argv[1],'./models/pretrain_v1.pth.part')" "$PRETRAIN_URL"
    head -c 4 ./models/pretrain_v1.pth.part | grep -q "PK"         || { echo "ERROR: download is not a torch archive (HTML interstitial?)"; exit 1; }
    mv ./models/pretrain_v1.pth.part ./models/pretrain_v1.pth
fi
WARM=()
if [ -f ./models/pretrain_v1.pth ]; then
    WARM=(--finetune ./models/pretrain_v1.pth)
    echo "Warm-starting from models/pretrain_v1.pth"
fi
"$PY" train.py \
    --train_data ./public/annotations/train.json \
    --val_data ./public/annotations/val.json \
    --image_dir ./public/train/images \
    --val_image_dir ./public/val/images \
    --checkpoint_dir ./models/ \
    "${WARM[@]}" \
    --epochs 150 \
    --batch_size 16 \
    --img_size 640 \
    --levels p3 \
    --lr 1e-3 \
    --weight_decay 0.05 \
    --num_workers 8 \
    --cache_ram \
    --val_start_epoch 10 \
    --val_interval 2 \
    "$@"

echo "=== 4. Re-tune the post-processing thresholds on the trained checkpoint ==="
"$PY" tune_postprocess.py \
    --ground_truth ./public/annotations/val.json \
    --image_dir ./public/val/images \
    --output ./models/postprocess_grid.json

echo "=== 5. Package the weights for download (NOT the submission archive) ==="
# `zip` is not installed on most CUDA images; use the stdlib.
"$PY" - <<'PYPACK'
import os, zipfile
out = 'models_trained.zip'
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as zf:
    for name in ('models/best.pth', 'models/last.pth', 'models/postprocess_grid.json', 'train.log'):
        if os.path.exists(name):
            zf.write(name, arcname=os.path.basename(name))
            print(f"  + {name}")
print(f"{out}: {os.path.getsize(out)/1e6:.1f} MB")
PYPACK
echo "Done. Download models_trained.zip, publish best.pth, then set MODEL_URL in predict.py."
