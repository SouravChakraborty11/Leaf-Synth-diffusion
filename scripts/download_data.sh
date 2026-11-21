#!/usr/bin/env bash
# Download PlantVillage from Kaggle and build the cached 64x64 tomato tensor file.
# Requires a Kaggle API token: ~/.kaggle/kaggle.json  (Kaggle > Settings > Create New Token)
set -euo pipefail

DEST="${1:-data}"
mkdir -p "$DEST"
pip install -q kaggle
# This version has color/ grayscale/ segmented/ sub-folders with Tomato___* class folders.
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p "$DEST" --unzip
python -m src.data --root "$DEST" --out "$DEST/tomato64.pt" --size 64
