"""PlantVillage (tomato subset) loading, caching and a tiny fake dataset for smoke tests.

Usage:
    python -m src.data --root data/plantvillage --out data/tomato64.pt
    python -m src.data --fake data/fake_raw --root data/fake_raw --out data/fake64.pt
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CLASSES = ["healthy", "early_blight", "late_blight", "bacterial_spot"]
DISPLAY = {"healthy": "Healthy", "early_blight": "Early blight",
           "late_blight": "Late blight", "bacterial_spot": "Bacterial spot"}
# normalised (lowercase, letters only) folder names -> class key
FOLDER_NORM = {"healthy": "tomatohealthy", "early_blight": "tomatoearlyblight",
               "late_blight": "tomatolateblight", "bacterial_spot": "tomatobacterialspot"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def norm(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def _images_in(d: Path):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def _score(path: Path) -> int:
    parts = {norm(p) for p in path.parts}
    if "color" in parts:
        return 0
    if parts & {"grayscale", "segmented"}:
        return 2
    return 1


def find_class_dirs(root) -> dict:
    """Recursively locate one folder per class, matched by normalised name; prefer 'color'."""
    root = Path(root)
    cands = {k: [] for k in CLASSES}
    for dirpath, dirnames, _ in os.walk(root):
        for dn in dirnames:
            for key, target in FOLDER_NORM.items():
                if norm(dn) == target:
                    p = Path(dirpath) / dn
                    if _images_in(p):
                        cands[key].append(p)
    out = {}
    for key, lst in cands.items():
        if not lst:
            raise FileNotFoundError(f"No folder for class '{key}' (looked for '{FOLDER_NORM[key]}') under {root}")
        out[key] = sorted(lst, key=lambda p: (_score(p), len(str(p))))[0]
    return out


def build_cache(root, out, size=64, test_frac=0.1, seed=42):
    """Resize to size x size RGB, fixed per-class 90/10 split, save uint8 tensors."""
    dirs = find_class_dirs(root)
    g = torch.Generator().manual_seed(seed)
    tr_x, tr_y, te_x, te_y = [], [], [], []
    for ci, key in enumerate(CLASSES):
        files = _images_in(dirs[key])
        print(f"[{key}] {len(files)} images from {dirs[key]}")
        arr = np.stack([np.asarray(Image.open(f).convert("RGB").resize((size, size), Image.BICUBIC))
                        for f in files])
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()  # N,3,H,W uint8
        perm = torch.randperm(len(x), generator=g)
        n_test = max(1, round(test_frac * len(x)))
        te, tr = perm[:n_test], perm[n_test:]
        tr_x.append(x[tr]); tr_y.append(torch.full((len(tr),), ci))
        te_x.append(x[te]); te_y.append(torch.full((len(te),), ci))
    data = {"train_x": torch.cat(tr_x), "train_y": torch.cat(tr_y),
            "test_x": torch.cat(te_x), "test_y": torch.cat(te_y),
            "classes": CLASSES, "img_size": size, "seed": seed}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, out)
    print(f"saved {out}: train={len(data['train_x'])} test={len(data['test_x'])}")
    return data


def load_cache(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def to_float(x_uint8):
    """uint8 [0,255] -> float [-1,1]."""
    return x_uint8.float() / 127.5 - 1.0


def make_fake_dataset(root, n_per_class=12, size=72, seed=0):
    """Random-colour 'leaf' images in a Kaggle-like layout (with a grayscale distractor)."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    base = {"healthy": (60, 160, 60), "early_blight": (150, 120, 50),
            "late_blight": (90, 70, 60), "bacterial_spot": (120, 150, 40)}
    names = {"healthy": "Tomato___healthy", "early_blight": "Tomato___Early_blight",
             "late_blight": "Tomato___Late_blight", "bacterial_spot": "Tomato___Bacterial_spot"}
    for key in CLASSES:
        for sub, nm in (("color", names[key]), ("grayscale", names[key])):
            d = root / "plantvillage" / sub / nm
            d.mkdir(parents=True, exist_ok=True)
            for i in range(n_per_class):
                img = np.clip(np.array(base[key]) + rng.normal(0, 25, (size, size, 3)), 0, 255)
                if sub == "grayscale":
                    img[:] = img.mean(-1, keepdims=True)
                Image.fromarray(img.astype(np.uint8)).save(d / f"{i}.jpg")
    print(f"fake dataset written to {root}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="folder containing the PlantVillage class folders")
    ap.add_argument("--out", default="data/tomato64.pt")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fake", help="write a tiny fake dataset to this folder first")
    ap.add_argument("--fake_n", type=int, default=12)
    a = ap.parse_args()
    if a.fake:
        make_fake_dataset(a.fake, a.fake_n)
    if a.root:
        build_cache(a.root, a.out, a.size, seed=a.seed)
