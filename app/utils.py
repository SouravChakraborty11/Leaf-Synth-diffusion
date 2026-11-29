"""Shared helpers for the LeafSynth Streamlit app."""
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import DISPLAY  # noqa: E402
from src.diffusion import load_model, to_uint8  # noqa: E402

RESULTS = Path(os.environ.get("LEAFSYNTH_RESULTS_DIR", ROOT / "results"))
CKPTS = Path(os.environ.get("LEAFSYNTH_CKPT_DIR", ROOT / "checkpoints"))
MODEL_FILES = {"baseline": "baseline.pt", "improved": "improved.pt"}
GREEN, DARK, LIGHT, GREY = "#2e7d32", "#1b5e20", "#e8f5e9", "#9e9e9e"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ON_CPU = DEVICE == "cpu"
# image-count caps (Streamlit Community Cloud is CPU-only)
MAX_GENERATE = 8 if ON_CPU else 32
MAX_COMPARE = 4 if ON_CPU else 16
MAX_PER_CLASS = 10 if ON_CPU else 200


def _hf_repo():
    repo = os.environ.get("LEAFSYNTH_HF_REPO")
    if repo:
        return repo
    try:
        return st.secrets.get("LEAFSYNTH_HF_REPO")
    except Exception:
        return None


@st.cache_resource(show_spinner="Looking for model checkpoints ...")
def ensure_checkpoints() -> dict:
    """Download missing checkpoints from the HF Hub on first run. Returns availability map."""
    CKPTS.mkdir(parents=True, exist_ok=True)
    repo, err = _hf_repo(), None
    for name, fn in MODEL_FILES.items():
        if (CKPTS / fn).exists() or not repo:
            continue
        try:
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo, fn, local_dir=str(CKPTS))
        except Exception as e:  # network / private repo / missing file -> demo mode
            err = str(e)
    return {"available": {n: (CKPTS / f).exists() for n, f in MODEL_FILES.items()},
            "repo": repo, "error": err}


@st.cache_resource(show_spinner="Loading model ...")
def get_bundle(name: str, device: str = DEVICE):
    p = CKPTS / MODEL_FILES[name]
    return load_model(p, device) if p.exists() else None


def demo_mode() -> bool:
    return not ensure_checkpoints()["available"]["improved"]


def class_names(bundle=None):
    keys = bundle.classes if bundle else list(DISPLAY)
    return keys, [DISPLAY.get(k, k.replace("_", " ").title()) for k in keys]


def generate_images(bundle, labels, sampler="ddim", steps=25, guidance=1.0, seed=0, eta=1.0,
                    progress=None):
    """-> (uint8 array N,H,W,3, seconds)."""
    g = torch.Generator(device=bundle.diffusion.device).manual_seed(int(seed))
    y = torch.tensor(labels, dtype=torch.long, device=bundle.diffusion.device)
    cb = (lambda i, n: progress(i / n)) if progress else None
    t0 = time.perf_counter()
    x = bundle.diffusion.sample(bundle.model, y, bundle.img_size, sampler, steps, eta=eta,
                                guidance=guidance, generator=g, callback=cb)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return to_uint8(x).cpu().permute(0, 2, 3, 1).numpy(), dt


def upscale(arr, factor=3):
    return np.array(Image.fromarray(arr).resize((arr.shape[1] * factor, arr.shape[0] * factor),
                                                Image.BICUBIC))


def show_grid(images, captions=None, cols=4, factor=3):
    columns = st.columns(cols)
    for i, im in enumerate(images):
        columns[i % cols].image(upscale(im, factor), caption=(captions[i] if captions else None),
                                width="stretch")


def make_zip(images_by_class: dict) -> bytes:
    """ImageFolder layout: dataset/<class>/<class>_0001.png"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for cname, imgs in images_by_class.items():
            for i, im in enumerate(imgs):
                b = io.BytesIO()
                Image.fromarray(im).save(b, format="PNG")
                z.writestr(f"leafsynth_dataset/{cname}/{cname}_{i + 1:04d}.png", b.getvalue())
    return buf.getvalue()


# ----------------------------------------------------------------- results
def load_metrics():
    p = RESULTS / "metrics.csv"
    return pd.read_csv(p) if p.exists() else None


def load_downstream():
    p = RESULTS / "downstream.csv"
    return pd.read_csv(p) if p.exists() else None


def load_summary():
    p = RESULTS / "summary.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_loss(name):
    p = RESULTS / f"loss_{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def sample_images():
    d = RESULTS / "samples"
    return sorted(d.glob("improved_*.png")) if d.exists() else []


# ------------------------------------------------------------------- style
CSS = f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1150px; }}
h1, h2, h3 {{ color: {DARK}; }}
.hero {{ background: linear-gradient(120deg, {DARK}, {GREEN} 60%, #66bb6a);
        color: white; padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.2rem; }}
.hero h1 {{ color: white; margin: 0; font-size: 2.2rem; }}
.hero p {{ margin: .3rem 0 0 0; opacity: .92; font-size: 1.05rem; }}
.card {{ background: {LIGHT}; border: 1px solid #c8e6c9; border-radius: 14px; padding: 1rem 1.2rem; }}
.card .v {{ font-size: 1.9rem; font-weight: 700; color: {DARK}; line-height: 1.1; }}
.card .l {{ color: #4a6b4d; font-size: .85rem; text-transform: uppercase; letter-spacing: .04em; }}
.card .s {{ color: #6b8f6e; font-size: .8rem; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid #c8e6c9; }}
</style>
"""


def setup(title: str, icon: str = "🌿", subtitle: str | None = None):
    st.set_page_config(page_title=f"LeafSynth · {title}", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    ck = ensure_checkpoints()
    with st.sidebar:
        st.markdown("### 🌿 LeafSynth")
        st.caption("Fast synthetic crop-disease images")
        if ck["available"]["improved"]:
            st.success(f"Live mode · {'CPU' if ON_CPU else torch.cuda.get_device_name(0)}")
        else:
            st.warning("Demo mode · no checkpoints found — showing precomputed results.")
        if ON_CPU:
            st.caption("Running on CPU: image counts are capped and DDPM-1000 is slow.")
    if subtitle is not None:
        st.markdown(f'<div class="hero"><h1>{icon} {title}</h1><p>{subtitle}</p></div>',
                    unsafe_allow_html=True)


def card(col, value, label, sub=""):
    col.markdown(f'<div class="card"><div class="l">{label}</div><div class="v">{value}</div>'
                 f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def need_models(*names) -> bool:
    """Show a demo-mode message and return False if a model is unavailable."""
    av = ensure_checkpoints()["available"]
    missing = [n for n in names if not av[n]]
    if missing:
        st.info(f"Checkpoint(s) **{', '.join(missing)}** not found in `{CKPTS}`. "
                "Set `LEAFSYNTH_HF_REPO` (env var or Streamlit secret) to download them from the "
                "Hugging Face Hub, or train them with the Colab notebook. "
                "Meanwhile see the **Benchmarks** page for precomputed results.")
        return False
    return True
