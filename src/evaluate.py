"""Ablation: quality (FID/KID) vs. speed for baseline and improved models.

    python -m src.evaluate --data data/tomato64.pt --n_images 1000

Rows: linear+DDPM1000, linear+DDIM50, cosine+DDPM1000, cosine+DDIM100/50/25/10.
Outputs (results/): metrics.csv, summary.json, speed_vs_quality.png, loss_curves.png,
samples/compare_<class>.png, samples/improved_<class>.png
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torchvision.utils import make_grid, save_image

from .data import DISPLAY, load_cache
from .diffusion import load_model, to_uint8

GREEN, DARK, GREY = "#2e7d32", "#1b5e20", "#9e9e9e"

# (label, checkpoint name, sampler, steps[, eta])   eta defaults to 0 (deterministic DDIM)
ABLATION = [
    ("Linear + DDPM-1000", "baseline", "ddpm", 1000),
    ("Linear + DDIM-50", "baseline", "ddim", 50),
    ("Cosine + DDPM-1000", "improved", "ddpm", 1000),
    ("Cosine + DDIM-100", "improved", "ddim", 100),
    ("Cosine + DDIM-50", "improved", "ddim", 50),
    ("Cosine + DDIM-25", "improved", "ddim", 25),
    ("Cosine + DDIM-10", "improved", "ddim", 10),
    ("Linear + DDIM-50 (η=1)", "baseline", "ddim", 50, 1.0),
    ("Cosine + DDIM-50 (η=1)", "improved", "ddim", 50, 1.0),
    ("Cosine + DDIM-25 (η=1)", "improved", "ddim", 25, 1.0),
]


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def generate(bundle, labels, sampler, steps, batch, seed, guidance, dev, eta=0.0):
    """Generate images for `labels` in batches; returns (uint8 images, wall time in s)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    outs = []
    sync(dev); t0 = time.perf_counter()
    for i in range(0, len(labels), batch):
        y = labels[i:i + batch].to(dev)
        x = bundle.diffusion.sample(bundle.model, y, bundle.img_size, sampler, steps,
                                    eta=eta, guidance=guidance, generator=g)
        outs.append(to_uint8(x).cpu())
    sync(dev)
    return torch.cat(outs), time.perf_counter() - t0


def plot_tradeoff(df, path):
    """FID against latency; points are numbered and listed in a key so labels never overlap."""
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for n, (_, r) in enumerate(df.iterrows(), 1):
        col = GREY if r.schedule == "linear" else GREEN
        mk = "s" if r.sampler == "ddpm" else ("^" if "η=1" in r.config else "o")
        ax.scatter(r.latency_per_image_s, r.fid, c=col, marker=mk, s=190, zorder=3, edgecolors="black",
                   linewidths=0.6, label=f"{n}. {r.config}")
        ax.annotate(str(n), (r.latency_per_image_s, r.fid), fontsize=7, ha="center", va="center",
                    color="white" if col == GREEN else "black", zorder=4, fontweight="bold")
    ax.set_xscale("log"); ax.set_xlabel("Latency per image (s, log scale)")
    ax.set_ylabel("FID (lower is better)")
    ax.set_title("Speed vs. quality (grey = linear, green = cosine)")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, markerscale=0.6, frameon=False,
              title="square: DDPM · circle: DDIM η=0\ntriangle: DDIM η=1", title_fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--n_images", type=int, default=1000, help="generated images per config")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--guidance", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single_repeats", type=int, default=2)
    ap.add_argument("--fid_feature", type=int, default=2048, choices=[64, 192, 768, 2048])
    ap.add_argument("--kid_subset", type=int, default=100)
    ap.add_argument("--grid_per_class", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="run only these labels (default: all)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # row names contain a Greek eta

    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = Path(a.results_dir); (res / "samples").mkdir(parents=True, exist_ok=True)
    data = load_cache(a.data)
    classes, real = data["classes"], data["test_x"]
    n_cls = len(classes)
    labels = torch.arange(a.n_images) % n_cls            # balanced classes, same for every config
    kid_subset = min(a.kid_subset, a.n_images, len(real))
    print(f"device={dev} real_test={len(real)} n_gen={a.n_images}")

    fid = FrechetInceptionDistance(feature=a.fid_feature, reset_real_features=False).to(dev)
    kid = KernelInceptionDistance(feature=a.fid_feature, subset_size=kid_subset,
                                  reset_real_features=False).to(dev)
    for i in range(0, len(real), 100):
        b = real[i:i + 100].to(dev)
        fid.update(b, real=True); kid.update(b, real=True)

    bundles = {n: load_model(Path(a.ckpt_dir) / f"{n}.pt", dev) for n in ("baseline", "improved")}
    gpu = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    # warm-up (CUDA init / cudnn autotune must not pollute the first timing)
    for b in bundles.values():
        generate(b, labels[:2], "ddim", 2, 2, 0, a.guidance, dev)

    rows, gens = [], {}
    for label, ck, sampler, steps, *rest in ABLATION:
        eta = rest[0] if rest else 0.0
        if a.only and label not in a.only:
            continue
        b = bundles[ck]
        print(f"== {label}", flush=True)
        imgs, total = generate(b, labels, sampler, steps, a.batch, a.seed, a.guidance, dev, eta)
        singles = []
        for r in range(a.single_repeats):
            _, ts = generate(b, labels[:1], sampler, steps, 1, a.seed + r, a.guidance, dev, eta)
            singles.append(ts)
        gens[label] = imgs
        fid.reset(); kid.reset()
        for i in range(0, len(imgs), 100):
            c = imgs[i:i + 100].to(dev)
            fid.update(c, real=False); kid.update(c, real=False)
        f = fid.compute().item()
        km, ks = kid.compute()
        rows.append({"config": label, "schedule": b.config["schedule"], "sampler": sampler,
                     "steps": steps, "eta": 1.0 if sampler == "ddpm" else eta, "n_images": a.n_images, "guidance": a.guidance,
                     "fid": f, "kid_mean": km.item(), "kid_std": ks.item(),
                     "latency_per_image_s": total / a.n_images,
                     "single_image_latency_s": sum(singles) / len(singles),
                     "total_time_s": total, "device": gpu})
        print(f"   FID={f:.2f} KID={km.item():.4f} per-img={total / a.n_images:.3f}s", flush=True)
        pd.DataFrame(rows).to_csv(res / "metrics_partial.csv", index=False)      # survives a crash

    df = pd.DataFrame(rows)
    base_row = df[df.config == "Linear + DDPM-1000"]
    if len(base_row):
        base_t = base_row.total_time_s.iloc[0]
        df["speedup_vs_baseline"] = base_t / df.total_time_s
    else:
        df["speedup_vs_baseline"] = float("nan")
    df.to_csv(res / "metrics.csv", index=False)
    print(df.round(4).to_string())

    # ---- summary for the app's home page
    summary = {"device": gpu, "n_images": a.n_images}
    for key, lab in (("baseline", "Linear + DDPM-1000"), ("improved", "Cosine + DDIM-50 (η=1)"),
                     ("improved_fast", "Cosine + DDIM-25 (η=1)")):
        r = df[df.config == lab]
        if len(r):
            summary[key] = {k: (float(v) if isinstance(v, (int, float)) else v)
                            for k, v in r.iloc[0].to_dict().items()}
    (res / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---- speed vs. quality plot
    plot_tradeoff(df, res / "speed_vs_quality.png")

    # ---- training loss curves
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, col in (("baseline", GREY), ("improved", GREEN)):
        p = res / f"loss_{name}.csv"
        if p.exists():
            d = pd.read_csv(p)
            ax.plot(d.epoch, d.loss, c=col, label=f"{name} ({bundles[name].config['schedule']})")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Epsilon MSE loss"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title("Training loss"); fig.tight_layout()
    fig.savefig(res / "loss_curves.png", dpi=150); plt.close(fig)

    # ---- sample grids per class (same labels + same seed => same starting noise)
    k = a.grid_per_class
    lb, li = "Linear + DDPM-1000", "Cosine + DDIM-50 (η=1)"
    for ci, cname in enumerate(classes):
        idx = (labels == ci).nonzero().squeeze(1)[:k]
        if li in gens:
            save_image(make_grid(gens[li][idx].float() / 255, nrow=k, padding=2),
                       res / "samples" / f"improved_{cname}.png")
        if lb in gens and li in gens:
            rows_ = torch.cat([gens[lb][idx], gens[li][idx]]).float() / 255
            save_image(make_grid(rows_, nrow=k, padding=2), res / "samples" / f"compare_{cname}.png")
    # real vs generated grid for visual inspection (rows: real, then one per configuration)
    picks = [n for n in ("Linear + DDPM-1000", "Cosine + DDIM-50", "Cosine + DDIM-50 (η=1)") if n in gens]
    if picks:
        stack = []
        for ci in range(n_cls):
            stack.append(real[data["test_y"] == ci][:2])
        top = torch.cat(stack)
        idx = torch.cat([(labels == ci).nonzero().squeeze(1)[:2] for ci in range(n_cls)])
        save_image(make_grid(torch.cat([top] + [gens[n][idx] for n in picks]).float() / 255, nrow=len(idx),
                             padding=2), res / "samples" / "overview.png")
    print(f"results written to {res}")


if __name__ == "__main__":
    main()
