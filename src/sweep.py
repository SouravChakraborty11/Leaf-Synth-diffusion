"""Hyperparameter studies. Every stage writes a CSV into results/sweeps/ and is resumable.

    python -m src.sweep --stage sampler   # DDIM steps, eta, guidance, x0-clipping (no retraining)
    python -m src.sweep --stage epochs    # FID vs training epochs (needs snapshots from train.py)
    python -m src.sweep --stage latency   # batch size vs latency / memory
    python -m src.sweep --stage train     # retrain with different lr / EMA / width / label-dropout / schedule / cosine s
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import torch

from .data import load_cache
from .diffusion import load_model
from .metrics import QualityMeter, diversity, generate
from .unet import count_params

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _save(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  -> {path} ({len(rows)} rows)", flush=True)


def _setup(a):
    data = load_cache(a.data)
    labels = torch.arange(a.n_images) % len(data["classes"])
    meter = QualityMeter(data["test_x"], DEV, a.fid_feature, a.kid_subset, a.n_images)
    return data, labels, meter


def _eval(meter, bundle, labels, n_classes, sampler, steps, batch, seed, guidance=1.0, eta=0.0, clip=True):
    imgs, t = generate(bundle, labels, sampler, steps, batch, seed, guidance, eta, clip, DEV)
    r = meter.score(imgs)
    r.update({"latency_per_image_s": t / len(labels), "total_time_s": t,
              "diversity": diversity(imgs, labels, n_classes), "n_images": len(labels)})
    print(f"    FID={r['fid']:.2f} KID={r['kid_mean']:.4f} {r['latency_per_image_s']:.3f}s/img", flush=True)
    return r


# ------------------------------------------------------------------ sampler
def stage_sampler(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    data, labels, meter = _setup(a)
    K = len(data["classes"])
    bundles = {n: load_model(Path(a.ckpt_dir) / f"{n}.pt", DEV) for n in ("baseline", "improved")}
    generate(bundles["improved"], labels[:2], "ddim", 2, 2, 0, dev=DEV)  # warm-up
    steps_list = [5, 10, 25, 50, 100, 250]

    def run(name, fn):
        p = out / name
        if p.exists() and not a.force:
            print(f"skip {name} (exists)"); return
        print(f"== {name}", flush=True)
        _save(fn(), p)

    def steps_grid():
        rows = []
        for ck in ("baseline", "improved"):
            for s in steps_list:
                print(f"  {ck} DDIM-{s}", flush=True)
                r = _eval(meter, bundles[ck], labels, K, "ddim", s, a.batch, a.seed)
                rows.append({"model": ck, "schedule": bundles[ck].config["schedule"], "steps": s, **r})
        return rows

    def eta_grid():
        rows = []
        for s in (10, 25, 50, 100):
            for eta in (0.0, 0.25, 0.5, 1.0):
                print(f"  DDIM-{s} eta={eta}", flush=True)
                r = _eval(meter, bundles["improved"], labels, K, "ddim", s, a.batch, a.seed, eta=eta)
                rows.append({"steps": s, "eta": eta, **r})
        return rows

    def guidance_grid():
        rows = []
        for w in (1.0, 1.5, 2.0, 3.0, 5.0):
            print(f"  guidance w={w}", flush=True)
            r = _eval(meter, bundles["improved"], labels, K, "ddim", 50, a.batch, a.seed, guidance=w)
            rows.append({"guidance": w, **r})
        return rows

    def clip_grid():
        rows = []
        for s in (10, 25, 50):
            for clip in (True, False):
                print(f"  DDIM-{s} clip={clip}", flush=True)
                r = _eval(meter, bundles["improved"], labels, K, "ddim", s, a.batch, a.seed, clip=clip)
                rows.append({"steps": s, "clip_x0": clip, **r})
        return rows

    run("sampler_steps.csv", steps_grid)
    run("sampler_eta.csv", eta_grid)
    run("sampler_guidance.csv", guidance_grid)
    run("sampler_clip.csv", clip_grid)


# ------------------------------------------------------------------- epochs
def stage_epochs(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    p = out / "epochs_curve.csv"
    if p.exists() and not a.force:
        print("skip epochs_curve.csv (exists)"); return
    data, labels, meter = _setup(a)
    K = len(data["classes"])
    rows = []
    for name in ("baseline", "improved"):
        files = sorted(Path(a.ckpt_dir).glob(f"{name}_ep*.pt"), key=lambda f: int(f.stem.split("_ep")[1]))
        files.append(Path(a.ckpt_dir) / f"{name}.pt")
        for f in files:
            b = load_model(f, DEV)
            ep = torch.load(f, map_location="cpu", weights_only=False)["epoch"]
            for s in (50, 10):
                print(f"  {name} epoch {ep} DDIM-{s}", flush=True)
                r = _eval(meter, b, labels, K, "ddim", s, a.batch, a.seed, eta=1.0)
                rows.append({"model": name, "schedule": b.config["schedule"], "epoch": ep, "steps": s, **r})
    _save(rows, p)


# ------------------------------------------------------------------ latency
def stage_latency(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    p = out / "latency_batch.csv"
    if p.exists() and not a.force:
        print("skip latency_batch.csv (exists)"); return
    rows = []
    cfgs = [("baseline", "ddpm", 1000), ("improved", "ddim", 100), ("improved", "ddim", 50),
            ("improved", "ddim", 25), ("improved", "ddim", 10)]
    bundles = {n: load_model(Path(a.ckpt_dir) / f"{n}.pt", DEV) for n in ("baseline", "improved")}
    generate(bundles["improved"], torch.zeros(2, dtype=torch.long), "ddim", 2, 2, 0, dev=DEV)
    for ck, smp, steps in cfgs:
        for bs in (1, 4, 16, 64):
            if smp == "ddpm" and bs == 4:
                continue
            if DEV == "cuda":
                torch.cuda.reset_peak_memory_stats()
            labels = torch.arange(bs) % 4
            _, t = generate(bundles[ck], labels, smp, steps, bs, 0, dev=DEV)
            mem = torch.cuda.max_memory_allocated() / 1e9 if DEV == "cuda" else float("nan")
            rows.append({"model": ck, "sampler": smp, "steps": steps, "batch": bs, "batch_time_s": t,
                         "latency_per_image_s": t / bs, "throughput_img_per_s": bs / t, "peak_mem_gb": mem})
            print(f"  {ck} {smp}-{steps} bs={bs}: {t:.2f}s ({t / bs:.3f}s/img)", flush=True)
    _save(rows, p)


# -------------------------------------------------------------------- train
REF = {"schedule": "cosine", "lr": 2e-4, "ema": 0.999, "base": 32, "p_uncond": 0.1, "cosine_s": 0.008}
# (group, tag, overrides)
TRAIN_SPECS = [
    ("reference", "ref_cosine", {}),
    ("schedule", "linear", {"schedule": "linear"}),
    ("lr", "lr1e-4", {"lr": 1e-4}),
    ("lr", "lr5e-4", {"lr": 5e-4}),
    ("ema", "ema0.99", {"ema": 0.99}),
    ("ema", "ema0.9999", {"ema": 0.9999}),
    ("width", "base24", {"base": 24}),
    ("width", "base40", {"base": 40}),
    ("p_uncond", "pu0.0", {"p_uncond": 0.0}),
    ("p_uncond", "pu0.2", {"p_uncond": 0.2}),
    ("cosine_s", "s0.0", {"cosine_s": 0.0}),
    ("cosine_s", "s0.05", {"cosine_s": 0.05}),
]


def stage_train(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    ck_dir = Path(a.ckpt_dir) / "sweep"; ck_dir.mkdir(parents=True, exist_ok=True)
    p = out / "train_sweep.csv"
    done = pd.read_csv(p).to_dict("records") if p.exists() and not a.force else []
    finished = {r["tag"] for r in done}
    data, labels, meter = _setup(a)
    K = len(data["classes"])
    for group, tag, ov in TRAIN_SPECS:
        if tag in finished:
            print(f"skip {tag} (done)"); continue
        hp = {**REF, **ov}
        name = f"sw_{tag}"
        print(f"== train {tag}: {hp}", flush=True)
        cmd = [sys.executable, "-m", "src.train", "--data", a.data, "--name", name,
               "--schedule", hp["schedule"], "--lr", str(hp["lr"]), "--ema", str(hp["ema"]),
               "--base", str(hp["base"]), "--p_uncond", str(hp["p_uncond"]),
               "--cosine_s", str(hp["cosine_s"]), "--epochs", str(a.sweep_epochs),
               "--save_every", "5", "--ckpt_dir", str(ck_dir), "--results_dir", str(out / "logs"),
               "--resume"]
        t0 = time.time()
        with open(out / "logs" / f"{name}.log", "a") as lf:
            subprocess.run(cmd, check=True, stdout=lf, stderr=subprocess.STDOUT)
        train_time = time.time() - t0
        loss = pd.read_csv(out / "logs" / f"loss_{name}.csv")
        b = load_model(ck_dir / f"{name}.pt", DEV)
        params = count_params(b.model) / 1e6
        (ck_dir / f"{name}_resume.pt").unlink(missing_ok=True)   # keep disk usage small
        gws = (1.0, 2.0, 4.0) if group in ("p_uncond", "reference") else (1.0,)
        for s in (50, 10):
            for w in (gws if s == 50 else (1.0,)):
                print(f"  eval {tag} DDIM-{s} w={w}", flush=True)
                r = _eval(meter, b, labels, K, "ddim", s, a.batch, a.seed, guidance=w, eta=1.0)
                done.append({"group": group, "tag": tag, **hp, "epochs": a.sweep_epochs, "params_M": params,
                             "train_time_s": train_time, "final_loss": float(loss.loss.iloc[-5:].mean()),
                             "sampler_steps": s, "guidance": w, **r})
        _save(done, p)        # save after each run so interruptions lose nothing
        del b
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["sampler", "epochs", "latency", "train", "all"])
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--out", default="results/sweeps")
    ap.add_argument("--n_images", type=int, default=300, help="generated images per sweep point")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sweep_epochs", type=int, default=30, help="epochs for each retrained sweep model")
    ap.add_argument("--fid_feature", type=int, default=2048, choices=[64, 192, 768, 2048])
    ap.add_argument("--kid_subset", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    stages = ["sampler", "epochs", "latency", "train"] if a.stage == "all" else [a.stage]
    for s in stages:
        {"sampler": stage_sampler, "epochs": stage_epochs, "latency": stage_latency,
         "train": stage_train}[s](a)


if __name__ == "__main__":
    main()
