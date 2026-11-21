"""Train a class-conditional diffusion model (baseline = linear, improved = cosine).

    python -m src.train --data data/tomato64.pt --schedule linear --name baseline --epochs 150
    python -m src.train --data data/tomato64.pt --schedule cosine --name improved --epochs 150

Both runs use the same seed, data, architecture and budget; only the noise schedule differs.
"""
import argparse
import copy
import csv
import time
from pathlib import Path

import torch

from .data import load_cache, to_float
from .diffusion import Diffusion, build_model
from .unet import count_params


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--schedule", choices=["linear", "cosine"], required=True)
    ap.add_argument("--name", required=True, help="checkpoint name, e.g. baseline / improved")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N steps (smoke tests)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--cosine_s", type=float, default=0.008, help="cosine schedule offset s")
    ap.add_argument("--snapshots", type=int, nargs="*", default=[],
                    help="epochs at which an extra ema checkpoint <name>_ep<E>.pt is saved")
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--ch_mult", type=int, nargs="+", default=[1, 2, 4, 8, 8])
    ap.add_argument("--num_res", type=int, default=2)
    ap.add_argument("--attn_res", type=int, nargs="+", default=[16])
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=10, help="epochs between checkpoint saves")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda" and not a.no_amp
    torch.manual_seed(a.seed)

    data = load_cache(a.data)
    x_all = data["train_x"].to(dev)                     # uint8, N,3,H,W (train split only)
    y_all = data["train_y"].to(dev)
    N, img = len(x_all), data["img_size"]
    cfg = {"schedule": a.schedule, "T": a.T, "cosine_s": a.cosine_s, "classes": list(data["classes"]), "img_size": img,
           "model_args": {"base": a.base, "ch_mult": list(a.ch_mult), "num_res": a.num_res,
                          "attn_res": list(a.attn_res), "dropout": a.dropout},
           "train_args": {k: v for k, v in vars(a).items() if k not in ("data",)}}

    model = build_model(cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    diff = Diffusion(a.schedule, a.T, dev, a.cosine_s)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    print(f"device={dev} amp={amp} params={count_params(model) / 1e6:.1f}M "
          f"train_images={N} schedule={a.schedule}")

    ck_dir, res_dir = Path(a.ckpt_dir), Path(a.results_dir)
    ck_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    resume_path = ck_dir / f"{a.name}_resume.pt"
    history, step, start_ep = [], 0, 0
    if a.resume and resume_path.exists():
        st = torch.load(resume_path, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"]); scaler.load_state_dict(st["scaler"])
        history, step, start_ep = st["history"], st["step"], st["epoch"]
        print(f"resumed from epoch {start_ep}, step {step}")

    def save_ema(path, epoch):
        torch.save({"config": cfg, "ema": {k: v.half() if v.is_floating_point() else v
                                            for k, v in ema.state_dict().items()},
                    "epoch": epoch, "step": step}, path)

    def save(epoch):
        save_ema(ck_dir / f"{a.name}.pt", epoch)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "history": history, "step": step,
                    "epoch": epoch}, resume_path)
        with open(res_dir / f"loss_{a.name}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["epoch", "step", "loss"])
            w.writerows([[h["epoch"], h["step"], h["loss"]] for h in history])

    steps_per_epoch = max(1, N // a.batch)
    t0, done = time.time(), False
    model.train()
    for ep in range(start_ep, a.epochs):
        perm = torch.randperm(N, device=dev)
        tot, n = 0.0, 0
        for i in range(steps_per_epoch):
            idx = perm[i * a.batch:(i + 1) * a.batch]
            x, y = to_float(x_all[idx]), y_all[idx]
            flip = torch.rand(len(x), device=dev) < 0.5       # horizontal-flip augmentation
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            for g in opt.param_groups:
                g["lr"] = a.lr * min(1.0, (step + 1) / 500)    # warm-up
            with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                loss = diff.loss(model, x, y, a.p_uncond)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            ema_update(ema, model, min(a.ema, (1 + step) / (10 + step)))
            step += 1; tot += loss.item(); n += 1
            if a.max_steps and step >= a.max_steps:
                done = True
                break
        history.append({"epoch": ep + 1, "step": step, "loss": tot / max(n, 1)})
        print(f"epoch {ep + 1}/{a.epochs} step {step} loss {history[-1]['loss']:.4f} "
              f"[{time.time() - t0:.0f}s]", flush=True)
        if (ep + 1) in a.snapshots:
            save_ema(ck_dir / f"{a.name}_ep{ep + 1}.pt", ep + 1)
        if (ep + 1) % a.save_every == 0 or ep + 1 == a.epochs or done:
            save(ep + 1)
        if done:
            break
    print(f"saved {ck_dir / (a.name + '.pt')}")


if __name__ == "__main__":
    main()
