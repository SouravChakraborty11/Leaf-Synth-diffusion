"""Downstream proof: does synthetic data help a classifier under data scarcity?

Trains ResNet18 (from scratch) on
  (a) 10% of real train images,
  (b) 10% real + synthetic images from the improved model,
  (c) 100% real train images (upper bound),
and reports accuracy / macro-F1 on the real held-out test set.

    python -m src.downstream --data data/tomato64.pt --synth_per_class 500
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import accuracy_score, f1_score

from .data import load_cache, to_float
from .diffusion import load_model, to_uint8


def make_resnet(n_classes):
    m = torchvision.models.resnet18(weights=None, num_classes=n_classes)
    return m


def train_eval(x, y, xt, yt, n_classes, epochs, batch, lr, dev, seed):
    torch.manual_seed(seed)
    m = make_resnet(n_classes).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * max(1, len(x) // batch))
    x, y = x.to(dev), y.to(dev)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(x), device=dev)
        for i in range(max(1, len(x) // batch)):
            idx = perm[i * batch:(i + 1) * batch]
            xb = to_float(x[idx])
            flip = torch.rand(len(xb), device=dev) < 0.5
            xb = torch.where(flip[:, None, None, None], xb.flip(-1), xb)
            loss = nn.functional.cross_entropy(m(xb), y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    m.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(xt), 256):
            preds.append(m(to_float(xt[i:i + 256]).to(dev)).argmax(1).cpu())
    p = torch.cat(preds).numpy()
    return accuracy_score(yt.numpy(), p), f1_score(yt.numpy(), p, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--ckpt", default="checkpoints/improved.pt")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--frac", type=float, default=0.10, help="fraction of real train data kept")
    ap.add_argument("--synth_per_class", type=int, default=500)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--gen_batch", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3, help="classifier seeds to average")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_cache(a.data)
    K = len(data["classes"])
    trx, try_, tex, tey = data["train_x"], data["train_y"], data["test_x"], data["test_y"]

    g = torch.Generator().manual_seed(a.seed)
    keep = []
    for c in range(K):                                   # stratified 10% subset
        idx = (try_ == c).nonzero().squeeze(1)
        idx = idx[torch.randperm(len(idx), generator=g)][:max(1, round(a.frac * len(idx)))]
        keep.append(idx)
    keep = torch.cat(keep)
    rx, ry = trx[keep], try_[keep]
    print(f"real subset: {len(rx)} images ({a.frac:.0%} of {len(trx)})")

    bundle = load_model(a.ckpt, dev)
    labels = torch.arange(a.synth_per_class * K) % K
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    outs = []
    for i in range(0, len(labels), a.gen_batch):
        y = labels[i:i + a.gen_batch].to(dev)
        outs.append(to_uint8(bundle.diffusion.sample(bundle.model, y, bundle.img_size, "ddim",
                                                     a.steps, guidance=a.guidance, generator=gen)).cpu())
    sx, sy = torch.cat(outs), labels
    print(f"synthetic: {len(sx)} images")

    setups = [(f"Real {a.frac:.0%} only", rx, ry, len(rx), 0),
              (f"Real {a.frac:.0%} + synthetic", torch.cat([rx, sx]), torch.cat([ry, sy]), len(rx), len(sx)),
              ("Real 100% (upper bound)", trx, try_, len(trx), 0)]
    rows = []
    for name, x, y, n_real, n_syn in setups:
        accs, f1s = [], []
        for s in range(a.seeds):
            acc, f1 = train_eval(x, y, tex, tey, K, a.epochs, a.batch, a.lr, dev, s)
            accs.append(acc); f1s.append(f1)
        t = torch.tensor
        rows.append({"setup": name, "n_real": n_real, "n_synthetic": n_syn, "n_train_total": len(x),
                     "accuracy": t(accs).mean().item(), "accuracy_std": t(accs).std(unbiased=False).item(),
                     "macro_f1": t(f1s).mean().item(), "macro_f1_std": t(f1s).std(unbiased=False).item(),
                     "test_images": len(tex), "seeds": a.seeds})
        print(rows[-1], flush=True)
    out = Path(a.results_dir); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "downstream.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
