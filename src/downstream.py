"""Downstream proof: does synthetic data help a classifier under data scarcity?

Default run: ResNet18 (from scratch) trained on
  (a) 10% of real train images, (b) 10% real + synthetic, (c) 100% real (upper bound);
accuracy / macro-F1 are measured on the real held-out test set.  -> results/downstream.csv

    python -m src.downstream --data data/tomato64.pt --synth_per_class 500
    python -m src.downstream --grid        # real-fraction x synthetic-amount x guidance study
                                           # -> results/sweeps/downstream_grid.csv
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


def train_eval(x, y, xt, yt, n_classes, epochs, batch, lr, dev, seed):
    torch.manual_seed(seed)
    m = torchvision.models.resnet18(weights=None, num_classes=n_classes).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    spe = max(1, len(x) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * spe)
    x, y = x.to(dev), y.to(dev)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(x), device=dev)
        for i in range(spe):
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


def multi_seed(x, y, xt, yt, K, a, dev):
    accs, f1s = [], []
    for s in range(a.seeds):
        acc, f1 = train_eval(x, y, xt, yt, K, a.epochs, a.batch, a.lr, dev, s)
        accs.append(acc); f1s.append(f1)
    t = torch.tensor
    return {"accuracy": t(accs).mean().item(), "accuracy_std": t(accs).std(unbiased=False).item(),
            "macro_f1": t(f1s).mean().item(), "macro_f1_std": t(f1s).std(unbiased=False).item()}


def stratified(y, K, frac, seed):
    g = torch.Generator().manual_seed(seed)
    keep = []
    for c in range(K):
        idx = (y == c).nonzero().squeeze(1)
        keep.append(idx[torch.randperm(len(idx), generator=g)][:max(1, round(frac * len(idx)))])
    return torch.cat(keep)


def synth(bundle, per_class, K, steps, guidance, seed, gen_batch, dev, eta=0.0):
    labels = torch.arange(per_class * K) % K
    g = torch.Generator(device=dev).manual_seed(seed)
    outs = []
    for i in range(0, len(labels), gen_batch):
        y = labels[i:i + gen_batch].to(dev)
        outs.append(to_uint8(bundle.diffusion.sample(bundle.model, y, bundle.img_size, "ddim", steps,
                                                     eta=eta, guidance=guidance, generator=g)).cpu())
    return torch.cat(outs), labels


def take_per_class(x, y, K, n):
    idx = torch.cat([(y == c).nonzero().squeeze(1)[:n] for c in range(K)])
    return x[idx], y[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--ckpt", default="checkpoints/improved.pt")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--frac", type=float, default=0.10, help="fraction of real train data kept")
    ap.add_argument("--synth_per_class", type=int, default=500)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eta", type=float, default=1.0, help="DDIM stochasticity used to generate synthetic images")
    ap.add_argument("--guidance", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--gen_batch", type=int, default=100)
    ap.add_argument("--seeds", type=int, default=3, help="classifier seeds to average")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--grid", action="store_true", help="run the hyperparameter grid instead")
    ap.add_argument("--grid_fracs", type=float, nargs="+", default=[0.02, 0.05, 0.10, 0.20])
    ap.add_argument("--grid_synth", type=int, nargs="+", default=[0, 100, 250, 500])
    ap.add_argument("--grid_guidance", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    ap.add_argument("--force", action="store_true", help="ignore saved grid rows")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_cache(a.data)
    K = len(data["classes"])
    trx, try_, tex, tey = data["train_x"], data["train_y"], data["test_x"], data["test_y"]
    bundle = load_model(a.ckpt, dev)
    out = Path(a.results_dir)

    if not a.grid:
        keep = stratified(try_, K, a.frac, a.seed)
        rx, ry = trx[keep], try_[keep]
        print(f"real subset: {len(rx)} images ({a.frac:.0%} of {len(trx)})")
        sx, sy = synth(bundle, a.synth_per_class, K, a.steps, a.guidance, a.seed, a.gen_batch, dev, a.eta)
        setups = [(f"Real {a.frac:.0%} only", rx, ry, len(rx), 0),
                  (f"Real {a.frac:.0%} + synthetic", torch.cat([rx, sx]), torch.cat([ry, sy]), len(rx), len(sx)),
                  ("Real 100% (upper bound)", trx, try_, len(trx), 0)]
        rows = []
        for name, x, y, n_real, n_syn in setups:
            rows.append({"setup": name, "n_real": n_real, "n_synthetic": n_syn, "n_train_total": len(x),
                         **multi_seed(x, y, tex, tey, K, a, dev), "test_images": len(tex), "seeds": a.seeds})
            print(rows[-1], flush=True)
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / "downstream.csv", index=False)
        print(pd.DataFrame(rows).round(4).to_string())
        return

    # ---------------------------------------------------------------- grid study
    out = out / "sweeps"; out.mkdir(parents=True, exist_ok=True)
    max_syn = max(a.grid_synth)
    csv = out / "downstream_grid.csv"
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() and not a.force else []
    key = lambda kind, frac, n_syn, w: (kind, round(float(frac), 4), int(n_syn), float(w))
    done = {key(r["kind"], r["real_frac"], r["synth_per_class"], r["guidance"]) for r in rows
            if r["seeds"] == a.seeds}
    cache = {}

    def pool(w):                                                # generated only when a missing row needs it
        if w not in cache:
            cache[w] = synth(bundle, max_syn, K, a.steps, w, a.seed, a.gen_batch, dev, a.eta)
            print(f"synthetic pool generated (guidance {w})", flush=True)
        return cache[w]

    def record(kind, frac, n_syn, w, rx, ry):
        if key(kind, frac, n_syn, w) in done:
            return
        x, y, n_real = rx, ry, len(rx)
        if n_syn:
            sx, sy = take_per_class(*pool(w), K, n_syn)
            x, y = torch.cat([rx, sx]), torch.cat([ry, sy])
        r = multi_seed(x, y, tex, tey, K, a, dev)
        done.add(key(kind, frac, n_syn, w))
        rows.append({"kind": kind, "real_frac": frac, "n_real": n_real, "synth_per_class": n_syn,
                     "n_synthetic": n_syn * K, "guidance": w, "seeds": a.seeds, **r})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / "downstream_grid.csv", index=False)

    wmain = 2.0 if 2.0 in a.grid_guidance else a.grid_guidance[0]
    for frac in a.grid_fracs:                                   # fraction x synthetic amount
        keep = stratified(try_, K, frac, a.seed)
        for n_syn in a.grid_synth:
            record("real+synth", frac, n_syn, wmain if n_syn else 0.0, trx[keep], try_[keep])
    keep = stratified(try_, K, 0.10, a.seed)                    # guidance study at 10% real
    for w in a.grid_guidance:
        record("real+synth", 0.10, max_syn, w, trx[keep], try_[keep])
    for w in a.grid_guidance:                                   # synthetic only (train-on-synthetic, test-on-real)
        record("synthetic-only", 0.0, max_syn, w, trx[:0], try_[:0])
    record("real-only", 1.0, 0, 0.0, trx, try_)                 # upper bound
    print(f"saved {out / 'downstream_grid.csv'}")


if __name__ == "__main__":
    main()
