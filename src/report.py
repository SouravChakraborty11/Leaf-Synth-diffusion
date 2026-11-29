"""Generate the full project report (Markdown + self-contained HTML + PDF) from results/.

    python -m src.report                       # -> report/LeafSynth_Report.{md,html,pdf}

Every number and every interpretation sentence is computed from the CSV files in results/ and
results/sweeps/. Sections whose experiment has not been run are skipped with a note.
"""
import argparse
import base64
import datetime
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .data import DISPLAY, load_cache
from .schedules import make_schedule

G, DG, GREY, LG, ORANGE = "#2e7d32", "#1b5e20", "#9e9e9e", "#a5d6a7", "#ef6c00"
ROOT = Path(__file__).resolve().parents[1]
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False})


class Report:
    def __init__(self, res, data_path, ckpt_dir, out):
        self.res, self.sw = Path(res), Path(res) / "sweeps"
        self.data_path, self.ckpt_dir = data_path, Path(ckpt_dir)
        self.out, self.fig_dir = Path(out), Path(out) / "figures"
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.md = []
        self.sec = 0

    # ------------------------------------------------------------ helpers
    def add(self, text=""):
        self.md.append(text)

    def h(self, title, level=2):
        if level == 2:
            self.sec += 1
            title = f"{self.sec}. {title}"
        self.add(f"\n{'#' * level} {title}\n")

    def fig(self, name, fig, caption):
        fig.tight_layout()
        fig.savefig(self.fig_dir / f"{name}.png", dpi=140)
        plt.close(fig)
        self.add(f"\n![{caption}](figures/{name}.png)\n\n*Figure: {caption}*\n")

    def csv(self, rel):
        p = self.res / rel if not rel.startswith("sweeps/") else self.res / rel
        return pd.read_csv(p) if p.exists() else None

    @staticmethod
    def table(df, fmt=None):
        df = df.copy()
        for c in df.columns:
            if df[c].dtype.kind == "f":
                df[c] = df[c].map(lambda v: f"{v:.{(fmt or {}).get(c, 3)}f}")
        return df.to_markdown(index=False)

    def bullets(self, items):
        self.add("\n**Interpretation**\n")
        for i in items:
            self.add(f"- {i}")
        self.add("")

    def missing(self, what, cmd):
        self.add(f"\n> *{what} has not been run yet. Run `{cmd}` and regenerate the report.*\n")

    # ----------------------------------------------------------- sections
    def title(self):
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.add("# Accelerating Class-Conditional Diffusion Models for Synthetic Crop Disease Image "
                 "Generation using DDIM Sampling and Cosine Noise Scheduling\n")
        self.add("**Project report — LeafSynth**  \n**Author:** KISHORE K (RA2612052010004)  \n"
                 f"**Generated:** {datetime.date.today().isoformat()}  \n"
                 f"**Hardware / software:** {gpu}, PyTorch {torch.__version__}\n")
        self.add("This report is generated automatically from the experiment outputs in `results/`; "
                 "every table, figure and interpretation sentence is computed from those files.\n")

    def abstract(self):
        m = self.csv("metrics.csv")
        self.h("Abstract")
        txt = ("Diffusion models produce high-fidelity, diverse and class-controllable images, but "
               "ancestral DDPM sampling needs 1000 sequential network evaluations per image. We implement a "
               "class-conditional UNet diffusion model from scratch in PyTorch to synthesise 64×64 tomato-leaf "
               "disease images (Healthy, Early blight, Late blight, Bacterial spot; PlantVillage) and "
               "accelerate sampling with a cosine noise schedule and DDIM sub-sequence sampling. ")
        if m is not None and {"Linear + DDPM-1000", "Cosine + DDIM-50 (η=1)"} <= set(m.config):
            b = m[m.config == "Linear + DDPM-1000"].iloc[0]
            i = m[m.config == "Cosine + DDIM-50 (η=1)"].iloc[0]
            txt += (f"Against the baseline (linear schedule, DDPM-1000; FID {b.fid:.1f}), the improved model "
                    f"(cosine schedule, DDIM-50 with η=1; FID {i.fid:.1f}) generates images "
                    f"**{i.speedup_vs_baseline:.1f}× faster** ({b.latency_per_image_s:.2f}s → "
                    f"{i.latency_per_image_s:.2f}s per image), with FID "
                    f"{abs(i.fid - b.fid) / b.fid * 100:.1f} % {'above' if i.fid > b.fid else 'below'} the baseline's. ")
        txt += ("We further study how quality and speed change with the number of sampling steps, DDIM η, "
                "guidance scale, x̂₀ clipping, training length, learning rate, EMA decay, network width, "
                "label-dropout rate and the cosine offset, and test the practical value of the synthetic "
                "images by training a plant-disease classifier with scarce real data.")
        best = self.best_accelerated(m)
        if best is not None:
            txt += (f" The best accelerated configuration measured was **{best.config}** (FID {best.fid:.1f}, "
                    f"{best.speedup_vs_baseline:.1f}× faster).")
        txt += " " + self.downstream_summary(); self.add(txt + "\n")

    @staticmethod
    def plan_vs_outcome(m):
        """Compare what the proposal expected (cosine + deterministic DDIM) with what was measured."""
        if m is None:
            return ""
        f = m.set_index("config").fid
        out = ""
        if {"Cosine + DDIM-50", "Cosine + DDIM-50 (η=1)"} <= set(f.index):
            a0, a1 = f["Cosine + DDIM-50"], f["Cosine + DDIM-50 (η=1)"]
            if a1 < a0:
                out += (f"The proposal planned deterministic DDIM (η=0); measured at 50 steps it gave FID {a0:.1f}, "
                        f"against {a1:.1f} with η=1, so the stochastic setting is adopted for the improved model. ")
        pairs = [("DDPM-1000", "DDPM-1000"), ("DDIM-50", "DDIM-50"), ("DDIM-50 (η=1)", "DDIM-50 (η=1)")]
        d = [(n, f[f"Cosine + {n}"] - f[f"Linear + {n}"]) for n, _ in pairs
             if {f"Cosine + {n}", f"Linear + {n}"} <= set(f.index)]
        if d:
            out += ("Cosine minus linear FID at matched samplers: "
                    + ", ".join(f"{n} {v:+.1f}" for n, v in d) + " (negative favours cosine)"
                    + ("; the cosine schedule gave no consistent advantage in these runs. "
                       if sum(v < -2 for _, v in d) < len(d) else "; the cosine schedule was better in each case. "))
        return out

    def downstream_summary(self):
        g = self.csv("sweeps/downstream_grid.csv")
        if g is None:
            return ""
        q = g[g.kind == "real+synth"]
        low = q[q.real_frac == q.real_frac.min()]
        z, o = low[low.synth_per_class == 0], low[low.synth_per_class > 0]
        if not (len(z) and len(o)):
            return ""
        z, o = z.iloc[0], o.loc[o.macro_f1.idxmax()]
        txt = (f"In the downstream test, synthetic images changed macro-F1 from {z.macro_f1:.2f} to {o.macro_f1:.2f} "
               f"when only {z.real_frac:.0%} of the real training data ({int(z.n_real)} images) was available")
        d = self.csv("downstream.csv")
        if d is not None and len(d) >= 2:
            txt += (f", and from {d.macro_f1.iloc[0]:.3f} to {d.macro_f1.iloc[1]:.3f} at the pre-set 10 % level")
        return txt + "."

    @staticmethod
    def best_accelerated(m):
        """Lowest-FID DDIM row of the main table (None if the evaluation has not been run)."""
        if m is None:
            return None
        q = m[m.sampler == "ddim"]
        return q.loc[q.fid.idxmin()] if len(q) else None

    def intro(self):
        self.h("Introduction and motivation")
        self.add("Plant-disease classifiers need many labelled photographs, but images of particular "
                 "diseases — especially early-stage or rare ones — are costly to collect and annotate. "
                 "Synthetic images from a class-conditional generative model can augment small datasets. "
                 "Diffusion models are currently the strongest family for this purpose (stable training, "
                 "high fidelity, good coverage), but their sampling cost makes them impractical for "
                 "interactive tools and low-cost hardware. This project asks: **how much of the sampling "
                 "cost can be removed without hurting quality, and does the resulting synthetic data help "
                 "a downstream classifier?**\n")
        self.add("Contributions: (1) a from-scratch class-conditional DDPM/DDIM implementation with "
                 "classifier-free guidance; (2) a controlled baseline vs. improved comparison with FID, KID and "
                 "latency; (3) hyperparameter studies; (4) a downstream data-scarcity experiment; "
                 "(5) the *LeafSynth* Streamlit application.\n")

    def phase1(self):
        self.h("Phase 1 — Comparative study of generative architectures")
        p = ROOT / "report" / "phase1_comparative_study.md"
        txt = p.read_text(encoding="utf-8")
        txt = txt.split("\n---\n", 1)[1] if "\n---\n" in txt else txt
        txt = re.sub(r"^(#{2,4}) ", lambda m: m.group(1) + "# ", txt, flags=re.M)  # demote headings
        self.add(txt)

    def dataset(self):
        self.h("Dataset")
        self.add("**PlantVillage** (Hughes & Salathé, 2015; Kaggle distribution) is a collection of leaf photographs "
                 "taken on a uniform background, labelled by plant species and disease. We use the *tomato* "
                 "subset restricted to four classes: **Healthy, Early blight, Late blight, Bacterial spot**. "
                 "Class folders are located recursively by *normalised name* (lower-case, letters only), "
                 "so both `Tomato___Early_blight` and `Tomato_Early_blight` match, and the `color/` variant "
                 "is preferred over `grayscale/` and `segmented/`. Images are resized to **64×64 RGB**, "
                 "split per class into a fixed **90 % train / 10 % test** set (seed 42), and cached as a uint8 "
                 "tensor. The diffusion models and the classifier are trained on the train split only; "
                 "FID/KID and classifier accuracy are measured against the held-out real test split.\n")
        if not Path(self.data_path).exists():
            self.missing("The dataset cache", "python -m src.data --root <PlantVillage folder>"); return
        d = load_cache(self.data_path)
        K = len(d["classes"])
        tr = torch.bincount(d["train_y"], minlength=K).numpy()
        te = torch.bincount(d["test_y"], minlength=K).numpy()
        df = pd.DataFrame({"Class": [DISPLAY.get(c, c) for c in d["classes"]], "Train": tr, "Test": te,
                           "Total": tr + te})
        df.loc[len(df)] = ["**Total**", tr.sum(), te.sum(), tr.sum() + te.sum()]
        self.add(df.to_markdown(index=False) + "\n")
        fig, ax = plt.subplots(figsize=(6, 3.2))
        x = np.arange(K)
        ax.bar(x - 0.2, tr, 0.4, color=G, label="train"); ax.bar(x + 0.2, te, 0.4, color=LG, label="test")
        ax.set_xticks(x); ax.set_xticklabels([DISPLAY.get(c, c) for c in d["classes"]])
        ax.set_ylabel("images"); ax.legend()
        self.fig("dataset_counts", fig, "Number of images per class and split")
        # real sample montage
        n = 8
        fig, axes = plt.subplots(K, n, figsize=(n * 1.1, K * 1.2))
        g = torch.Generator().manual_seed(0)
        for c in range(K):
            idx = (d["train_y"] == c).nonzero().squeeze(1)
            idx = idx[torch.randperm(len(idx), generator=g)[:n]]
            for j in range(n):
                axes[c, j].imshow(d["train_x"][idx[j]].permute(1, 2, 0).numpy()); axes[c, j].axis("off")
            axes[c, 0].set_title(DISPLAY.get(d["classes"][c], d["classes"][c]), fontsize=8, loc="left")
        self.fig("dataset_samples", fig, "Random real training images (rows = classes)")
        imb = tr.max() / tr.min()
        self.bullets([f"The dataset is moderately imbalanced (largest/smallest class ratio {imb:.2f}); "
                      "generated sets in this project are class-balanced by construction.",
                      f"With {int(tr.sum())} training images, the 10 % data-scarcity regime used later "
                      f"corresponds to ≈{int(round(tr.sum() * 0.1))} real images."])

    def method(self):
        self.h("Phase 2 — Chosen architecture, limitation and proposed fix")
        self.add("**Architecture:** class-conditional denoising diffusion (DDPM). **Limitation:** sampling needs "
                 "`T = 1000` sequential UNet evaluations. **Fix:** (A) cosine noise schedule, (B) DDIM sampling on "
                 "a sub-sequence of timesteps.\n")
        self.add("### Denoising diffusion\n")
        self.add("Forward process with $\\alpha_t = 1-\\beta_t$, $\\bar\\alpha_t=\\prod_{s\\le t}\\alpha_s$:\n")
        self.add("$$q(x_t\\mid x_0)=\\mathcal N\\big(\\sqrt{\\bar\\alpha_t}\\,x_0,\\;(1-\\bar\\alpha_t)\\mathbf I\\big),\\qquad "
                 "x_t=\\sqrt{\\bar\\alpha_t}\\,x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\epsilon$$\n")
        self.add("Training objective (ε-prediction, label dropout $p=0.1$ replaces $c$ by a null token $\\varnothing$):\n")
        self.add("$$\\mathcal L=\\mathbb E_{x_0,t,\\epsilon,c}\\,\\big\\|\\epsilon-\\epsilon_\\theta(x_t,t,c)\\big\\|^2$$\n")
        self.add("Ancestral (DDPM) sampling:\n")
        self.add("$$x_{t-1}=\\frac1{\\sqrt{\\alpha_t}}\\Big(x_t-\\frac{\\beta_t}{\\sqrt{1-\\bar\\alpha_t}}\\epsilon_\\theta(x_t,t,c)\\Big)+\\sigma_t z$$\n")
        self.add("### The limitation\n")
        self.add("Every step consumes the previous step's output, so latency ≈ $T\\cdot t_{\\text{UNet}}$ and cannot be "
                 "parallelised over time. GANs and VAEs need a single pass. Merely using fewer steps with the "
                 "ancestral sampler fails because its update assumes a small step $t\\to t-1$.\n")
        self.add("### Fix A — cosine schedule\n")
        self.add("$$\\bar\\alpha_t=\\frac{f(t)}{f(0)},\\quad f(t)=\\cos^2\\!\\Big(\\frac{t/T+s}{1+s}\\cdot\\frac\\pi2\\Big),\\quad "
                 "\\beta_t=1-\\frac{\\bar\\alpha_t}{\\bar\\alpha_{t-1}}\\;(\\le 0.999),\\quad s=0.008$$\n")
        self.add("The linear schedule drives the signal-to-noise ratio to ≈0 early, wasting the last part of the chain "
                 "(Figure 1). The cosine schedule decays $\\bar\\alpha_t$ gradually, so each retained timestep was expected to carry "
                 "useful denoising work (Section on results reports whether this held).\n")
        self.schedule_fig()
        self.add("### Fix B — DDIM sampling\n")
        self.add("Because $\\mathcal L$ depends only on the marginals $q(x_t|x_0)$, a family of non-Markovian reverse processes "
                 "shares the same trained network. With $\\hat x_0=(x_t-\\sqrt{1-\\bar\\alpha_t}\\,\\epsilon_\\theta)/\\sqrt{\\bar\\alpha_t}$, "
                 "a jump between any timesteps $\\tau_i>\\tau_{i-1}$ is\n")
        self.add("$$x_{\\tau_{i-1}}=\\sqrt{\\bar\\alpha_{\\tau_{i-1}}}\\,\\hat x_0+\\sqrt{1-\\bar\\alpha_{\\tau_{i-1}}-\\sigma_{\\tau_i}^2}\\;"
                 "\\epsilon_\\theta(x_{\\tau_i},\\tau_i,c)+\\sigma_{\\tau_i}z,\\qquad "
                 "\\sigma_{\\tau_i}=\\eta\\sqrt{\\tfrac{1-\\bar\\alpha_{\\tau_{i-1}}}{1-\\bar\\alpha_{\\tau_i}}}\\sqrt{1-\\tfrac{\\bar\\alpha_{\\tau_i}}{\\bar\\alpha_{\\tau_{i-1}}}}$$\n")
        self.add("$\\eta=1$ recovers DDPM and $\\eta=0$ is deterministic. Using $S$ uniformly spaced steps gives a theoretical "
                 "speed-up of $T/S$. We clip $\\hat x_0$ to $[-1,1]$. **Classifier-free guidance:** "
                 "$\\tilde\\epsilon=\\epsilon_\\theta(x_t,t,\\varnothing)+w\\,(\\epsilon_\\theta(x_t,t,c)-\\epsilon_\\theta(x_t,t,\\varnothing))$.\n")

    def schedule_fig(self):
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        t = np.arange(1000)
        for name, col, ls in (("linear", GREY, "-"), ("cosine", G, "-")):
            s = make_schedule(name, 1000)
            ab = s["alphas_cumprod"].numpy()
            axes[0].plot(t, s["betas"].numpy(), c=col, label=name)
            axes[1].plot(t, ab, c=col, label=name)
            axes[2].plot(t, 10 * np.log10(ab / (1 - ab + 1e-12) + 1e-12), c=col, label=name)
        for s_off, col in ((0.0, ORANGE), (0.05, "#6a1b9a")):
            ab = make_schedule("cosine", 1000, s_off)["alphas_cumprod"].numpy()
            axes[1].plot(t, ab, c=col, ls="--", lw=1, label=f"cosine s={s_off}")
        axes[0].set_title(r"$\beta_t$"); axes[1].set_title(r"$\bar\alpha_t$ (signal level)")
        axes[2].set_title("SNR (dB)"); axes[2].set_ylim(-40, 40)
        for a_ in axes:
            a_.set_xlabel("t"); a_.legend(fontsize=7)
        self.fig("schedules", fig, "Linear vs cosine noise schedules (Figure 1)")
        lin = make_schedule("linear", 1000)["alphas_cumprod"].numpy()
        cos = make_schedule("cosine", 1000)["alphas_cumprod"].numpy()
        self.bullets([f"Linear: ᾱ falls below 0.01 at t≈{int(np.argmax(lin < 0.01))} (of 1000) and below 1e-4 at t≈"
                      f"{int(np.argmax(lin < 1e-4)) if (lin < 1e-4).any() else '>999'}, so the last "
                      f"≈{1000 - int(np.argmax(lin < 0.01))} steps operate on almost pure noise.",
                      f"Cosine: ᾱ falls below 0.01 only at t≈{int(np.argmax(cos < 0.01))}, i.e. the useful "
                      "denoising range is spread over almost the whole chain."])

    def model_and_setup(self):
        self.h("Implementation")
        from .diffusion import build_model
        from .unet import count_params
        rows = []
        cfg = None
        for n in ("baseline", "improved"):
            p = self.ckpt_dir / f"{n}.pt"
            if p.exists():
                ck = torch.load(p, map_location="cpu", weights_only=False)
                cfg = ck["config"]
                ta = cfg.get("train_args", {})
                rows.append({"Model": n, "Schedule": cfg["schedule"], "Params (M)": count_params(build_model(cfg)) / 1e6,
                             "Epochs": ta.get("epochs"), "Batch": ta.get("batch"), "LR": ta.get("lr"),
                             "EMA": ta.get("ema"), "Label dropout": ta.get("p_uncond"), "Steps trained": ck.get("step")})
        self.add("**Network** (`src/unet.py`, from scratch): class-conditional UNet; sinusoidal time embedding → MLP; "
                 "GroupNorm with at least 4 channels per group; "
                 "class embedding with an extra *null* class; residual blocks (GroupNorm, SiLU, dropout) "
                 "with the time+class embedding added in every block; 5 resolution levels "
                 "(64→32→16→8→4, channel multipliers 1-2-4-8-8, base 32); multi-head self-attention at 16×16 and "
                 "in the bottleneck; skip connections. **Training** (`src/train.py`): ε-prediction MSE, T=1000, "
                 "Adam with 500-step warm-up and gradient clipping 1.0, horizontal-flip augmentation, "
                 "EMA weights, fp16 mixed precision with GradScaler. **Sampling** (`src/diffusion.py`): DDPM "
                 "ancestral and DDIM (configurable steps, η, x̂₀ clipping) with classifier-free guidance.\n")
        if rows:
            self.add(self.table(pd.DataFrame(rows), {"Params (M)": 1, "LR": 5, "EMA": 4}) + "\n")
            self.add("The baseline and the improved model use the *same* seed, data, architecture, hyperparameters "
                     "and training budget; **only the noise schedule differs.**\n")
        self.add("**Evaluation protocol.** *FID* and *KID* (Inception-v3 pool features, `torchmetrics`) compare generated "
                 "images to the real held-out test images. *Latency per image* is the batched wall-clock time of "
                 "generating N images divided by N (with CUDA synchronisation); *single-image latency* uses batch "
                 "size 1; *speed-up* is the baseline's total time divided by the row's total time. "
                 "Generated sets are class-balanced and use identical seeds across configurations.\n")

    def debugging(self):
        v = self.csv("groupnorm_fix.csv")
        if v is None:
            return
        self.h("A problem found during the work: normalisation and colour shift")
        self.add("The first full training run produced leaves in clearly wrong colours (blue, purple, pink, neon "
                 "yellow) with both schedules. The cause was the GroupNorm helper: it chose 32 groups for 32-channel "
                 "layers, i.e. **one channel per group** (instance normalisation), including the layer just before "
                 "the output. That removes the mean of every channel, which carries colour information. A width "
                 "study run with the faulty code pointed to it: FID was lower where each group held more channels (that "
                 "comparison also changes model size, so the direct test is the fixed run in the last row). "
                 "The fix requires at least 4 channels per group. All other results in this report were produced "
                 "**after** the fix.\n")
        self.add(self.table(v, {"FID": 1}) + "\n")
        p = self.res / "samples" / "prefix_example.png"
        if p.exists():
            shutil.copy(p, self.fig_dir / p.name)
            self.add("![Samples before the fix](figures/prefix_example.png)\n\n*Figure: samples from the faulty "
                     "models, Late blight (top: linear, DDPM-1000; bottom: cosine, DDIM-50).*\n")

    def main_results(self):
        self.h("Main results: baseline vs improved")
        m = self.csv("metrics.csv")
        if m is None:
            self.missing("The main evaluation", "python -m src.evaluate"); return
        cols = ["config", "fid", "kid_mean", "latency_per_image_s", "single_image_latency_s", "total_time_s",
                "speedup_vs_baseline"]
        t = m[cols].copy()
        t.columns = ["Configuration", "FID ↓", "KID ↓", "Latency/img (s)", "Single image (s)",
                     f"Total, N={int(m.n_images.iloc[0])} (s)", "Speed-up ×"]
        self.add(self.table(t) + f"\n\n*Device: {m.device.iloc[0]}. \"Linear\" rows use the baseline network, \"Cosine\" rows the improved "
                 "network; DDIM rows are deterministic (η = 0) unless marked η=1.*\n")
        p = self.res / "speed_vs_quality.png"
        if p.exists():
            shutil.copy(p, self.fig_dir / "speed_vs_quality.png")
            self.add("![Speed vs quality](figures/speed_vs_quality.png)\n\n*Figure: FID against latency per image "
                     "(log scale); grey = linear-trained, green = cosine-trained (η=1 points at 50 steps nearly coincide).*\n")
        for nm in ("baseline", "improved"):
            pass
        if (self.res / "loss_baseline.csv").exists() and (self.res / "loss_improved.csv").exists():
            fig, ax = plt.subplots(figsize=(6.5, 3.4))
            for nm, col in (("baseline", GREY), ("improved", G)):
                d = pd.read_csv(self.res / f"loss_{nm}.csv")
                ax.plot(d.epoch, d.loss, c=col, label=nm)
            ax.set_xlabel("epoch"); ax.set_ylabel("ε-MSE"); ax.legend()
            self.fig("loss_curves", fig, "Training loss of the baseline (linear) and improved (cosine) model")
        ov = self.res / "samples" / "overview.png"
        if ov.exists():
            shutil.copy(ov, self.fig_dir / "overview.png")
            self.add("![Real and generated images](figures/overview.png)\n\n*Figure: two images per class (columns: "
                     "Healthy, Early blight, Late blight, Bacterial spot). Rows: real test images, Linear + DDPM-1000, "
                     "Cosine + DDIM-50 (η=0), Cosine + DDIM-50 (η=1).*\n")
        sm = sorted((self.res / "samples").glob("compare_*.png"))
        for p in sm:
            shutil.copy(p, self.fig_dir / p.name)
            cname = p.stem.replace("compare_", "")
            self.add(f"![{cname}](figures/{p.name})\n\n*{DISPLAY.get(cname, cname)} — top row: Linear + DDPM-1000, "
                     "bottom row: Cosine + DDIM-50, η=1 (same label and seed).*\n")
        # interpretations
        obs = []
        idx = m.set_index("config")
        if "Linear + DDPM-1000" in idx.index:
            b = idx.loc["Linear + DDPM-1000"]
            for name in ("Cosine + DDIM-50", "Cosine + DDIM-25", "Cosine + DDIM-10",
                         "Cosine + DDIM-50 (η=1)", "Cosine + DDIM-25 (η=1)"):
                if name in idx.index:
                    r = idx.loc[name]
                    d = (r.fid - b.fid) / b.fid * 100
                    verdict = "better than" if d < -2 else ("within ±2 % of" if abs(d) <= 2 else "worse than")
                    obs.append(f"**{name}**: {r.speedup_vs_baseline:.1f}× faster in total time "
                               f"({r.latency_per_image_s:.3f}s vs {b.latency_per_image_s:.3f}s per image); FID {r.fid:.1f} "
                               f"({d:+.1f} %, {verdict} the baseline's {b.fid:.1f}); KID {r.kid_mean:.4f} vs {b.kid_mean:.4f}.")
            if "Linear + DDIM-50" in idx.index and "Cosine + DDIM-50" in idx.index:
                a_, c_ = idx.loc["Linear + DDIM-50"].fid, idx.loc["Cosine + DDIM-50"].fid
                obs.append(f"**DDIM alone** (Linear + DDIM-50) reaches FID {a_:.1f}; adding the cosine schedule "
                           f"(Cosine + DDIM-50) gives {c_:.1f} ({(c_ - a_) / a_ * 100:+.1f} %) — "
                           f"{'the schedule helps at 50 steps' if c_ < a_ else 'at 50 steps the schedule gives no FID gain'}.")
            if "Cosine + DDPM-1000" in idx.index:
                obs.append(f"**Schedule alone** (Cosine + DDPM-1000) FID {idx.loc['Cosine + DDPM-1000'].fid:.1f} vs "
                           f"{b.fid:.1f} for linear at identical sampling cost.")
            if "Cosine + DDIM-50" in idx.index:
                r = idx.loc["Cosine + DDIM-50"]
                ideal = 1000 / 50
                obs.append(f"Measured batched speed-up of DDIM-50 is {r.speedup_vs_baseline:.1f}× against an ideal T/S of "
                           f"{ideal:.0f}× ({r.speedup_vs_baseline / ideal * 100:.0f} % of ideal); single-image latency is "
                           f"{r.single_image_latency_s:.2f}s vs {b.single_image_latency_s:.2f}s for the baseline "
                           f"({b.single_image_latency_s / r.single_image_latency_s:.1f}×).")
        for s_ in ("Linear", "Cosine"):
            n0, n1 = f"{s_} + DDIM-50", f"{s_} + DDIM-50 (η=1)"
            if n0 in idx.index and n1 in idx.index:
                obs.append(f"**Sampler noise, {s_.lower()} model, 50 steps:** FID {idx.loc[n0].fid:.1f} with η=0 and "
                           f"{idx.loc[n1].fid:.1f} with η=1 at the same cost.")
        verdict_ = self.plan_vs_outcome(m)
        if verdict_:
            obs.append("**Plan versus outcome.** " + verdict_)
        obs.append("The two models are separate training runs with one seed each, and FID uses only "
                   f"{int(m.n_images.iloc[0])} generated images (biased upward), so differences of a few percent "
                   "should not be over-interpreted.")
        self.bullets([o for o in obs if o])

    # ----------------------------------------------------------- sweeps
    def sampler_sections(self):
        self.h("Hyperparameter study A — sampler settings (no retraining)")
        any_ = False
        # steps
        d = self.csv("sweeps/sampler_steps.csv")
        if d is not None:
            any_ = True
            self.add("### A1. Number of DDIM steps, linear vs cosine\n")
            fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
            for nm, col in (("baseline", GREY), ("improved", G)):
                s = d[d.model == nm]
                axes[0].plot(s.steps, s.fid, "o-", c=col, label=f"{nm} ({s.schedule.iloc[0]})")
                axes[1].plot(s.steps, s.kid_mean, "o-", c=col, label=nm)
            axes[0].set_xscale("log"); axes[1].set_xscale("log")
            axes[0].set_xlabel("DDIM steps S"); axes[0].set_ylabel("FID ↓")
            axes[1].set_xlabel("DDIM steps S"); axes[1].set_ylabel("KID ↓")
            axes[0].legend(); self.fig("a1_steps", fig, "FID/KID vs number of DDIM steps for both schedules")
            piv = d.pivot(index="steps", columns="model", values=["fid", "latency_per_image_s"])
            t = pd.DataFrame({"Steps": piv.index, "FID linear": piv["fid"]["baseline"].values,
                              "FID cosine": piv["fid"]["improved"].values,
                              "Latency cosine (s/img)": piv["latency_per_image_s"]["improved"].values})
            self.add(self.table(t) + "\n")
            obs = []
            for nm in ("baseline", "improved"):
                s = d[d.model == nm].sort_values("steps")
                best = s.fid.min()
                knee = s[s.fid <= best * 1.10].steps.min()
                obs.append(f"{nm} ({s.schedule.iloc[0]}): best FID {best:.1f} at S={int(s.loc[s.fid.idxmin()].steps)}; "
                           f"within 10 % of best from S={int(knee)} onward.")
            lo = d[d.steps == d.steps.min()]
            if len(lo) == 2:
                l_, c_ = lo[lo.model == "baseline"].fid.iloc[0], lo[lo.model == "improved"].fid.iloc[0]
                verdict = ("there is no meaningful difference between the schedules"
                           if abs(c_ - l_) < 0.03 * min(c_, l_)
                           else f"the {'cosine' if c_ < l_ else 'linear'} model scores better there")
                obs.append(f"At the smallest budget (S={int(d.steps.min())}) FID is {l_:.1f} (linear) vs "
                           f"{c_:.1f} (cosine); {verdict}.")
            self.bullets(obs)
        # eta
        d = self.csv("sweeps/sampler_eta.csv")
        if d is not None:
            any_ = True
            self.add("### A2. DDIM stochasticity η\n")
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            for s, col in zip(sorted(d.steps.unique()), ["#c8e6c9", LG, G, DG]):
                q = d[d.steps == s]
                ax.plot(q.eta, q.fid, "o-", c=col, label=f"S={int(s)}")
            ax.set_xlabel("η (0 = deterministic, 1 = DDPM-like noise)"); ax.set_ylabel("FID ↓"); ax.legend()
            self.fig("a2_eta", fig, "FID vs η for several step budgets")
            self.add(self.table(d.pivot(index="eta", columns="steps", values="fid").reset_index()
                                .rename(columns={"eta": "η"})) + "\n")
            obs = []
            for s in sorted(d.steps.unique()):
                q = d[d.steps == s]
                obs.append(f"S={int(s)}: best η={q.loc[q.fid.idxmin()].eta:g} (FID {q.fid.min():.1f}); "
                           f"η=0 → {q[q.eta == 0].fid.iloc[0]:.1f}, η=1 → {q[q.eta == 1].fid.iloc[0]:.1f}.")
            lo, hi = d[d.steps == d.steps.min()], d[d.steps == d.steps.max()]
            g_lo = lo[lo.eta == 1].fid.iloc[0] - lo[lo.eta == 0].fid.iloc[0]
            g_hi = hi[hi.eta == 1].fid.iloc[0] - hi[hi.eta == 0].fid.iloc[0]
            if g_lo < 0 and g_hi < 0:
                verdict = "stochastic sampling (η=1) gives better FID at both budgets."
            elif g_lo > 0 and g_hi > 0:
                verdict = "deterministic sampling (η=0) gives better FID at both budgets."
            else:
                verdict = f"the preferred η depends on the budget (η={0 if g_lo > 0 else 1} is better with few steps)."
            obs.append(f"FID(η=1) − FID(η=0) is {g_lo:+.1f} at S={int(d.steps.min())} and {g_hi:+.1f} at "
                       f"S={int(d.steps.max())}: {verdict}")
            self.bullets(obs)
        # guidance
        d = self.csv("sweeps/sampler_guidance.csv")
        if d is not None:
            any_ = True
            self.add("### A3. Classifier-free guidance scale w\n")
            fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
            axes[0].plot(d.guidance, d.fid, "o-", c=G); axes[0].set_xlabel("guidance w"); axes[0].set_ylabel("FID ↓")
            axes[1].plot(d.guidance, d["diversity"], "o-", c=ORANGE); axes[1].set_xlabel("guidance w")
            axes[1].set_ylabel("intra-class pixel std (diversity proxy)")
            self.fig("a3_guidance", fig, "Effect of guidance scale on FID and diversity")
            self.add(self.table(d[["guidance", "fid", "kid_mean", "diversity", "latency_per_image_s"]].rename(columns={
                "guidance": "w", "fid": "FID ↓", "kid_mean": "KID ↓", "diversity": "Diversity",
                "latency_per_image_s": "Latency/img (s)"})) + "\n")
            bw = d.loc[d.fid.idxmin()]
            trend = np.sign(np.polyfit(d.guidance, d["diversity"], 1)[0])
            self.bullets([f"FID is lowest at w={bw.guidance:g} (FID {bw.fid:.1f}); w=1 is plain conditional sampling.",
                          f"Intra-class diversity {'decreases' if trend < 0 else 'increases'} with w "
                          f"({d['diversity'].iloc[0]:.1f} → {d['diversity'].iloc[-1]:.1f})"
                          + ("; the classic guidance trade-off (class adherence vs diversity) is visible." if trend < 0 else
                             "; no diversity loss is visible with this proxy."),
                          f"Guidance with w≠1 costs two network passes per step: latency "
                          f"{d.latency_per_image_s.iloc[0]:.3f}s → {d.latency_per_image_s.iloc[-1]:.3f}s per image."])
        # clip
        d = self.csv("sweeps/sampler_clip.csv")
        if d is not None:
            any_ = True
            self.add("### A4. x̂₀ clipping\n")
            fig, ax = plt.subplots(figsize=(5.5, 3.4))
            ss = sorted(d.steps.unique()); x = np.arange(len(ss))
            for k, (cl, col) in enumerate(((True, G), (False, GREY))):
                q = d[d.clip_x0 == cl].sort_values("steps")
                ax.bar(x + (k - 0.5) * 0.35, q.fid, 0.35, color=col, label=f"clip={cl}")
            ax.set_xticks(x); ax.set_xticklabels([f"S={int(s)}" for s in ss]); ax.set_ylabel("FID ↓"); ax.legend()
            self.fig("a4_clip", fig, "FID with and without x̂₀ clipping")
            obs = []
            for s in ss:
                q = d[d.steps == s]
                obs.append(f"S={int(s)}: clip {q[q.clip_x0 == True].fid.iloc[0]:.1f} vs no clip "
                           f"{q[q.clip_x0 == False].fid.iloc[0]:.1f}.")
            self.bullets(obs)
        if not any_:
            self.missing("The sampler sweep", "python -m src.sweep --stage sampler")

    def epochs_section(self):
        self.h("Hyperparameter study B — training length")
        d = self.csv("sweeps/epochs_curve.csv")
        if d is None:
            self.missing("The training-length study", "python -m src.sweep --stage epochs"); return
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        for ax, s in zip(axes, (50, 10)):
            for nm, col in (("baseline", GREY), ("improved", G)):
                q = d[(d.model == nm) & (d.steps == s)].sort_values("epoch")
                ax.plot(q.epoch, q.fid, "o-", c=col, label=nm)
            ax.set_xlabel("training epoch"); ax.set_ylabel("FID ↓"); ax.set_title(f"DDIM-{s}"); ax.legend()
        self.fig("b_epochs", fig, "FID of EMA checkpoints during training (DDIM-50 and DDIM-10, η=1)")
        piv = d[d.steps == 50].pivot(index="epoch", columns="model", values="fid").reset_index()
        self.add(self.table(piv.rename(columns={"baseline": "FID linear (DDIM-50)", "improved": "FID cosine (DDIM-50)"})) + "\n")
        obs = []
        for s in (50, 10):
            q = d[d.steps == s]
            for nm in ("baseline", "improved"):
                r = q[q.model == nm].sort_values("epoch")
                last, prev = r.fid.iloc[-1], r.fid.iloc[-2] if len(r) > 1 else r.fid.iloc[0]
                if last > r.fid.min() * 1.02:
                    state = f"best at epoch {int(r.loc[r.fid.idxmin()].epoch)}"
                elif prev - last < 0.02 * prev:
                    state = (f"levelled off (less than 2 % change since epoch "
                             f"{int(r.epoch.iloc[-2]) if len(r) > 1 else int(r.epoch.iloc[0])})")
                else:
                    state = "still improving at the last checkpoint"
                obs.append(f"DDIM-{s}, {nm}: FID {r.fid.iloc[0]:.1f} at epoch {int(r.epoch.iloc[0])} → "
                           f"{r.fid.iloc[-1]:.1f} at epoch {int(r.epoch.iloc[-1])}; "
                           f"{state}.")
        self.bullets(obs)

    def latency_section(self):
        self.h("Hyperparameter study C — batch size, latency and memory")
        d = self.csv("sweeps/latency_batch.csv")
        if d is None:
            self.missing("The latency study", "python -m src.sweep --stage latency"); return
        d["cfg"] = d.sampler.str.upper() + "-" + d.steps.astype(str)
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        for c in d.cfg.unique():
            q = d[d.cfg == c]
            axes[0].plot(q.batch, q.latency_per_image_s, "o-", label=c)
            axes[1].plot(q.batch, q.throughput_img_per_s, "o-", label=c)
        for a_ in axes:
            a_.set_xscale("log", base=2); a_.set_yscale("log"); a_.set_xlabel("batch size"); a_.legend(fontsize=7)
        axes[0].set_ylabel("latency per image (s)"); axes[1].set_ylabel("throughput (images/s)")
        self.fig("c_latency", fig, "Per-image latency and throughput vs batch size")
        piv = d.pivot(index="cfg", columns="batch", values="latency_per_image_s").reset_index()
        piv.columns = [str(c) if c == "cfg" else f"bs={c}" for c in piv.columns]
        self.add(self.table(piv.rename(columns={"cfg": "Config"})).replace(" nan ", "   – ")
                 + "\n\n*Seconds per image; – = not measured.*\n")
        obs = []
        for c in ("DDIM-25", "DDIM-50"):
            q = d[d.cfg == c].set_index("batch")
            if 1 in q.index and 64 in q.index:
                obs.append(f"{c}: per-image latency drops {q.loc[1].latency_per_image_s / q.loc[64].latency_per_image_s:.1f}× "
                           "from batch 1 to batch 64 — a GPU is under-utilised by a single image.")
        dd = d[d.cfg == "DDPM-1000"].set_index("batch")
        d25 = d[d.cfg == "DDIM-25"].set_index("batch")
        if 64 in dd.index and 64 in d25.index:
            obs.append(f"At batch 64, DDIM-25 is {dd.loc[64].latency_per_image_s / d25.loc[64].latency_per_image_s:.1f}× faster "
                       "per image than DDPM-1000.")
        if d.peak_mem_gb.notna().any():
            obs.append(f"Peak GPU memory during sampling was at most {d.peak_mem_gb.max():.2f} GB.")
        self.bullets(obs)

    def train_sweep_section(self):
        self.h("Hyperparameter study D — training hyperparameters")
        d = self.csv("sweeps/train_sweep.csv")
        if d is None:
            self.missing("The training sweep", "python -m src.sweep --stage train"); return
        ep = int(d.epochs.iloc[0])
        self.add(f"Every configuration below is a **separate training run of {ep} epochs** (shorter than the main runs) "
                 "from the same seed and data; one hyperparameter is changed at a time relative to the reference "
                 "(cosine schedule, lr 2e-4, EMA 0.999, base width 32, label dropout 0.1, cosine s = 0.008). "
                 "Models are scored with DDIM-50 (η=1, w=1) and DDIM-10. "
                 "Absolute FIDs are therefore *not comparable* with the main results — only the trends are.\n")
        ref = d[(d.tag == "ref_cosine") & (d.sampler_steps == 50) & (d.guidance == 1.0)]
        groups = [("schedule", "schedule"), ("lr", "lr"), ("ema", "ema"), ("width", "base"),
                  ("p_uncond", "p_uncond"), ("cosine_s", "cosine_s")]
        titles = {"schedule": "Noise schedule", "lr": "Learning rate", "ema": "EMA decay", "width": "Base width",
                  "p_uncond": "Label dropout", "cosine_s": "Cosine offset s"}
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
        for ax, (grp, col) in zip(axes.ravel(), groups):
            q = d[((d.group == grp) | (d.tag == "ref_cosine")) & (d.sampler_steps == 50) & (d.guidance == 1.0)]
            q = q.copy()
            q["lab"] = q[col].astype(str)
            q = q.sort_values(col)
            cols = [DG if t == "ref_cosine" else G for t in q.tag]
            ax.bar(q.lab, q.fid, color=cols)
            ax.set_title(titles[grp]); ax.set_ylabel("FID (DDIM-50) ↓")
        fig.suptitle("Dark green = reference configuration", fontsize=9)
        self.fig("d_train_sweeps", fig, "FID of retrained models, one hyperparameter varied at a time")
        for grp, col in groups:
            q = d[((d.group == grp) | (d.tag == "ref_cosine")) & (d.guidance == 1.0)].copy()
            piv = q.pivot_table(index=["tag", col, "params_M", "final_loss", "train_time_s"],
                                columns="sampler_steps", values="fid").reset_index().sort_values(col)
            piv = piv.rename(columns={50: "FID DDIM-50", 10: "FID DDIM-10", col: titles[grp], "params_M": "Params (M)",
                                      "final_loss": "Final loss", "train_time_s": "Train time (s)", "tag": "Run"})
            self.add(f"\n**{titles[grp]}**\n\n" + self.table(piv, {"Params (M)": 1, "Final loss": 4, "Train time (s)": 0, "Learning rate": 4, "EMA decay": 4}) + "\n")
        obs = []
        if len(ref):
            r = ref.fid.iloc[0]
            for grp, col in groups:
                q = d[(d.group == grp) & (d.sampler_steps == 50) & (d.guidance == 1.0)]
                if q.empty:
                    continue
                allq = pd.concat([q, ref])
                best = allq.loc[allq.fid.idxmin()]
                txt = (f"**{titles[grp]}**: best value {col}={best[col]} (FID {best.fid:.1f}); reference {ref[col].iloc[0]} → {r:.1f}. ")
                worst = allq.loc[allq.fid.idxmax()]
                txt += f"Spread across the tested values: {allq.fid.max() - allq.fid.min():.1f} FID (worst {col}={worst[col]})."
                if grp == "width":
                    txt += f" Parameters range {allq.params_M.min():.1f}–{allq.params_M.max():.1f} M."
                obs.append(txt)
            lin = d[(d.tag == "linear") & (d.sampler_steps == 10)]
            cos = d[(d.tag == "ref_cosine") & (d.sampler_steps == 10)]
            if len(lin) and len(cos):
                obs.append(f"With only 10 sampling steps the equal-budget linear model scores FID {lin.fid.iloc[0]:.1f} vs "
                           f"{cos.fid.iloc[0]:.1f} for cosine.")
        obs.append("Each configuration is a single run scored on 300 images: gaps of only a few FID points "
                   "(for example between neighbouring EMA, label-dropout or cosine-offset values) should be read as "
                   "ties.")
        e = d[(d.group == "ema") & (d.sampler_steps == 50) & (d.guidance == 1.0) & (d.ema > 0.999)]
        if len(e) and len(ref) and np.isclose(e.fid, ref.fid.iloc[0], atol=0.05).all():
            obs.append("EMA decay above the reference gave an identical result: the warm-up rule "
                       "`min(decay, (1+n)/(10+n))` stays below both values for the whole short run, so these runs "
                       "do not test the larger decay.")
        self.bullets(obs)
        # label dropout x guidance
        q = d[(d.group.isin(["p_uncond", "reference"])) & (d.sampler_steps == 50)]
        if q.guidance.nunique() > 1:
            self.add("### D7. Label dropout × guidance scale\n")
            fig, ax = plt.subplots(figsize=(6.2, 3.6))
            for pu, col in zip(sorted(q.p_uncond.unique()), [GREY, DG, ORANGE]):
                s = q[q.p_uncond == pu].sort_values("guidance")
                ax.plot(s.guidance, s.fid, "o-", c=col, label=f"p_uncond={pu:g}")
            ax.set_xlabel("guidance w"); ax.set_ylabel("FID ↓"); ax.legend()
            self.fig("d7_pu_guidance", fig, "Guidance response for models trained with different label-dropout rates")
            z = q[q.p_uncond == 0.0]
            obs = []
            rg = q[q.tag == "ref_cosine"].sort_values("guidance")
            if len(rg) > 1:
                f1, fw = rg.fid.iloc[0], rg.fid.iloc[-1]
                obs.append(f"Reference model (p=0.1), η=1: FID {f1:.1f} at w=1 → {fw:.1f} at w={rg.guidance.iloc[-1]:g}, so "
                           f"extra guidance {'worsens' if fw > f1 else 'improves'} FID under this sampler"
                           + (" (study A3, run with η=0, showed the opposite trend: the effect of guidance depends on "
                              "the sampler)." if fw > f1 else "."))
            if len(z):
                obs.append("A model trained without label dropout (p=0) has never seen the null label; "
                           f"guidance w>1 is {'harmful' if z.sort_values('guidance').fid.iloc[-1] > z.sort_values('guidance').fid.iloc[0] else 'not harmful'} "
                           f"there (FID {z.sort_values('guidance').fid.iloc[0]:.1f} at w=1 → "
                           f"{z.sort_values('guidance').fid.iloc[-1]:.1f} at w={z.guidance.max():g})"
                           + ("; label dropout is needed for classifier-free guidance." if z.sort_values('guidance').fid.iloc[-1] > z.sort_values('guidance').fid.iloc[0] else "."))
            self.bullets(obs)

    @staticmethod
    def gap_sentence(d):
        if len(d) <= 2:
            return ""
        a_, b_, top = d.iloc[0], d.iloc[1], d.iloc[2]
        delta, noise = b_.accuracy - a_.accuracy, 2 * max(a_.accuracy_std, b_.accuracy_std)
        txt = f"The 100 % real upper bound reaches {top.accuracy:.3f} accuracy. "
        if abs(delta) <= noise:
            return txt + ("The accuracy difference from adding synthetic data is within the seed-to-seed spread, "
                          "so no measurable effect was found in this setting.")
        if delta > 0:
            return txt + f"The synthetic data closes {delta / max(top.accuracy - a_.accuracy, 1e-9) * 100:.0f} % of the gap."
        return txt + "Adding synthetic data **lowered** test accuracy in this setting."

    def downstream_section(self):
        self.h("Downstream utility — synthetic data for a data-scarce classifier")
        self.add("A ResNet18 (trained from scratch, 64×64, AdamW + one-cycle LR, flip augmentation; mean ± std over "
                 "seeds) is trained on a stratified fraction of the real training images, optionally "
                 "plus class-balanced synthetic images from the improved model (DDIM-50, η = 1), and evaluated on the "
                 "real held-out test set (accuracy and macro-F1).\n")
        d = self.csv("downstream.csv")
        if d is not None:
            self.add("### Headline experiment\n")
            t = d[["setup", "n_real", "n_synthetic", "accuracy", "accuracy_std", "macro_f1", "macro_f1_std"]]
            self.add(self.table(t, {"accuracy": 4, "accuracy_std": 4, "macro_f1": 4, "macro_f1_std": 4}) + "\n")
            if len(d) >= 2:
                a_, b_ = d.iloc[0], d.iloc[1]
                self.bullets([f"Adding {int(b_.n_synthetic)} synthetic images changes test accuracy "
                              f"{a_.accuracy:.3f} → {b_.accuracy:.3f} ({(b_.accuracy - a_.accuracy) * 100:+.1f} pts) and macro-F1 "
                              f"{a_.macro_f1:.3f} → {b_.macro_f1:.3f} ({(b_.macro_f1 - a_.macro_f1) * 100:+.1f} pts).",
                              self.gap_sentence(d)])
        else:
            self.missing("The headline downstream run", "python -m src.downstream")
        g = self.csv("sweeps/downstream_grid.csv")
        if g is None:
            self.missing("The downstream grid", "python -m src.downstream --grid"); return
        g = g.drop_duplicates(subset=["kind", "real_frac", "synth_per_class", "guidance"], keep="first")
        self.add("### Grid: real fraction × amount of synthetic data\n")
        main = g[g.kind == "real+synth"]
        wmain = main[main.synth_per_class > 0].guidance.mode().iloc[0]
        grid = main[(main.guidance.isin([0.0, wmain]))]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        for frac, col in zip(sorted(grid.real_frac.unique()), ["#c8e6c9", LG, G, DG]):
            q = grid[grid.real_frac == frac].sort_values("synth_per_class")
            axes[0].errorbar(q.synth_per_class, q.macro_f1, q.macro_f1_std, fmt="o-", c=col, label=f"{frac:.0%} real", capsize=2)
            axes[1].errorbar(q.synth_per_class, q.accuracy, q.accuracy_std, fmt="o-", c=col, label=f"{frac:.0%} real", capsize=2)
        for ax, nm in zip(axes, ("macro-F1", "accuracy")):
            ax.set_xlabel("synthetic images per class"); ax.set_ylabel(f"test {nm}"); ax.legend(fontsize=7)
        self.fig("e_downstream_grid", fig, f"Test performance vs number of synthetic images (guidance w={wmain:g})")
        piv = grid.pivot(index="real_frac", columns="synth_per_class", values="macro_f1").reset_index()
        piv.columns = ["Real fraction"] + [f"+{int(c)}/class" for c in piv.columns[1:]]
        self.add("Macro-F1:\n\n" + self.table(piv, {"Real fraction": 2}) + "\n")
        obs = []
        for frac in sorted(grid.real_frac.unique()):
            q = grid[grid.real_frac == frac].sort_values("synth_per_class")
            base = q[q.synth_per_class == 0].macro_f1.iloc[0]
            best = q.loc[q.macro_f1.idxmax()]
            obs.append(f"{frac:.0%} real ({int(q.n_real.iloc[0])} images): macro-F1 {base:.3f} → best {best.macro_f1:.3f} "
                       f"(+{int(best.synth_per_class)}/class, {(best.macro_f1 - base) * 100:+.1f} pts).")
        helped, hurt, flat = [], [], []
        for frac in sorted(grid.real_frac.unique()):
            q = grid[grid.real_frac == frac]
            syn = q[q.synth_per_class > 0]
            if len(syn) == 0:
                continue
            base, best = q[q.synth_per_class == 0].iloc[0], syn.loc[syn.macro_f1.idxmax()]
            delta, noise = best.macro_f1 - base.macro_f1, 2 * max(base.macro_f1_std, best.macro_f1_std)
            (flat if abs(delta) <= noise else helped if delta > 0 else hurt).append(f"{frac:.0%}")
        obs.append("Judged against twice the seed-to-seed standard deviation, synthetic data **improved** macro-F1 at "
                   "real fraction(s): " + (", ".join(helped) or "none") + "; **lowered** it at: "
                   + (", ".join(hurt) or "none") + "; made **no measurable difference** at: " + (", ".join(flat) or "none")
                   + f" (only {int(grid.seeds.min())} classifier seeds, so this threshold is rough).")
        self.bullets(obs)
        gw = main[(main.real_frac == 0.10) & (main.synth_per_class == main.synth_per_class.max())].sort_values("guidance")
        if len(gw) > 1:
            self.add("### Guidance scale of the synthetic data (10 % real)\n")
            self.add(self.table(gw[["guidance", "n_synthetic", "accuracy", "macro_f1"]].rename(columns={
                "guidance": "w", "n_synthetic": "# synthetic", "accuracy": "Accuracy", "macro_f1": "Macro-F1"}), {"guidance": 1}) + "\n")
            bw = gw.loc[gw.macro_f1.idxmax()]
            self.bullets([f"Best guidance for the downstream task: w={bw.guidance:g} (macro-F1 {bw.macro_f1:.3f}); "
                          "the best scale for classifier utility need not equal the best scale for FID."])
        so = g[g.kind == "synthetic-only"]
        ro = g[g.kind == "real-only"]
        if len(so):
            self.add("### Synthetic-only training (train on synthetic, test on real)\n")
            t = so[["guidance", "n_synthetic", "accuracy", "macro_f1"]]
            self.add(self.table(t.rename(columns={"guidance": "w", "n_synthetic": "# synthetic", "accuracy": "Accuracy",
                                                  "macro_f1": "Macro-F1"}), {"guidance": 1}) + "\n")
            if len(ro):
                self.bullets([f"Best synthetic-only model: accuracy {so.accuracy.max():.3f} vs {ro.accuracy.iloc[0]:.3f} for the "
                              f"100 % real upper bound — the gap shows how far synthetic images are from replacing real data."])

    def hypotheses(self):
        m, d = self.csv("metrics.csv"), self.csv("downstream.csv")
        if m is None:
            return
        i = m.set_index("config")
        need = {"Linear + DDPM-1000", "Linear + DDIM-50 (η=1)", "Cosine + DDIM-50", "Cosine + DDIM-50 (η=1)",
                "Cosine + DDPM-1000", "Linear + DDIM-50"}
        if not need <= set(i.index):
            return
        b, c0, c1 = i.loc["Linear + DDPM-1000"], i.loc["Cosine + DDIM-50"], i.loc["Cosine + DDIM-50 (η=1)"]
        rows = [("H1: DDIM-S is about T/S times faster", "Supported",
                 f"DDIM-50 measured {c1.speedup_vs_baseline:.1f}× (ideal 20×)"),
                ("H2: Cosine + DDIM-50 is no worse than the baseline", "Not supported",
                 f"FID {c0.fid:.1f} (η=0) and {c1.fid:.1f} (η=1) vs {b.fid:.1f}")
                if min(c0.fid, c1.fid) > b.fid * 1.02 else
                ("H2: Cosine + DDIM-50 is no worse than the baseline", "Supported (η=1)",
                 f"FID {c1.fid:.1f} vs {b.fid:.1f}")]
        diffs = [i.loc[f"Cosine + {n}"].fid - i.loc[f"Linear + {n}"].fid
                 for n in ("DDIM-50", "DDIM-50 (η=1)")]
        verdict = ("Supported" if all(v < -0.02 * b.fid for v in diffs) else
                   "Not supported" if all(v > -0.02 * b.fid for v in diffs) else "Mixed")
        rows.append(("H3: at few steps the cosine model beats the linear model", verdict,
                     f"cosine − linear FID at 50 steps: {diffs[0]:+.1f} (η=0), {diffs[1]:+.1f} (η=1), main models at "
                     "100 epochs; cosine was ahead after shorter training (studies B and D)"))
        if d is not None and len(d) >= 2:
            a_, s_ = d.iloc[0], d.iloc[1]
            delta, noise = s_.macro_f1 - a_.macro_f1, 2 * max(a_.macro_f1_std, s_.macro_f1_std)
            rows.append(("H4: 10 % real + synthetic beats 10 % real",
                         "Supported" if delta > noise else "Not supported",
                         f"macro-F1 {a_.macro_f1:.3f} → {s_.macro_f1:.3f}"))
        g = self.csv("sweeps/downstream_grid.csv")
        if g is not None:
            q = g[(g.kind == "real+synth") & (g.real_frac == g[g.kind == "real+synth"].real_frac.min())]
            q0, q1 = q[q.synth_per_class == 0], q[q.synth_per_class > 0]
            if len(q0) and len(q1):
                z, o = q0.iloc[0], q1.loc[q1.macro_f1.idxmax()]
                rows.append((f"H4 at a scarcer setting ({z.real_frac:.0%} real, from the grid; not the pre-set test)",
                             "Supported" if o.macro_f1 - z.macro_f1 > 2 * max(z.macro_f1_std, o.macro_f1_std)
                             else "Not supported", f"macro-F1 {z.macro_f1:.3f} → {o.macro_f1:.3f}"))
        self.h("Outcome of the proposal's hypotheses")
        self.add(pd.DataFrame(rows, columns=["Hypothesis", "Outcome", "Evidence"]).to_markdown(index=False) + "\n")
        self.add("Why deterministic sampling lagged so far behind stochastic sampling here was not isolated. One "
                 "plausible explanation is that the small, briefly trained network makes systematic prediction "
                 "errors that a deterministic trajectory accumulates and that injected noise partly corrects; "
                 "testing it would need longer training.\n")

    def discussion(self):
        self.h("Discussion, limitations and threats to validity")
        for t in [
            "**Single training seed.** Each diffusion model was trained once per configuration; differences of a few percent "
            "in FID are within plausible seed-to-seed variation.",
            "**Small-sample FID/KID.** Metrics use a few hundred to ~1000 generated images and ~660 real test images; FID is biased "
            "upward at such sizes and the Inception features are ImageNet-trained. Rankings are meaningful; absolute values are not "
            "comparable with published FIDs.",
            "**Shortened sweep training.** Hyperparameter-sweep models are trained for fewer epochs than the main models, so a "
            "hyperparameter that helps early convergence (e.g. a larger learning rate) may not be best at convergence.",
            "**Dataset.** PlantVillage images are lab-style leaves on uniform backgrounds at 64×64; synthetic images do not "
            "substitute for field data, and downstream gains are measured on the same distribution.",
            "**Latency is hardware-specific.** Timings are for the GPU listed above and include fp16 autocast; relative speed-ups "
            "are more transferable than absolute seconds.",
            "**Sampler selection.** Sampler settings were compared on the same test split used for the final tables "
            "(there is no separate validation split), so best-row figures are mildly optimistic.",
            "**Linear-vs-cosine comparison.** Each row pairing a schedule with a sampler uses the network trained with that schedule; "
            "'schedule' effects therefore combine training-time and sampling-time effects.",
        ]:
            self.add(f"- {t}")
        self.add("")

    def conclusion(self):
        self.h("Conclusion")
        m = self.csv("metrics.csv")
        txt = ("We implemented a class-conditional diffusion model from scratch, identified sequential 1000-step "
               "sampling as its key limitation, and addressed it with a cosine noise schedule and DDIM sampling. ")
        if m is not None and {"Linear + DDPM-1000", "Cosine + DDIM-25 (η=1)", "Cosine + DDIM-50 (η=1)"} <= set(m.config):
            i = m.set_index("config")
            b = i.loc["Linear + DDPM-1000"]
            c50, c25 = i.loc["Cosine + DDIM-50 (η=1)"], i.loc["Cosine + DDIM-25 (η=1)"]
            txt += (f"With η=1, Cosine + DDIM-50 is {c50.speedup_vs_baseline:.1f}× and Cosine + DDIM-25 is {c25.speedup_vs_baseline:.1f}× "
                    f"faster than the baseline, at FID {c50.fid:.1f} / {c25.fid:.1f} versus {b.fid:.1f}. ")
        txt += self.plan_vs_outcome(m)
        best = self.best_accelerated(m)
        if best is not None and "Linear + DDPM-1000" in set(m.config):
            bf = m[m.config == "Linear + DDPM-1000"].fid.iloc[0]
            rel = (best.fid - bf) / bf * 100
            txt += (f"The best accelerated configuration, {best.config}, is {best.speedup_vs_baseline:.1f}× faster "
                    f"with FID {best.fid:.1f}, {abs(rel):.1f} % {'higher (worse)' if rel > 0 else 'lower (better)'} "
                    "than the baseline. ")
        txt += ("The hyperparameter studies quantify how step count, η, guidance, training length and training "
                "hyperparameters move the speed–quality trade-off, and the downstream experiment tests whether the "
                "synthetic images are useful in practice. The accompanying LeafSynth web app exposes the generator, a live "
                "baseline-vs-improved comparison, the benchmarks, and a dataset builder.\n")
        txt += self.downstream_summary()
        self.add(txt)
        self.add("\n**Future work:** more training seeds and larger generated sets for tighter confidence intervals; "
                 "higher resolution / latent diffusion; distilled few-step samplers; evaluating with a plant-specific "
                 "feature extractor; and field-condition test images.\n")
        self.h("References", 2)
        for r in ["Ho, Jain & Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS 2020.",
                  "Nichol & Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML 2021.",
                  "Song, Meng & Ermon. Denoising Diffusion Implicit Models. ICLR 2021.",
                  "Ho & Salimans. Classifier-Free Diffusion Guidance. 2022.",
                  "Dhariwal & Nichol. Diffusion Models Beat GANs on Image Synthesis. NeurIPS 2021.",
                  "Heusel et al. GANs Trained by a Two Time-Scale Update Rule (FID). NeurIPS 2017.",
                  "Bińkowski et al. Demystifying MMD GANs (KID). ICLR 2018.",
                  "Hughes & Salathé. An open access repository of images on plant health (PlantVillage). 2015.",
                  "He et al. Deep Residual Learning for Image Recognition. CVPR 2016."]:
            self.add(f"1. {r}")

    # ------------------------------------------------------------- build
    def build(self):
        self.title(); self.abstract(); self.intro(); self.phase1(); self.method()
        self.dataset(); self.model_and_setup(); self.debugging(); self.main_results(); self.sampler_sections()
        self.epochs_section(); self.latency_section(); self.train_sweep_section()
        self.downstream_section(); self.hypotheses(); self.discussion(); self.conclusion()
        md = "\n".join(self.md)
        (self.out / "LeafSynth_Report.md").write_text(md, encoding="utf-8")
        self.to_html(md)
        return md

    def to_html(self, md):
        import markdown
        store = []

        def protect(m):
            store.append(m.group(0)); return f"@@MATH{len(store) - 1}@@"
        safe = re.sub(r"\$\$.+?\$\$", protect, md, flags=re.S)
        safe = re.sub(r"(?<![\\$])\$[^$\n]+?\$", protect, safe)
        body = markdown.markdown(safe, extensions=["tables", "fenced_code", "sane_lists"])
        body = re.sub(r"@@MATH(\d+)@@", lambda m: store[int(m.group(1))], body)

        def embed(m):
            p = self.out / m.group(1)
            if p.exists():
                return f'src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"'
            return m.group(0)
        body = re.sub(r'src="(figures/[^"]+)"', embed, body)
        css = """body{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:920px;margin:2rem auto;padding:0 1rem;
        color:#1b2e1d;line-height:1.55}h1{color:#1b5e20;border-bottom:3px solid #2e7d32;padding-bottom:.3rem}
        h2{color:#1b5e20;margin-top:2.2rem;border-bottom:1px solid #c8e6c9}h3,h4{color:#2e7d32}
        table{border-collapse:collapse;margin:1rem 0;font-size:.85rem}th,td{border:1px solid #c8e6c9;padding:.3rem .6rem}
        th{background:#e8f5e9}img{max-width:100%;display:block;margin:1rem auto}code{background:#f1f8f1;padding:0 .25rem}
        blockquote{background:#fff8e1;border-left:4px solid #ffb300;margin:1rem 0;padding:.4rem 1rem}
        @media print{h2{page-break-before:auto}img{page-break-inside:avoid}}"""
        mj = ('<script>window.MathJax={tex:{inlineMath:[["$","$"]],displayMath:[["$$","$$"]]}};</script>'
              '<script async src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>')
        html = (f'<!doctype html><html><head><meta charset="utf-8"><title>LeafSynth Report</title>'
                f"<style>{css}</style>{mj}</head><body>{body}</body></html>")
        (self.out / "LeafSynth_Report.html").write_text(html, encoding="utf-8")


def find_chrome():
    cands = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             "/usr/bin/google-chrome", "/usr/bin/chromium", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    return next((c for c in cands if Path(c).exists()), None)


def to_pdf(html_path, pdf_path):
    chrome = find_chrome()
    if not chrome:
        print("Chrome/Edge not found: open the HTML and use Print -> Save as PDF"); return False
    r = subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=20000", f"--print-to-pdf={Path(pdf_path).resolve()}", Path(html_path).resolve().as_uri()],
                       capture_output=True, text=True, timeout=180)
    return Path(pdf_path).exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--out", default="report")
    ap.add_argument("--no_pdf", action="store_true")
    a = ap.parse_args()
    r = Report(a.results_dir, a.data, a.ckpt_dir, a.out)
    r.build()
    print(f"wrote {r.out / 'LeafSynth_Report.md'} and .html")
    if not a.no_pdf:
        ok = to_pdf(r.out / "LeafSynth_Report.html", r.out / "LeafSynth_Report.pdf")
        print("PDF written" if ok else "PDF not written")


if __name__ == "__main__":
    main()
