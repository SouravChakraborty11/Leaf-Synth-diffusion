"""Generate the project report as a Word document, organised by the four assignment phases.

    python -m src.report          # -> report/LeafSynth_Report.{docx,md}, plus .pdf if Microsoft Word is installed

Needs: pypandoc_binary, python-docx. Numbers in tables, charts and result sentences are read from results/.
"""
import argparse
import datetime
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch

from .data import DISPLAY, load_cache
from .schedules import make_schedule

GREEN, DARK, GREY, LIGHT = "#2e7d32", "#1b5e20", "#9e9e9e", "#a5d6a7"
LOGO = Path(__file__).resolve().parents[1] / "report" / "assets" / "christ_logo.jpeg"
REPO = "https://github.com/SouravChakraborty11/Leaf-Synth-diffusion"
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 9})


class Report:
    def __init__(self, res, data_path, out):
        self.res, self.data_path = Path(res), data_path
        self.out, self.fig_dir = Path(out), Path(out) / "figures"
        if self.fig_dir.exists():
            shutil.rmtree(self.fig_dir)          # only generated figures live here
        self.fig_dir.mkdir(parents=True)
        self.md, self.nfig, self.ntab = [], 0, 0

    # ------------------------------------------------------------ helpers
    def add(self, *paragraphs):
        self.md.extend(p + "\n" for p in paragraphs)

    def h1(self, title):
        self.add(f"# {title}")

    def h2(self, title):
        self.add(f"## {title}")

    def table(self, caption, header, rows):
        self.ntab += 1
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        self.add(f"**Table {self.ntab}.** {caption}", "\n".join(lines))

    def bullets(self, items):
        self.add("\n".join(f"- {i}" for i in items))

    def figure(self, name, caption, fig=None, src=None, width=6.3):
        self.nfig += 1
        dest = self.fig_dir / f"{name}.png"
        if fig is not None:
            fig.tight_layout()
            fig.savefig(dest, dpi=170)
            plt.close(fig)
        else:
            shutil.copy(src, dest)
        self.add(f"![Figure {self.nfig}. {caption}](figures/{name}.png){{width={width}in}}")

    def load(self):
        def read(p):
            return pd.read_csv(self.res / p)
        self.m = read("metrics.csv").set_index("config")
        self.eta = read("sweeps/sampler_eta.csv")
        self.steps = read("sweeps/sampler_steps.csv")
        self.gw, self.clip = read("sweeps/sampler_guidance.csv"), read("sweeps/sampler_clip.csv")
        self.ep, self.lat = read("sweeps/epochs_curve.csv"), read("sweeps/latency_batch.csv")
        self.tr, self.ds = read("sweeps/train_sweep.csv"), read("downstream.csv")
        self.grid = read("sweeps/downstream_grid.csv").drop_duplicates(
            subset=["kind", "real_frac", "synth_per_class", "guidance"], keep="first")
        self.fix = read("groupnorm_fix.csv")
        self.loss = {n: read(f"loss_{n}.csv") for n in ("baseline", "improved")}
        self.data = load_cache(self.data_path)
        self.base = self.m.loc["Linear + DDPM-1000"]
        self.best = self.m.loc["Cosine + DDIM-50 (η=1)"]

    # ----------------------------------------------------------- front
    def front(self):
        b, i = self.base, self.best
        self.h1("Overview")
        self.add("**Task:** study a generative architecture, choose one of its limitations, reduce it, and use the "
                 "result in a real-world application.",
                 "**Architecture:** diffusion model.  **Limitation:** slow image generation.  "
                 "**Modification:** cosine noise schedule and DDIM sampling.  **Use case:** generating tomato leaf "
                 "disease images.",
                 f"**Code repository:** <{REPO}>")
        self.table("Assignment phases and where they are covered.", ["Phase", "Requirement", "Delivered"],
                   [["1", "Comparative study", "Section 1: four architectures, four criteria"],
                    ["2", "Bottleneck selection and proposed change", "Section 2: measured bottleneck and equations"],
                    ["3", "Baseline and improved model, metrics", "Section 3: FID, KID, latency, classifier test"],
                    ["4", "Real-world demo", "Section 4: Streamlit application"]])
        self.table("Headline result (500 generated images).",
                   ["Measure", "Baseline", "Improved"],
                   [["Noise schedule and sampler", "Linear, DDPM", "Cosine, DDIM (η = 1)"],
                    ["Steps per image", "1000", "50"],
                    ["Time per image (s)", f"{b.latency_per_image_s:.3f}", f"{i.latency_per_image_s:.3f}"],
                    ["Speed-up", "1×", f"{i.speedup_vs_baseline:.1f}×"],
                    ["FID (lower is better)", f"{b.fid:.1f}", f"{i.fid:.1f}"],
                    ["KID (lower is better)", f"{b.kid_mean:.4f}", f"{i.kid_mean:.4f}"]])

    # ----------------------------------------------------------- phase 1
    def phase1(self):
        self.h1("1. Phase 1: Comparative study")
        self.h2("1.1 How each architecture generates an image")
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
        flows = [("Transformer", ["start token", "predict next token", "repeat for\nevery token", "image"]),
                 ("GAN", ["random vector", "generator\n(trained against a\ndiscriminator)", "image"]),
                 ("VAE", ["latent vector", "decoder\n(trained with\nan encoder)", "image"]),
                 ("Diffusion", ["pure noise", "network predicts\nnoise", "remove noise,\nrepeat T times",
                                "image"])]
        for row, (name, boxes) in enumerate(flows):
            y = 3.5 - row
            ax.text(0.05, y, name, fontweight="bold", va="center")
            w = 1.7
            for k, text in enumerate(boxes):
                x = 1.6 + k * 2.15
                ax.add_patch(FancyBboxPatch((x, y - 0.37), w, 0.74, boxstyle="round,pad=0.02",
                                            fc="#e8f5e9" if name == "Diffusion" else "#f2f2f2", ec=DARK, lw=0.8))
                ax.text(x + w / 2, y, text, ha="center", va="center", fontsize=7.5)
                if k:
                    ax.annotate("", (x - 0.03, y), (x - 0.42, y), arrowprops={"arrowstyle": "->", "lw": 1})
        self.figure("architectures", "Generation process of the four architectures.", fig)
        self.h2("1.2 Comparison on the four criteria")
        self.add("Tables 3 and 4 summarise published work [1–8]. Only the diffusion model was built and measured in "
                 "this project.")
        self.table("Comparison across the four criteria.",
                   ["Criterion", "Transformer", "GAN", "VAE", "Diffusion"],
                   [["Training stability", "Stable", "Often unstable", "Stable", "Stable"],
                    ["Output quality", "High with large models and data", "Sharp; may miss variety",
                     "Often blurry", "High and varied"],
                    ["Generation speed", "Slow: one pass per token", "Fast: one pass", "Fast: one pass",
                     "Slow: one pass per step"],
                    ["Latent space interpretability", "Limited", "Moderate", "Highest", "Limited"]])
        self.table("Advantages and disadvantages.", ["Architecture", "Main advantage", "Main disadvantage"],
                   [["Transformer", "Models long-range relationships", "Needs much data; sequential generation"],
                    ["GAN", "Fast, sharp images", "Mode collapse and unstable training"],
                    ["VAE", "Structured latent space", "Blurry images"],
                    ["Diffusion", "Stable training, high quality and variety", "Many steps per image"]])
        self.table("Published image quality results (FID, lower is better), from Dhariwal and Nichol [6].",
                   ["Dataset (ImageNet)", "BigGAN-deep (GAN)", "ADM-G (diffusion)"],
                   [["128 × 128", "6.02", "2.97"], ["256 × 256", "6.95", "4.59"]])
        self.h2("1.3 Selection")
        self.add("The diffusion model was selected for its stable training, image quality and variety. The "
                 "disadvantage addressed is the number of steps needed to generate each image.")

    # ----------------------------------------------------------- phase 2
    def phase2(self):
        b = self.base
        self.h1("2. Phase 2: Bottleneck and proposal")
        self.h2("2.1 How the diffusion model works")
        self.add("**Forward process (training data preparation).** Noise is added to a real image $x_0$ at a randomly "
                 "chosen step $t$ between 1 and $T = 1000$:",
                 "$$x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon, \\qquad "
                 "\\epsilon \\sim \\mathcal{N}(0, I)$$",
                 "$\\bar\\alpha_t$ is the share of the original image signal that remains at step $t$.",
                 "**Training.** The network receives the noisy image, the step and the class, and learns to predict "
                 "the added noise:",
                 "$$L = \\left\\lVert \\epsilon - \\epsilon_\\theta(x_t, t, c) \\right\\rVert^2$$",
                 "**Generation.** Starting from pure noise, the network is applied repeatedly to remove noise.")
        self.h2("2.2 The bottleneck")
        self.add(f"The standard sampler (DDPM [1]) calls the network 1000 times in sequence. On the test laptop this "
                 f"takes **{b.single_image_latency_s:.1f} s for a single image** and "
                 f"{b.latency_per_image_s:.3f} s per image in batches of 100.")
        s = self.m.loc[["Cosine + DDIM-10", "Cosine + DDIM-25", "Cosine + DDIM-50", "Cosine + DDIM-100",
                        "Cosine + DDPM-1000"]]
        fig, ax = plt.subplots(figsize=(6.4, 2.7))
        bars = ax.bar([str(int(v)) for v in s.steps], s.latency_per_image_s, color=GREEN)
        ax.bar_label(bars, fmt="%.3f s", fontsize=8, padding=2)
        ax.set_xlabel("sampling steps"); ax.set_ylabel("seconds per image"); ax.set_ylim(0, 1.22)
        self.figure("latency_steps", "Measured generation time grows in proportion to the number of steps.", fig)

        self.h2("2.3 Change A: cosine noise schedule [3]")
        self.add("$$\\bar\\alpha_t = \\frac{f(t)}{f(0)}, \\qquad f(t) = \\cos^2\\left(\\frac{t/T + s}{1+s}\\cdot"
                 "\\frac{\\pi}{2}\\right), \\qquad s = 0.008$$",
                 "The baseline uses the linear schedule, in which the per-step noise rises evenly from 0.0001 to "
                 "0.02.")
        fig, ax = plt.subplots(figsize=(6.4, 2.7))
        sch = {n: make_schedule(n, 1000)["alphas_cumprod"] for n in ("linear", "cosine")}
        ax.plot(sch["linear"].numpy(), c=GREY, lw=2, label="linear")
        ax.plot(sch["cosine"].numpy(), c=GREEN, lw=2, label="cosine")
        ax.set_xlabel("step t"); ax.set_ylabel("signal remaining"); ax.legend()
        self.figure("schedules", "Signal remaining at each step for the two schedules.", fig)
        img = self.data["train_x"][0].float() / 255 * 2 - 1
        noise = torch.randn(img.shape, generator=torch.Generator().manual_seed(1))
        ts = [0, 200, 400, 600, 800, 999]
        fig, axes = plt.subplots(2, len(ts), figsize=(7.5, 2.8))
        for r, n in enumerate(("linear", "cosine")):
            for c, t in enumerate(ts):
                a = sch[n][t]
                x = img if t == 0 else a.sqrt() * img + (1 - a).sqrt() * noise
                axes[r, c].imshow(((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).numpy())
                axes[r, c].axis("off")
                axes[r, c].set_title(f"{n}, t={t}", fontsize=8)
        self.figure("noising", "One real leaf with noise added. The cosine schedule keeps the leaf visible for "
                    "longer.", fig)

        self.h2("2.4 Change B: DDIM sampling [2]")
        self.add("DDIM visits only a subset of the steps. At each visited step it estimates the clean image and moves "
                 "directly to the previous visited step $s$:",
                 "$$\\hat x_0 = \\frac{x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\epsilon_\\theta}{\\sqrt{\\bar\\alpha_t}}$$",
                 "$$x_s = \\sqrt{\\bar\\alpha_s}\\,\\hat x_0 + \\sqrt{1-\\bar\\alpha_s-\\sigma^2}\\,\\epsilon_\\theta "
                 "+ \\sigma z, \\qquad \\sigma = \\eta\\sqrt{\\frac{1-\\bar\\alpha_s}{1-\\bar\\alpha_t}}"
                 "\\sqrt{1-\\frac{\\bar\\alpha_t}{\\bar\\alpha_s}}$$",
                 "$\\eta = 0$ adds no random noise during generation. $\\eta = 1$ adds the same amount as DDPM run on "
                 "the same subset of steps. The same trained network is used; no retraining is needed.",
                 "**Plan and change after testing.** The proposal specified $\\eta = 0$. Both values were tested; "
                 "$\\eta = 1$ gave lower FID (Section 3.4) and is used in the final model.")

    # ----------------------------------------------------------- phase 3
    def phase3(self):
        self.h1("3. Phase 3: Implementation and benchmarking")
        self.dataset(); self.setup(); self.main_results(); self.parameters(); self.downstream(); self.bug()
        self.outcome()

    def dataset(self):
        d, K = self.data, len(self.data["classes"])
        tr = torch.bincount(d["train_y"], minlength=K).tolist()
        te = torch.bincount(d["test_y"], minlength=K).tolist()
        names = [DISPLAY.get(c, c) for c in d["classes"]]
        self.h2("3.1 Dataset")
        self.add("PlantVillage [9], downloaded from Kaggle: four tomato leaf classes, resized to 64 × 64 pixels, split "
                 "90% training and 10% test per class (random seed 42).")
        self.table("Number of images.", ["Class", "Training", "Test", "Total"],
                   [[n, a, b, a + b] for n, a, b in zip(names, tr, te)]
                   + [["**All**", sum(tr), sum(te), sum(tr) + sum(te)]])
        fig, axes = plt.subplots(K, 8, figsize=(8, 4.6))
        g = torch.Generator().manual_seed(0)
        for c in range(K):
            idx = (d["train_y"] == c).nonzero().squeeze(1)
            idx = idx[torch.randperm(len(idx), generator=g)[:8]]
            for j in range(8):
                axes[c, j].imshow(d["train_x"][idx[j]].permute(1, 2, 0).numpy()); axes[c, j].axis("off")
            axes[c, 0].set_title(names[c], fontsize=9, loc="left")
        self.figure("dataset_samples", "Real training images, one class per row.", fig)

    def setup(self):
        self.h2("3.2 Models, training and measures")
        self.table("Settings shared by the baseline and improved models.", ["Item", "Value"],
                   [["Network", "U-Net written in PyTorch, 23.9 million parameters"],
                    ["Class conditioning", "Class label input; hidden for 10% of training samples"],
                    ["Training", "100 epochs (9,300 updates), batch size 64"],
                    ["Optimiser setting", "Learning rate 0.0002"],
                    ["Other", "Random horizontal flip; moving average of weights (0.999); mixed precision"],
                    ["Hardware", "NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB"],
                    ["Difference between models", "Noise schedule only: linear (baseline), cosine (improved)"]])
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6))
        for ax, (n, lab, col) in zip(axes, (("baseline", "Linear (baseline)", GREY),
                                             ("improved", "Cosine (improved)", GREEN))):
            q = self.loss[n]
            ax.plot(q.epoch, q.loss, c=col); ax.set_yscale("log"); ax.set_title(lab)
            ax.set_xlabel("epoch"); ax.set_ylabel("training loss")
        self.figure("loss", "Training loss. The two values are not directly comparable because the schedules differ.",
                    fig)
        self.table("Measures.", ["Measure", "Meaning", "Better"],
                   [["FID [10]", "Distance between features of generated and real images", "Lower"],
                    ["KID [11]", "A similar distance, more reliable for small sets", "Lower"],
                    ["Time per image", "Generation time in batches of 100, divided by images", "Lower"],
                    ["Accuracy", "Share of correct classifier answers", "Higher"],
                    ["Macro-F1", "Score from 0 to 1 giving each class equal weight", "Higher"]])

    def main_results(self):
        m = self.m
        self.h2("3.3 Benchmark results")
        self.add(f"Each configuration generated {int(self.base.n_images)} images, compared with the "
                 f"{len(self.data['test_y'])} real test images.")
        self.table("All benchmarked configurations.",
                   ["Configuration", "FID", "KID (mean ± std)", "s / image", "Speed-up"],
                   [[f"**{k}**" if k in ("Linear + DDPM-1000", "Cosine + DDIM-50 (η=1)") else k,
                     f"{r.fid:.1f}", f"{r.kid_mean:.4f} ± {r.kid_std:.4f}", f"{r.latency_per_image_s:.3f}",
                     f"{r.speedup_vs_baseline:.1f}×"] for k, r in m.iterrows()])
        self.add("In this table and the figures, DDIM rows without an η label use η = 0.")
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        names = list(m.index)[::-1]
        bars = ax.barh(names, m.loc[names].fid, color=[GREY if n.startswith("Linear") else GREEN for n in names])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.set_xlabel("FID (lower is better)"); ax.set_xlim(0, m.fid.max() * 1.12)
        self.figure("main_fid", "FID of every configuration (grey: linear schedule, green: cosine).", fig)
        self.figure("tradeoff", "Quality against generation time.", src=self.res / "speed_vs_quality.png")
        a, c1000, l1 = m.loc["Cosine + DDIM-50"], m.loc["Cosine + DDPM-1000"], m.loc["Linear + DDIM-50 (η=1)"]
        b, i = self.base, self.best
        self.bullets([
            f"Speed: the improved model is {i.speedup_vs_baseline:.1f} times faster than the baseline.",
            f"Quality: FID is {i.fid:.1f} for the improved model and {b.fid:.1f} for the baseline "
            f"({(i.fid / b.fid - 1) * 100:.1f}% higher).",
            f"Randomness: cosine DDIM-50 gives FID {a.fid:.1f} with η = 0 and {i.fid:.1f} with η = 1.",
            f"Schedule at 1000 steps: linear {b.fid:.1f}, cosine {c1000.fid:.1f}.",
            f"Schedule at 50 steps, η = 1: linear {l1.fid:.1f}, cosine {i.fid:.1f}.",
            f"Schedule at 50 steps, η = 0: linear {m.loc['Linear + DDIM-50'].fid:.1f}, cosine {a.fid:.1f}."])
        self.figure("overview", "Two images per class, left to right: healthy, early blight, late blight, bacterial "
                    "spot. Rows from top: real; linear DDPM-1000; cosine DDIM-50 with η = 0; cosine DDIM-50 with "
                    "η = 1.", src=self.res / "samples" / "overview.png")
        for c in ("early_blight", "late_blight"):
            self.figure(f"compare_{c}", f"{c.replace('_', ' ').capitalize()}: baseline (top row) and improved model "
                        "(bottom row).", src=self.res / "samples" / f"compare_{c}.png", width=5.0)

    def parameters(self):
        self.h2("3.4 Effect of the settings")
        self.add("These experiments use 300 generated images per point. **FID depends on the number of images, so "
                 "compare these values only with each other, not with Section 3.3.**")
        fig, axes = plt.subplots(1, 2, figsize=(7.8, 3))
        for e, col in ((0.0, GREY), (0.25, "#c5c5c5"), (0.5, LIGHT), (1.0, DARK)):
            q = self.eta[self.eta.eta == e].sort_values("steps")
            axes[0].plot(q.steps, q.fid, "o-", c=col, label=f"η = {e:g}")
        axes[0].set_title("Cosine model: steps and η"); axes[0].legend(fontsize=7)
        for n, col, lab in (("baseline", GREY, "linear"), ("improved", GREEN, "cosine")):
            q = self.steps[self.steps.model == n].sort_values("steps")
            axes[1].plot(q.steps, q.fid, "o-", c=col, label=lab)
        axes[1].set_title("Both schedules, η = 0"); axes[1].set_xscale("log"); axes[1].legend(fontsize=7)
        for ax in axes:
            ax.set_xlabel("sampling steps"); ax.set_ylabel("FID")
        self.figure("steps_eta", "Effect of the number of steps, η and the schedule.", fig)
        piv = self.eta.pivot(index="steps", columns="eta", values="fid")
        self.table("FID by steps and η (cosine model).", ["Steps"] + [f"η = {c:g}" for c in piv.columns],
                   [[s] + [f"{v:.1f}" for v in piv.loc[s]] for s in piv.index])

        p = self.ep[self.ep.steps == 50].pivot(index="epoch", columns="model", values="fid")
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        ax.plot(p.index, p.baseline, "o-", c=GREY, label="linear")
        ax.plot(p.index, p.improved, "o-", c=GREEN, label="cosine")
        ax.set_xlabel("training epochs"); ax.set_ylabel("FID"); ax.legend()
        self.figure("training_length", "Effect of training length (DDIM-50, η = 1).", fig)
        self.table("FID by training length.", ["Epochs", "Linear", "Cosine"],
                   [[e, f"{r.baseline:.1f}", f"{r.improved:.1f}"] for e, r in p.iterrows()])

        t = self.tr[(self.tr.sampler_steps == 50) & (self.tr.guidance == 1.0)].set_index("tag")
        spec = [("ref_cosine", "Reference setup"), ("linear", "Linear schedule"), ("lr1e-4", "Learning rate 0.0001"),
                ("lr5e-4", "Learning rate 0.0005"), ("ema0.99", "Weight average 0.99"), ("base24", "Network width 24"),
                ("base40", "Network width 40"), ("pu0.0", "Class never hidden"), ("pu0.2", "Class hidden 20%"),
                ("s0.0", "Cosine offset s = 0"), ("s0.05", "Cosine offset s = 0.05")]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        labs = [s[1] for s in spec][::-1]
        vals = [t.loc[s[0]].fid for s in spec][::-1]
        bars = ax.barh(labs, vals, color=[DARK if x == "Reference setup" else LIGHT for x in labs])
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8); ax.set_xlabel("FID (lower is better)")
        ax.set_xlim(0, max(vals) * 1.12)
        self.figure("training_settings", "Effect of training settings (one change at a time).", fig)
        self.add(f"Each setup was trained once for {int(self.tr.epochs.iloc[0])} epochs. Reference setup: cosine "
                 "schedule, learning rate 0.0002, weight average 0.999, width 32, class hidden 10%, s = 0.008. "
                 "Differences of a few FID points between single runs are not conclusive.")
        self.table("Training settings: size and result.", ["Setup", "Parameters (M)", "Training time (s)", "FID"],
                   [[lab, f"{t.loc[k].params_M:.1f}", f"{t.loc[k].train_time_s:.0f}", f"{t.loc[k].fid:.1f}"]
                    for k, lab in spec])

        g = self.tr[self.tr.sampler_steps == 50]

        def val(tag, w):
            return f"{g[(g.tag == tag) & (g.guidance == w)].fid.iloc[0]:.1f}"
        self.table("Class guidance (η = 1, 20-epoch models). A value of 1 means no extra guidance.",
                   ["Guidance", "Class hidden 10% in training", "Class never hidden"],
                   [[f"{w:g}", val("ref_cosine", w), val("pu0.0", w)] for w in (1.0, 2.0, 4.0)])
        self.table("Class guidance with η = 0 (100-epoch cosine model, 50 steps).", ["Guidance", "FID"],
                   [[f"{r.guidance:g}", f"{r.fid:.1f}"] for _, r in self.gw.iterrows()])
        c = self.clip.pivot(index="steps", columns="clip_x0", values="fid")
        self.table("Limiting the estimated clean image to the valid pixel range (η = 0).",
                   ["Steps", "With limit", "Without limit"],
                   [[s, f"{r[True]:.1f}", f"{r[False]:.1f}"] for s, r in c.iterrows()])
        lat = self.lat.set_index(["sampler", "steps", "batch"]).latency_per_image_s
        configs = (("DDPM, 1000 steps", "ddpm", 1000), ("DDIM, 50 steps", "ddim", 50),
                   ("DDIM, 25 steps", "ddim", 25))
        fig, ax = plt.subplots(figsize=(6.4, 2.8))
        for k, (batch, col) in enumerate(((1, GREY), (16, LIGHT), (64, DARK))):
            ax.bar(np.arange(3) + (k - 1) * 0.27, [lat[(s, n, batch)] for _, s, n in configs], 0.27, color=col,
                   label=f"batch {batch}")
        ax.set_yscale("log"); ax.set_xticks(range(3)); ax.set_xticklabels([x[0] for x in configs])
        ax.set_ylabel("seconds per image (log)"); ax.legend()
        self.figure("batch_latency", "Effect of batch size on generation time.", fig)
        self.table("Seconds per image by batch size.", ["Method", "Batch 1", "Batch 16", "Batch 64"],
                   [[lab] + [f"{lat[(s, n, b)]:.3f}" for b in (1, 16, 64)] for lab, s, n in configs])

    def downstream(self):
        d = self.ds
        self.h2("3.5 Use of generated images in a classifier")
        self.add("A ResNet18 classifier [12] was trained to name the disease and tested on the 663 real test images. "
                 "Generated images came from the improved model (DDIM-50, η = 1, guidance 2). Results are the mean of "
                 f"{int(d.seeds.iloc[0])} runs ± standard deviation.")
        names = ["10% of real images", "10% real + 2,000 generated", "All real images (reference)"]
        self.table("Planned test.", ["Training data", "Real", "Generated", "Accuracy", "Macro-F1"],
                   [[n, int(r.n_real), int(r.n_synthetic), f"{r.accuracy:.3f} ± {r.accuracy_std:.3f}",
                     f"{r.macro_f1:.3f} ± {r.macro_f1_std:.3f}"] for n, (_, r) in zip(names, d.iterrows())])
        g = self.grid[self.grid.kind == "real+synth"]
        fr = sorted(g.real_frac.unique())
        base = [g[(g.real_frac == f) & (g.synth_per_class == 0)].iloc[0] for f in fr]
        plus = [g[(g.real_frac == f) & (g.synth_per_class == 500) & (g.guidance == 2.0)].iloc[0] for f in fr]
        x = np.arange(len(fr))
        fig, ax = plt.subplots(figsize=(6.4, 2.9))
        for off, rows, col, lab in ((-0.2, base, GREY, "real only"), (0.2, plus, GREEN, "real + generated")):
            bars = ax.bar(x + off, [r.macro_f1 for r in rows], 0.4, color=col, label=lab,
                          yerr=[r.macro_f1_std for r in rows], capsize=3)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        ax.set_xticks(x); ax.set_xticklabels([f"{f:.0%} real" for f in fr]); ax.set_ylabel("Macro-F1")
        ax.set_ylim(0, 1.18); ax.legend(loc="upper left", ncol=2)
        self.figure("classifier", "Classifier score with and without 2,000 generated images (separate set of runs).",
                    fig)
        self.table("Additional test with different amounts of real data.",
                   ["Share of real images", "Real images", "Macro-F1, real only", "Macro-F1, real + generated"],
                   [[f"{f:.0%}", int(a.n_real), f"{a.macro_f1:.3f}", f"{p.macro_f1:.3f}"]
                    for f, a, p in zip(fr, base, plus)])
        so = self.grid[self.grid.kind == "synthetic-only"].macro_f1.max()
        self.bullets([
            f"Planned test: macro-F1 {d.macro_f1.iloc[0]:.3f} without and {d.macro_f1.iloc[1]:.3f} with generated "
            "images. No improvement.",
            f"2% real images: macro-F1 rose from {base[0].macro_f1:.2f} to {plus[0].macro_f1:.2f}.",
            f"Trained on generated images only: best macro-F1 {so:.2f}."])
        self.add("**Condition on these results:** the image generator was trained on all training images, including "
                 "those withheld from the classifier in the low-data runs. The gain at 2% therefore does not show "
                 "what would happen if only 2% of the images existed. That case was not tested.")

    def bug(self):
        col = self.fix.columns[-1]
        self.h2("3.6 Defect found and corrected")
        self.add("The first models produced wrongly coloured leaves (Figure " + str(self.nfig + 1) + "). Group "
                 "normalisation, a rescaling operation inside the network, was acting on single channels in some "
                 "layers. It was changed to use at least four channels per group.")
        self.figure("before_fix", "Output of the models before the correction.",
                    src=self.res / "samples" / "prefix_example.png", width=5.0)
        self.table("Test runs for the correction (25 epochs, cosine, DDIM-50, η = 0, 300 images).",
                   ["Run", "Minimum channels per group", "FID"],
                   [[r.iloc[0].split(" (")[0], int(r.iloc[1]), f"{r[col]:.1f}"] for _, r in self.fix.iterrows()])
        self.add("All other results in this report were produced with the corrected network.")

    def outcome(self):
        d, i, b = self.ds, self.best, self.base
        l1 = self.m.loc["Linear + DDIM-50 (η=1)"]
        self.h2("3.7 Expected and observed outcomes")
        self.table("Proposal expectations against measurements.", ["Expectation", "Outcome", "Evidence"],
                   [["Fewer steps give a proportional speed-up", "Met",
                     f"20× fewer steps, {i.speedup_vs_baseline:.1f}× faster"],
                    ["Improved model matches baseline quality", "Not fully met", f"FID {i.fid:.1f} vs {b.fid:.1f}"],
                    ["Cosine schedule beats linear with few steps", "Not met",
                     f"FID, cosine vs linear, 50 steps: η = 1, {i.fid:.1f} vs {l1.fid:.1f}; η = 0, "
                     f"{self.m.loc['Cosine + DDIM-50'].fid:.1f} vs {self.m.loc['Linear + DDIM-50'].fid:.1f}"],
                    ["Generated images help with 10% real data", "Not met",
                     f"Macro-F1 {d.macro_f1.iloc[0]:.3f} → {d.macro_f1.iloc[1]:.3f}"]])
        self.h2("3.8 Limitations")
        self.bullets(["Each model configuration was trained once.",
                      "FID and KID use a few hundred images and are not comparable with published values.",
                      "Images are 64 × 64 pixels with plain backgrounds; field photographs were not tested.",
                      "Sampling settings were compared using the test images.",
                      "The classifier tests use two runs per setting, and the generator saw all training images."])

    # ----------------------------------------------------------- phase 4
    def phase4(self):
        self.h1("4. Phase 4: Real-world demo")
        self.add("**LeafSynth** is a Streamlit web application for creating tomato leaf disease images, for example to "
                 "build practice or experimental image sets.")
        self.table("Application pages.", ["Page", "Function"],
                   [["Home", "Project summary"], ["Generate", "Create images for a chosen disease class"],
                    ["Compare", "Run baseline and improved models side by side with timing"],
                    ["Benchmarks", "Show the measured results"],
                    ["Dataset Builder", "Create and download a set of labelled images"],
                    ["Method", "Explain the approach"]])
        for name, cap in (("home", "Home page."), ("generate", "Generate page: four images with 25 steps."),
                          ("compare", "Compare page: live run of both models on two images."),
                          ("benchmarks", "Benchmarks page."), ("dataset_builder", "Dataset Builder page.")):
            src = self.res / "app" / f"{name}.png"
            if src.exists():
                self.figure(f"app_{name}", cap, src=src, width=5.2)
        self.add("Times shown in the application are for very small batches on first use, so they differ from the "
                 "benchmark values in Section 3.", "**To run locally:**",
                 "```\npip install -r requirements.txt\nstreamlit run app/Home.py\n```")

    def closing(self):
        b, i = self.base, self.best
        self.h1("5. Conclusion")
        self.add(f"Sampling with 50 DDIM steps (η = 1) reduced generation time from {b.latency_per_image_s:.3f} s to "
                 f"{i.latency_per_image_s:.3f} s per image ({i.speedup_vs_baseline:.1f}× faster), with FID changing "
                 f"from {b.fid:.1f} to {i.fid:.1f}. The cosine schedule showed no clear FID advantage over the linear "
                 "schedule after full training. The planned classifier test showed no benefit from generated images. "
                 "The model is available through the LeafSynth application.")
        self.h1("References")
        refs = ["Ho, Jain, Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS 2020.",
                "Song, Meng, Ermon. Denoising Diffusion Implicit Models. ICLR 2021.",
                "Nichol, Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML 2021.",
                "Goodfellow et al. Generative Adversarial Nets. NeurIPS 2014.",
                "Kingma, Welling. Auto-Encoding Variational Bayes. ICLR 2014.",
                "Dhariwal, Nichol. Diffusion Models Beat GANs on Image Synthesis. NeurIPS 2021.",
                "Vaswani et al. Attention Is All You Need. NeurIPS 2017.",
                "Ho, Salimans. Classifier-Free Diffusion Guidance. 2022.",
                "Hughes, Salathé. An open access repository of images on plant health. 2015.",
                "Heusel et al. GANs Trained by a Two Time-Scale Update Rule. NeurIPS 2017.",
                "Bińkowski et al. Demystifying MMD GANs. ICLR 2018.",
                "He et al. Deep Residual Learning for Image Recognition. CVPR 2016."]
        self.add("\n\n".join(f"\\[{n}\\] {r}" for n, r in enumerate(refs, 1)))

    # ------------------------------------------------------------- build
    def build(self):
        self.load()
        for part in (self.front, self.phase1, self.phase2, self.phase3, self.phase4, self.closing):
            part()
        md = "\n".join(self.md)
        (self.out / "LeafSynth_Report.md").write_text(re.sub(r"\{width=[\d.]+in\}", "", md), encoding="utf-8")
        docx = self.out / "LeafSynth_Report.docx"
        to_docx(md, self.out, docx)
        return docx


def to_docx(md, folder, path):
    import pypandoc
    meta = ("---\ntitle: \"LeafSynth: Faster Diffusion Models for Crop Disease Images\"\n"
            "subtitle: \"Accelerating Class-Conditional Diffusion Models for Synthetic Crop Disease Image Generation "
            "using DDIM Sampling and Cosine Noise Scheduling\"\n"
            "---\n\n")
    pypandoc.convert_text(meta + md, "docx", format="markdown", outputfile=str(path),
                          extra_args=[f"--resource-path={folder.resolve()}"])
    style(path)
    cover(path)


def cover(path):
    """University front page, placed before the report body."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
    from docx.shared import Mm, Pt, RGBColor
    doc = Document(str(path))
    first = doc.element.body[0]
    day = datetime.date.today()
    suffix = "th" if 10 <= day.day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day.day % 10, "th")

    def line(parts=(), before=0, after=10):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fmt = p.paragraph_format
        fmt.space_before, fmt.space_after, fmt.first_line_indent = Pt(before), Pt(after), 0
        for text, size, bold in parts:
            r = p.add_run(text)
            r.bold, r.font.size, r.font.name = bold, Pt(size), "Times New Roman"
            r.font.color.rgb = RGBColor(0, 0, 0)
        first.addprevious(p._p)
        return p

    line().add_run().add_picture(str(LOGO), width=Mm(135))
    line([("Applied GenAI CAC", 22, True)], before=90, after=26)
    line([("Name: ", 22, True), ("Sourav Chakraborty", 22, False)])
    line([("Reg. No.- ", 22, True), ("2548050", 21, False)])
    line([("Paper: ", 22, True), ("Applied GenAI", 20, False)], after=22)
    line([("Faculty Guide: ", 22, True), ("Umarani Chellapandy", 20, False)])
    line([("Date: ", 22, True), (f"{day.day}{suffix} {day:%B %Y}", 21, False)])
    line().add_run().add_break(WD_BREAK.PAGE)
    doc.sections[0].different_first_page_header_footer = True      # no page number on the front page
    doc.save(str(path))


def style(path, sizes=(16, 14, 14)):
    """Plain Word formatting: A4, Times New Roman, black, 12 pt body, bordered tables, page numbers.

    sizes: point sizes for heading levels 1, 2 and 3. Headings become ordinary bold paragraphs, so Word shows no
    collapse arrows.
    """
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor
    font, black = "Times New Roman", RGBColor(0, 0, 0)
    doc = Document(str(path))
    for s in doc.sections:
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Mm(25.4)
        p = s.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        field = OxmlElement("w:fldSimple"); field.set(qn("w:instr"), "PAGE")
        p._p.append(field)
    for st in doc.styles:
        if st.type not in (1, 2):            # paragraph and character styles
            continue
        rpr = st.element.get_or_add_rPr()
        for tag in ("w:color", "w:u", "w:shd", "w:spacing"):
            for e in rpr.findall(qn(tag)):
                rpr.remove(e)
        fonts = rpr.get_or_add_rFonts()
        fonts.attrib.clear()
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(a), font)
        st.font.color.rgb = black
        if st.type == 2:
            st.font.size = None              # character styles follow their paragraph
            continue
        ppr = st.element.pPr
        if ppr is not None:
            for tag in ("w:shd", "w:pBdr"):
                for e in ppr.findall(qn(tag)):
                    ppr.remove(e)
        st.font.size = Pt(12)
        name = st.name.lower()
        if name in ("image caption", "captioned figure"):
            st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            st.font.italic = False
        if name == "captioned figure":
            st.paragraph_format.keep_with_next = True
    for t in doc.tables:
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        pr = t._tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            for k, v in (("val", "single"), ("sz", "4"), ("color", "000000")):
                e.set(qn(f"w:{k}"), v)
            borders.append(e)
        look = pr.find(qn("w:tblLook"))
        look.addprevious(borders) if look is not None else pr.append(borders)
        for n, row in enumerate(t.rows):
            row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
            for cell in row.cells:
                for p in cell.paragraphs:        # keep small tables on one page
                    p.paragraph_format.keep_with_next = n < len(t.rows) - 1
                    if n == 0:
                        for r in p.runs:
                            r.bold = True
    levels = {"title": sizes[0], "subtitle": 14, "heading 1": sizes[0], "heading 2": sizes[1],
              "heading 3": sizes[2], "heading 4": sizes[2]}
    for p in doc.paragraphs:
        name = p.style.name.lower()
        if name in levels:
            p.style = doc.styles["Normal"]
            fmt = p.paragraph_format
            fmt.keep_with_next, fmt.space_before, fmt.space_after = True, Pt(12), Pt(6)
            if name in ("title", "subtitle"):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p._p.iter(qn("w:r")):
                from docx.text.run import Run
                run = Run(r, p)
                run.bold, run.font.size = True, Pt(levels[name])
        elif p.text.startswith("Table ") and p.runs and p.runs[0].bold:
            p.paragraph_format.keep_with_next = True
    doc.save(str(path))


def to_pdf(docx, pdf):
    """Export through Microsoft Word (Windows only)."""
    if sys.platform != "win32":
        return False
    script = ("$w = New-Object -ComObject Word.Application; try { "
              f"$d = $w.Documents.Open('{docx.resolve()}', $false, $true); "
              f"$d.ExportAsFixedFormat('{pdf.resolve()}', 17); $d.Close($false) }} finally {{ $w.Quit() }}")
    subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, timeout=120)
    return pdf.exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--ckpt_dir", default="checkpoints", help="unused; kept for run_all compatibility")
    ap.add_argument("--out", default="report")
    ap.add_argument("--no_pdf", action="store_true")
    a = ap.parse_args()
    r = Report(a.results_dir, a.data, a.out)
    try:
        docx = r.build()
    except PermissionError:
        raise SystemExit("Report not written: close it in Word or the PDF viewer and run again")
    print(f"wrote {docx}")
    if not a.no_pdf:
        pdf = docx.with_suffix(".pdf")
        pdf.unlink(missing_ok=True)
        print("PDF written" if to_pdf(docx, pdf) else "PDF not written (Microsoft Word needed)")


if __name__ == "__main__":
    main()
