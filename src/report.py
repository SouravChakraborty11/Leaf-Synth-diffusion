"""Generate the project report (Markdown + self-contained HTML + PDF) in plain language.

    python -m src.report                       # -> report/LeafSynth_Report.{md,html,pdf}

Tables, charts and the numbers in the text are read from results/. The explanations were written for the
committed results, so re-read them if you retrain with different settings.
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

GREEN, DARK, GREY, LIGHT = "#2e7d32", "#1b5e20", "#9e9e9e", "#a5d6a7"
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


class Report:
    def __init__(self, res, data_path, out):
        self.res, self.data_path = Path(res), data_path
        self.out, self.fig_dir = Path(out), Path(out) / "figures"
        if self.fig_dir.exists():
            shutil.rmtree(self.fig_dir)          # only generated figures live here
        self.fig_dir.mkdir(parents=True)
        self.md, self.sec, self.nfig = [], 0, 0

    # ------------------------------------------------------------ helpers
    def add(self, *paragraphs):
        for p in paragraphs:
            self.md.append(p + "\n")

    def head(self, title):
        self.sec += 1
        self.add(f"## {self.sec}. {title}")

    def sub(self, title):
        self.add(f"### {title}")

    def table(self, header, rows):
        lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        self.add("\n".join(lines))

    def bullets(self, items):
        self.add("\n".join(f"- {i}" for i in items))

    def figure(self, name, caption, fig=None, src=None):
        self.nfig += 1
        if fig is not None:
            fig.tight_layout()
            fig.savefig(self.fig_dir / f"{name}.png", dpi=150)
            plt.close(fig)
        else:
            shutil.copy(src, self.fig_dir / f"{name}.png")
        self.add(f"![{name}](figures/{name}.png)", f"*Figure {self.nfig}. {caption}*")

    def load(self):
        def read(p):
            return pd.read_csv(self.res / p)
        self.m = read("metrics.csv").set_index("config")
        self.eta = read("sweeps/sampler_eta.csv")
        self.gw, self.clip = read("sweeps/sampler_guidance.csv"), read("sweeps/sampler_clip.csv")
        self.ep, self.lat = read("sweeps/epochs_curve.csv"), read("sweeps/latency_batch.csv")
        self.tr, self.ds = read("sweeps/train_sweep.csv"), read("downstream.csv")
        self.grid = read("sweeps/downstream_grid.csv").drop_duplicates(
            subset=["kind", "real_frac", "synth_per_class", "guidance"], keep="first")
        self.fix = read("groupnorm_fix.csv")
        self.data = load_cache(self.data_path)

    # ----------------------------------------------------------- sections
    def title(self):
        self.add("# Faster Diffusion Models for Generating Crop Disease Images",
                 "*Accelerating Class-Conditional Diffusion Models for Synthetic Crop Disease Image Generation "
                 "using DDIM Sampling and Cosine Noise Scheduling*",
                 f"**Author:** KISHORE K (RA2612052010004)  \n**Date:** {datetime.date.today():%d %B %Y}")

    def summary(self):
        b, i = self.m.loc["Linear + DDPM-1000"], self.m.loc["Cosine + DDIM-50 (η=1)"]
        self.head("Summary")
        self.add("We built a model that draws new pictures of tomato leaves for a chosen condition: healthy, early "
                 "blight, late blight or bacterial spot. It is a **diffusion model**: it starts from random noise and "
                 "removes the noise step by step until a leaf appears. The standard version needs 1000 steps per "
                 "picture, which is slow. We tried to make it faster with two changes: a different way of adding "
                 "noise during training (**cosine schedule**) and a method that skips steps (**DDIM**).")
        self.table(["", "Standard model", "Faster model"],
                   [["Steps per image", "1000", "50"],
                    ["Time per image (seconds)", f"{b.latency_per_image_s:.2f}", f"{i.latency_per_image_s:.3f}"],
                    ["FID score (lower is better)", f"{b.fid:.1f}", f"{i.fid:.1f}"]])
        self.add("**Main findings**")
        self.bullets([
            f"The faster model is **{i.speedup_vs_baseline:.0f} times faster**. Its FID score is "
            f"{(i.fid / b.fid - 1) * 100:.0f}% worse than the standard model's.",
            "Skipping steps worked well only when some randomness was kept at each step. The fully non-random "
            "version we planned gave poor images.",
            "The cosine schedule helped early in training, but after full training it showed no clear benefit.",
            "Adding generated images did not clearly improve a disease classifier that had 10% of the real data."])

    def problem(self):
        self.head("The problem")
        self.add("A computer program that recognises plant diseases needs many labelled photos. Photos of some "
                 "diseases are hard to collect. A generative model can create extra pictures.",
                 "Diffusion models make good pictures but are slow, because each picture needs the neural network "
                 "to run many times, one after another. The goal of this project is to **reduce the number of steps "
                 "while keeping picture quality**.")

    def compare(self):
        self.head("Choosing the model type")
        self.table(["", "Transformer", "GAN", "VAE", "Diffusion"],
                   [["How it makes an image", "One small piece at a time", "In one pass", "In one pass",
                     "Removes noise over many steps"],
                    ["Training", "Stable, needs a lot of data", "Often unstable", "Stable", "Stable"],
                    ["Image quality", "Good with very large models", "Sharp, but may lack variety",
                     "Often blurry", "Sharp and varied"],
                    ["Speed", "Slow", "Fast", "Fast", "Slowest"],
                    ["Easy to interpret its internal code?", "Limited", "Partly", "Yes, the best", "Limited"]])
        self.add("These are general strengths and weaknesses reported in published work; we only built the "
                 "diffusion model. We chose it because its training is stable and its image quality and variety "
                 "are strong. Its main weakness, slow generation, is the problem this project works on.")

    def dataset(self):
        d, K = self.data, len(self.data["classes"])
        tr = torch.bincount(d["train_y"], minlength=K).tolist()
        te = torch.bincount(d["test_y"], minlength=K).tolist()
        names = [DISPLAY.get(c, c) for c in d["classes"]]
        self.head("Dataset")
        self.add("We used the **PlantVillage** dataset (downloaded from Kaggle), which contains photos of single "
                 "leaves on a plain background. We took four tomato classes and resized every photo to 64×64 pixels. "
                 "90% of each class was used for training and 10% was kept aside for testing.")
        self.table(["Class", "Training", "Test", "Total"],
                   [[n, a, b, a + b] for n, a, b in zip(names, tr, te)]
                   + [["**All**", sum(tr), sum(te), sum(tr) + sum(te)]])
        fig, axes = plt.subplots(K, 8, figsize=(8.8, 4.9))
        g = torch.Generator().manual_seed(0)
        for c in range(K):
            idx = (d["train_y"] == c).nonzero().squeeze(1)
            idx = idx[torch.randperm(len(idx), generator=g)[:8]]
            for j in range(8):
                axes[c, j].imshow(d["train_x"][idx[j]].permute(1, 2, 0).numpy()); axes[c, j].axis("off")
            axes[c, 0].set_title(names[c], fontsize=9, loc="left")
        self.figure("dataset_samples", "Real training photos, one class per row.", fig)

    def method(self):
        self.head("How the model works")
        self.sub("Training: learn to remove noise")
        self.add("We take a real photo and mix it with random noise. The amount of noise depends on a step number "
                 "*t* from 1 to 1000:",
                 "$$x_t = \\sqrt{a_t}\\;x_0 + \\sqrt{1-a_t}\\;\\epsilon$$",
                 "Here $x_0$ is the real photo, $\\epsilon$ is the random noise, $x_t$ is the noisy photo, and "
                 "$a_t$ sets how much of the original photo remains (close to 1 at the start, close to 0 at the "
                 "end). The network is shown $x_t$, the step number and the class name, and learns to guess the "
                 "noise $\\epsilon$.")
        self.sub("Generating: start from noise")
        self.add("To make a new image we start with pure noise and repeatedly remove a bit of the predicted noise. "
                 "The standard method, **DDPM**, uses all 1000 steps and adds a little fresh randomness at each one.")
        self.sub("Change A: cosine noise schedule")
        self.add("The *schedule* decides how quickly $a_t$ falls. The standard (linear) schedule destroys the photo "
                 "early, so many late steps work on almost pure noise. The cosine schedule makes $a_t$ fall more "
                 "gradually:", "$$a_t = \\frac{f(t)}{f(0)},\\qquad f(t) = \\cos^2\\left(\\frac{t/1000 + 0.008}{1.008}"
                 "\\cdot\\frac{\\pi}{2}\\right)$$")
        fig, ax = plt.subplots(figsize=(6.4, 3))
        for name, col in (("linear", GREY), ("cosine", GREEN)):
            ax.plot(make_schedule(name, 1000)["alphas_cumprod"].numpy(), c=col, label=name, lw=2)
        ax.set_xlabel("step t"); ax.set_ylabel("value of a_t"); ax.legend()
        self.figure("schedules", "How much of the original photo remains at each step.", fig)
        self.sub("Change B: DDIM, which skips steps")
        self.add("DDIM uses only some of the 1000 steps, for example 50. At each of these it first estimates the "
                 "clean image from the noisy one, then jumps to the next chosen step. The same trained network is "
                 "used; nothing is retrained.",
                 "A setting called **η (eta)** controls the randomness added at each jump. **η = 0** adds none, so "
                 "the same starting noise always gives the same image. **η = 1** adds the same kind of randomness "
                 "as DDPM; in fact DDIM with η = 1 works the same way as DDPM run on the smaller set of steps. "
                 "We planned to use η = 0 and tested both.")
        self.sub("Network and training settings")
        self.table(["Item", "Value"],
                   [["Network", "U-Net, written from scratch in PyTorch (about 23.9 million parameters)"],
                    ["Class control", "The class is given to the network; it is hidden 10% of the time during "
                                      "training so the model also learns to work without it"],
                    ["Training length", "100 passes over the training data (9,300 updates)"],
                    ["Batch size and learning rate", "64 images, 0.0002"],
                    ["Other", "Random left-right flips; a running average of the weights is used for generation"],
                    ["Computer", "Laptop with an NVIDIA RTX 4060 graphics card (8 GB)"]])
        self.add("We trained two models with the same settings except for the noise schedule: a **linear** one and a "
                 "**cosine** one.")

    def measures(self):
        n = int(self.m.n_images.iloc[0])
        self.head("How we measured")
        self.bullets([
            "**FID** compares a set of generated images with a set of real images, using features from a standard "
            "image-recognition network. **Lower is better.**",
            "**KID** is a similar measure that is less affected by small set sizes. **Lower is better.**",
            "**Time per image** is the total generation time, in batches of 100, divided by the number of images.",
            f"The main results use {n} generated images and {len(self.data['test_y'])} real test photos. The "
            "later experiments use 300 generated images to save time. **FID changes with the number of images, so "
            "compare values only within the same experiment.**"])

    def main_results(self):
        self.head("Main results")
        pick = [("Linear + DDPM-1000", "Linear", "DDPM, 1000 steps (standard)", "DDPM\n1000"),
                ("Cosine + DDPM-1000", "Cosine", "DDPM, 1000 steps", "DDPM\n1000"),
                ("Linear + DDIM-50", "Linear", "DDIM, 50 steps, η = 0", "DDIM 50\nη = 0"),
                ("Cosine + DDIM-50", "Cosine", "DDIM, 50 steps, η = 0 (original plan)", "DDIM 50\nη = 0"),
                ("Linear + DDIM-50 (η=1)", "Linear", "DDIM, 50 steps, η = 1", "DDIM 50\nη = 1"),
                ("Cosine + DDIM-50 (η=1)", "Cosine", "**DDIM, 50 steps, η = 1 (chosen)**", "DDIM 50\nη = 1"),
                ("Cosine + DDIM-25 (η=1)", "Cosine", "DDIM, 25 steps, η = 1", "DDIM 25\nη = 1")]
        rows = []
        for key, sched, label, _ in pick:
            r = self.m.loc[key]
            rows.append([sched, label, f"{r.fid:.1f}", f"{r.kid_mean:.3f}", f"{r.latency_per_image_s:.3f}",
                         f"{r.speedup_vs_baseline:.0f}×"])
        self.table(["Schedule", "Method", "FID", "KID", "Seconds per image", "Speed-up"], rows)
        m = self.m
        b = m.loc["Linear + DDPM-1000"]
        fig, ax = plt.subplots(figsize=(8, 3.4))
        bars = ax.bar(range(len(pick)), [m.loc[p[0]].fid for p in pick],
                      color=[GREY if p[1] == "Linear" else GREEN for p in pick])
        ax.bar_label(bars, fmt="%.0f", fontsize=8)
        ax.set_xticks(range(len(pick))); ax.set_xticklabels([p[3] for p in pick], fontsize=8)
        ax.set_ylabel("FID (lower is better)")
        self.figure("main_fid", "Quality of each method (grey: linear schedule, green: cosine schedule).", fig)
        self.figure("overview", "Two images per class (columns, in pairs: healthy, early blight, late blight, "
                    "bacterial spot). Rows from top: real photos; linear model with DDPM; cosine model with DDIM, 50 "
                    "steps, η = 0; cosine model with DDIM, 50 steps, η = 1.", src=self.res / "samples" / "overview.png")
        a0, a1 = m.loc["Cosine + DDIM-50"], m.loc["Cosine + DDIM-50 (η=1)"]
        l1 = m.loc["Linear + DDIM-50 (η=1)"]
        eta0 = [m.loc[f"Cosine + DDIM-{s}"].fid for s in (100, 50, 25, 10)]
        self.add("**What this shows**")
        self.bullets([
            f"**Speed:** 50 steps instead of 1000 makes generation about {a1.speedup_vs_baseline:.0f} times faster, "
            f"and 25 steps about {m.loc['Cosine + DDIM-25 (η=1)'].speedup_vs_baseline:.0f} times faster.",
            f"**Quality:** the chosen faster method scores {a1.fid:.1f} against {b.fid:.1f} for the standard one. "
            "It is close, but not equal.",
            f"**Randomness matters:** with η = 0 the cosine model scores {a0.fid:.1f}; with η = 1 it scores "
            f"{a1.fid:.1f}, at the same speed. With η = 0, every step count from 10 to 100 was poor (FID "
            f"{min(eta0):.0f} to {max(eta0):.0f}), and many images have odd colours or dark patches. We did not "
            "test why. A possible reason is that our network is small and briefly trained, and the added "
            "randomness helps to correct its mistakes.",
            f"**Schedule:** at 1000 steps the linear model is better ({b.fid:.1f} against "
            f"{m.loc['Cosine + DDPM-1000'].fid:.1f}). With 50 steps and η = 1 the two are practically tied "
            f"({l1.fid:.1f} and {a1.fid:.1f}). So the speed-up comes from using fewer steps with η = 1, not from "
            "the cosine schedule."])

    def settings(self):
        self.head("Effect of changing the settings")
        self.sub("Number of steps and η")
        fig, ax = plt.subplots(figsize=(6.4, 3.1))
        for e, col in ((0.0, GREY), (0.5, LIGHT), (1.0, DARK)):
            q = self.eta[self.eta.eta == e].sort_values("steps")
            ax.plot(q.steps, q.fid, "o-", c=col, label=f"η = {e:g}")
        ax.set_xlabel("number of steps"); ax.set_ylabel("FID (lower is better)"); ax.legend(loc="center right")
        self.figure("steps_eta", "Cosine model: quality against number of steps for three values of η.", fig)
        piv = self.eta.pivot(index="steps", columns="eta", values="fid")
        self.table(["Steps"] + [f"η = {c:g}" for c in piv.columns],
                   [[s] + [f"{v:.1f}" for v in piv.loc[s]] for s in piv.index])
        e1 = piv[1.0]
        self.add(f"η = 1 gave the best quality at every step count tested. With η = 1, going from 10 to 50 "
                 f"steps improves FID from {e1[10]:.0f} to {e1[50]:.0f}, but doubling again to 100 steps gives "
                 f"almost nothing ({e1[100]:.0f}). **About 50 steps is a good choice.**")
        self.sub("Training length")
        fig, ax = plt.subplots(figsize=(6.4, 3.1))
        for nm, col, lab in (("baseline", GREY, "linear"), ("improved", GREEN, "cosine")):
            q = self.ep[(self.ep.model == nm) & (self.ep.steps == 50)].sort_values("epoch")
            ax.plot(q.epoch, q.fid, "o-", c=col, label=lab)
        ax.set_xlabel("training passes over the data"); ax.set_ylabel("FID"); ax.legend()
        self.figure("training_length", "Quality during training (DDIM, 50 steps, η = 1).", fig)
        p = self.ep[self.ep.steps == 50].pivot(index="epoch", columns="model", values="fid")
        self.table(["Passes", "Linear", "Cosine"],
                   [[e, f"{p.loc[e, 'baseline']:.1f}", f"{p.loc[e, 'improved']:.1f}"] for e in p.index])
        self.add("Quality improves quickly at first and much more slowly after about 50 passes. The cosine model is "
                 "ahead early on; by 100 passes the two are about the same.")
        self.sub("Training settings")
        self.add(f"For each row we retrained the model for {int(self.tr.epochs.iloc[0])} passes (shorter than the "
                 "main models), changing one setting from the starting setup (cosine schedule, learning rate "
                 "0.0002, weight-averaging factor 0.999, network width 32, class hidden 10% of the time). "
                 "Images were generated with DDIM, 50 steps, η = 1.")
        t = self.tr[(self.tr.sampler_steps == 50) & (self.tr.guidance == 1.0)].set_index("tag")
        spec = [("ref_cosine", "Starting setup"), ("linear", "Linear schedule"),
                ("lr1e-4", "Learning rate 0.0001"), ("lr5e-4", "Learning rate 0.0005"),
                ("ema0.99", "Weight-averaging factor 0.99"), ("base24", "Smaller network (width 24)"),
                ("base40", "Larger network (width 40)"), ("pu0.0", "Class never hidden"),
                ("pu0.2", "Class hidden 20% of the time"), ("s0.0", "Cosine offset 0 (instead of 0.008)"),
                ("s0.05", "Cosine offset 0.05")]
        self.table(["Setup", "Network parameters (millions)", "FID"],
                   [[lab, f"{t.loc[k].params_M:.1f}", f"{t.loc[k].fid:.1f}"] for k, lab in spec])
        ref = t.loc["ref_cosine"].fid
        self.bullets([
            f"**Network size had the largest effect:** FID {t.loc['base24'].fid:.0f} (smaller), {ref:.0f} "
            f"(starting), {t.loc['base40'].fid:.0f} (larger). The larger network also took longer to train.",
            f"**Learning rate:** 0.0001 was clearly worse (FID {t.loc['lr1e-4'].fid:.0f}); 0.0005 was slightly "
            f"better than the starting value in this short run ({t.loc['lr5e-4'].fid:.0f}).",
            f"**Schedule:** in short training the cosine model beat the linear one ({ref:.0f} against "
            f"{t.loc['linear'].fid:.0f}).",
            "The other differences are small. Each setup was trained once, so differences of a few points should "
            "be treated as ties.",
            "A weight-averaging factor of 0.9999 was also run, but in such short training it behaves exactly like "
            "0.999, so it tells us nothing and is left out of the table."])
        self.sub("Class guidance")
        self.add("*Guidance* pushes the image more strongly towards the requested class. A value of 1 means no "
                 "extra push.")
        g = self.tr[self.tr.sampler_steps == 50]

        def val(tag, w):
            return g[(g.tag == tag) & (g.guidance == w)].fid.iloc[0]
        self.table(["Guidance", "FID, class hidden 10% in training", "FID, class never hidden"],
                   [[f"{w:g}", f"{val('ref_cosine', w):.1f}", f"{val('pu0.0', w):.1f}"] for w in (1.0, 2.0, 4.0)])
        self.add("Guidance only works if the class was sometimes hidden during training; otherwise the images "
                 "break down. With η = 1, stronger guidance made FID worse. In a separate test with η = 0 it helped "
                 f"a little (FID {self.gw.fid.iloc[0]:.0f} without guidance, {self.gw.fid.min():.0f} at best), so "
                 "its effect depends on the generation method.")
        self.sub("Keeping pixel values in range")
        c = self.clip[self.clip.steps == 50].set_index("clip_x0").fid
        self.add("At each step the estimated clean image is limited to the valid pixel range. Removing this limit "
                 f"made results far worse (FID {c[False]:.0f} against {c[True]:.0f}; 50 steps, η = 0), so we always "
                 "keep it.")
        self.sub("Generating several images at once")
        lat = self.lat.set_index(["sampler", "steps", "batch"]).latency_per_image_s
        self.table(["Method", "1 image at a time", "16 at a time", "64 at a time"],
                   [[lab] + [f"{lat[(s, n, b)]:.3f}" for b in (1, 16, 64)]
                    for lab, s, n in (("DDPM, 1000 steps", "ddpm", 1000), ("DDIM, 50 steps", "ddim", 50),
                                      ("DDIM, 25 steps", "ddim", 25))])
        self.add("Values are seconds per image. The graphics card is much more efficient when it makes many images "
                 f"together. A single image takes {lat[('ddpm', 1000, 1)]:.1f} s with the standard method and "
                 f"{lat[('ddim', 50, 1)]:.1f} s with 50 steps.")

    def downstream(self):
        self.head("Do the generated images help a classifier?")
        d = self.ds
        self.add("We trained a standard image classifier (ResNet18) to name the disease, and tested it on the real "
                 "test photos. Generated images came from the cosine model (DDIM, 50 steps, η = 1, guidance 2). "
                 "**Accuracy** is the share of correct answers. **Macro-F1** is a score from 0 to 1 that gives each "
                 "class equal importance.")
        self.sub("Planned test: 10% of the real training photos")
        names = ["10% real photos only", "10% real + 2,000 generated", "All real photos (for reference)"]
        self.table(["Training data", "Real", "Generated", "Accuracy", "Macro-F1"],
                   [[n, int(r.n_real), int(r.n_synthetic), f"{r.accuracy:.3f}", f"{r.macro_f1:.3f}"]
                    for n, (_, r) in zip(names, d.iterrows())])
        self.add(f"Generated images **did not help** here: macro-F1 went from {d.macro_f1.iloc[0]:.3f} to "
                 f"{d.macro_f1.iloc[1]:.3f}, a difference about as small as the variation between repeated runs "
                 f"(each result is the average of {int(d.seeds.iloc[0])} runs).")
        self.sub("Extra test: other amounts of real data")
        g = self.grid[self.grid.kind == "real+synth"]
        rows, fr, base, plus = [], sorted(g.real_frac.unique()), [], []
        for f in fr:
            q = g[g.real_frac == f]
            a = q[q.synth_per_class == 0].iloc[0]
            b = q[(q.synth_per_class == 500) & (q.guidance == 2.0)].iloc[0]
            base.append(a.macro_f1); plus.append(b.macro_f1)
            rows.append([f"{f:.0%}", int(a.n_real), f"{a.macro_f1:.3f}", f"{b.macro_f1:.3f}"])
        self.table(["Share of real photos", "Real photos", "Macro-F1, real only", "Macro-F1, real + generated"], rows)
        self.add("These are separate runs from the planned test, so the 10% values differ slightly from the "
                 "table above. That gap is ordinary run-to-run variation.")
        x = np.arange(len(fr))
        fig, ax = plt.subplots(figsize=(6.4, 3.1))
        ax.bar(x - 0.2, base, 0.4, color=GREY, label="real only")
        ax.bar(x + 0.2, plus, 0.4, color=GREEN, label="real + generated")
        ax.set_xticks(x); ax.set_xticklabels([f"{f:.0%} real" for f in fr]); ax.set_ylabel("Macro-F1")
        ax.set_ylim(0, 1.05); ax.legend(loc="lower right")
        self.figure("classifier", "Classifier score with and without generated images.", fig)
        so = self.grid[self.grid.kind == "synthetic-only"].macro_f1.max()
        self.add(f"With very little real data ({fr[0]:.0%}) the score rose sharply, from {base[0]:.2f} to "
                 f"{plus[0]:.2f}. At 5% and 10% the change was small, and at 20% the generated images lowered the "
                 f"score slightly. A classifier trained only on generated images reached {so:.2f}.",
                 "**Important caution:** the image generator was trained on **all** the training photos. In the "
                 "low-data tests, the generated images therefore carry information from real photos that the "
                 "classifier was not given. The large gain at 2% would probably be much smaller if the generator "
                 "had also been limited to 2% of the photos; we did not test this. These numbers show that the "
                 "generated images contain useful class information, **not** that this method solves a real data "
                 "shortage. The test photos were never used to train the generator or the classifier.")

    def bug(self):
        col = self.fix.columns[-1]
        self.head("A problem we found and fixed")
        self.add("Our first trained models produced leaves in wrong colours such as blue, purple and pink. The cause "
                 "was in a part of the network that rescales internal values (called group normalisation). In some "
                 "layers it rescaled every channel separately, which can throw away information about overall "
                 "colour. We changed it so that at least four channels are rescaled together.")
        self.figure("before_fix", "Images from the faulty models.", src=self.res / "samples" / "prefix_example.png")
        self.add("In a direct test with the same network width and 25 training passes (DDIM, 50 steps, η = 0), FID "
                 f"improved from {self.fix[col].iloc[0]:.0f} before the fix to {self.fix[col].iloc[-1]:.0f} after "
                 "it, and most colours looked natural. All other results in this report were produced after the fix.")

    def outcome(self):
        m, d = self.m, self.ds
        b, a0, a1 = m.loc["Linear + DDPM-1000"], m.loc["Cosine + DDIM-50"], m.loc["Cosine + DDIM-50 (η=1)"]
        l1 = m.loc["Linear + DDIM-50 (η=1)"]
        self.head("What worked and what did not")
        self.table(["What we expected", "Result", "Evidence"],
                   [["Fewer steps make generation proportionally faster", "Yes",
                     f"50 steps: {a1.speedup_vs_baseline:.0f}× faster"],
                    ["The faster model is as good as the standard one", "No, slightly worse",
                     f"FID {a1.fid:.1f} against {b.fid:.1f} (with η = 0: {a0.fid:.1f})"],
                    ["The cosine schedule is better than linear with few steps", "No clear benefit after full training",
                     f"η = 1: {a1.fid:.1f} against {l1.fid:.1f}"],
                    ["Generated images help a classifier with 10% real data", "No clear effect",
                     f"Macro-F1 {d.macro_f1.iloc[0]:.3f} to {d.macro_f1.iloc[1]:.3f}"]])

    def limits(self):
        self.head("Limitations")
        self.bullets([
            "Each model was trained only once, so small differences may be due to chance.",
            "FID was measured on a few hundred images, so the values should not be compared with other studies.",
            "The models are small and were trained for a short time on one laptop.",
            "The photos have plain backgrounds and were reduced to 64×64 pixels. Results may not carry over to "
            "photos taken in the field.",
            "Generation settings such as η were compared using the test photos, so the chosen result may be "
            "slightly optimistic.",
            "In the classifier tests the generator had seen all the training photos.",
            "The retraining and classifier experiments used fewer passes or repeats to save time."])

    def conclusion(self):
        b, i = self.m.loc["Linear + DDPM-1000"], self.m.loc["Cosine + DDIM-50 (η=1)"]
        self.head("Conclusion and next steps")
        self.add(f"Using 50 DDIM steps with η = 1 made image generation {i.speedup_vs_baseline:.0f} times faster "
                 f"({b.latency_per_image_s:.2f} s to {i.latency_per_image_s:.3f} s per image) with a small loss of "
                 f"quality (FID {b.fid:.1f} to {i.fid:.1f}). The randomness setting mattered much more than the "
                 "noise schedule.",
                 "Next steps: train longer with a larger network, repeat each experiment several times, and train "
                 "the generator only on the photos the classifier is allowed to see.",
                 "A web application (LeafSynth, built with Streamlit) lets a user generate images, compare the two "
                 "models and download a set of generated images.")
        self.head("References")
        self.add("\n".join(f"{n}. {r}" for n, r in enumerate([
            "Ho, Jain and Abbeel. Denoising Diffusion Probabilistic Models. 2020.",
            "Song, Meng and Ermon. Denoising Diffusion Implicit Models. 2021.",
            "Nichol and Dhariwal. Improved Denoising Diffusion Probabilistic Models. 2021.",
            "Ho and Salimans. Classifier-Free Diffusion Guidance. 2022.",
            "Heusel et al. GANs Trained by a Two Time-Scale Update Rule (introduces FID). 2017.",
            "Binkowski et al. Demystifying MMD GANs (introduces KID). 2018.",
            "Hughes and Salathé. An open access repository of images on plant health (PlantVillage). 2015.",
            "He et al. Deep Residual Learning for Image Recognition. 2016."], 1)))

    # ------------------------------------------------------------- build
    def build(self):
        self.load()
        for part in (self.title, self.summary, self.problem, self.compare, self.dataset, self.method, self.measures,
                     self.main_results, self.settings, self.downstream, self.bug, self.outcome, self.limits,
                     self.conclusion):
            part()
        md = "\n".join(self.md)
        (self.out / "LeafSynth_Report.md").write_text(md, encoding="utf-8")
        self.to_html(md)

    def to_html(self, md):
        import markdown
        store = []

        def protect(m):
            store.append(m.group(0)); return f"@@MATH{len(store) - 1}@@"
        safe = re.sub(r"\$\$.+?\$\$", protect, md, flags=re.S)
        safe = re.sub(r"(?<![\\$])\$[^$\n]+?\$", protect, safe)
        body = markdown.markdown(safe, extensions=["tables", "sane_lists"])
        body = re.sub(r"@@MATH(\d+)@@", lambda m: store[int(m.group(1))], body)

        def embed(m):
            p = self.out / m.group(1)
            return f'src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}"'
        body = re.sub(r'src="(figures/[^"]+)"', embed, body)
        css = """body{font-family:Segoe UI,Helvetica,Arial,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;
        color:#1b2e1d;line-height:1.55}h1{color:#1b5e20;border-bottom:3px solid #2e7d32;padding-bottom:.3rem}
        h2{color:#1b5e20;margin-top:2rem;border-bottom:1px solid #c8e6c9}h3{color:#2e7d32}
        table{border-collapse:collapse;margin:1rem 0;font-size:.85rem;width:100%}
        th,td{border:1px solid #c8e6c9;padding:.3rem .6rem;text-align:left}th{background:#e8f5e9}
        img{max-width:100%;max-height:420px;display:block;margin:1rem auto .3rem}
        @media print{h2,h3{break-after:avoid}img,table,p:has(img){break-inside:avoid}p:has(img){break-after:avoid}}"""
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
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--virtual-time-budget=20000", f"--print-to-pdf={Path(pdf_path).resolve()}",
                    Path(html_path).resolve().as_uri()], capture_output=True, text=True, timeout=180)
    return Path(pdf_path).exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--ckpt_dir", default="checkpoints", help="unused; kept for run_all compatibility")
    ap.add_argument("--out", default="report")
    ap.add_argument("--no_pdf", action="store_true")
    a = ap.parse_args()
    r = Report(a.results_dir, a.data, a.out)
    r.build()
    print(f"wrote {r.out / 'LeafSynth_Report.md'} and .html")
    if not a.no_pdf:
        pdf = r.out / "LeafSynth_Report.pdf"
        try:
            pdf.unlink(missing_ok=True)
        except PermissionError:
            raise SystemExit("PDF not written: close it in your PDF viewer and run again")
        print("PDF written" if to_pdf(r.out / "LeafSynth_Report.html", pdf) else "PDF not written")


if __name__ == "__main__":
    main()
