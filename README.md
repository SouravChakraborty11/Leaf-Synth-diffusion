# 🌿 LeafSynth — Accelerating Class-Conditional Diffusion for Synthetic Crop-Disease Images

**Accelerating Class-Conditional Diffusion Models for Synthetic Crop Disease Image Generation using DDIM Sampling and Cosine Noise Scheduling**

**Author:** Sourav Chakraborty (Reg. No. 2548050), M.Sc. Data Science, Christ University · GenAI assignment · MIT licence

---

## Overview

Plant-disease classifiers need many labelled leaf photos, but images of specific diseases are scarce. **LeafSynth** generates realistic, *class-conditional* tomato-leaf images (Healthy, Early blight, Late blight, Bacterial spot) with a diffusion model implemented **from scratch in PyTorch** (no `diffusers`), and makes it practical to run by cutting sampling cost by an order of magnitude.

| Phase | Deliverable | Where |
|---|---|---|
| 1 | Comparative study: Transformer vs GAN vs VAE vs Diffusion | [Word](report/Phase1_Comparative_Study.docx) · [`markdown`](report/phase1_comparative_study.md) |
| 2 | Chosen limitation (1000-step sampling) and fix (cosine schedule + DDIM) with full maths | [Word](report/Phase2_Proposal.docx) · [`markdown`](report/phase2_proposal.md) |
| 3 | Baseline vs improved model: FID, KID, latency, ablation, downstream test | `src/`, `results/` |
| 4 | Streamlit web app **LeafSynth** | `app/` |

## The problem and the fix

* **Problem:** DDPM generates an image with `T = 1000` *sequential* UNet evaluations → slow, unusable on cheap hardware.
* **Fix A – cosine noise schedule** (Nichol & Dhariwal 2021): `ᾱ_t = f(t)/f(0)`, `f(t) = cos²((t/T+s)/(1+s)·π/2)`, `s = 0.008`. Even signal-to-noise decay → every timestep is informative.
* **Fix B – DDIM sampling** (Song et al. 2021): reuse the trained network on a sub-sequence of 10–100 timesteps with η = 1 (measured to be far better than deterministic η = 0 here), plus x̂₀ clipping and classifier-free guidance.

| | Schedule | Sampler | Net evals / image |
|---|---|---|---|
| **Baseline** | linear (1e-4 → 0.02) | DDPM ancestral | 1000 |
| **Improved** | cosine (s = 0.008) | DDIM (η = 1) | 25 / 50 |

## Architecture

```mermaid
flowchart LR
    subgraph Data
      K[(Kaggle PlantVillage)] --> D[data.py: match tomato folders, 64x64, 90/10 split, cache .pt]
    end
    subgraph Training
      D -->|train split| T1[train.py linear schedule] --> B[(baseline.pt)]
      D -->|train split| T2[train.py cosine schedule] --> I[(improved.pt)]
    end
    subgraph Evaluation
      B --> E[evaluate.py: FID, KID, latency, ablation]
      I --> E
      D -->|test split| E
      I --> DS[downstream.py: ResNet18 10% real vs +synthetic]
      E --> R[(results/)]
      DS --> R
    end
    subgraph App
      HF[(Hugging Face Hub)] --> A[Streamlit LeafSynth]
      B --> HF
      I --> HF
      R --> A
    end
```

**Model** (`src/unet.py`): class-conditional UNet, ≈24 M parameters, 5 resolution levels (64→4) — sinusoidal time embedding, residual blocks with GroupNorm/SiLU, self-attention at 16×16 and in the bottleneck, class embedding with a *null* class (10 % label dropout) for classifier-free guidance. **Training** (`src/train.py`): ε-prediction MSE, T = 1000, Adam, EMA 0.999, fp16 autocast + GradScaler (fits a free Colab T4). Checkpoints embed their config so the app can rebuild the model.

## Repository layout

```
leafsynth-diffusion/
├── src/            data.py  unet.py  schedules.py  diffusion.py  train.py  evaluate.py  downstream.py
├── app/            Home.py  utils.py  pages/ (Generate, Compare, Benchmarks, Dataset_Builder, Method)
├── notebooks/      train_on_colab.ipynb
├── report/         LeafSynth_Report.docx  Phase1_Comparative_Study.docx  Phase2_Proposal.docx
├── results/        metrics.csv, downstream.csv, plots, sample grids (committed)
├── scripts/        download_data.sh  hf_upload.py  update_readme.py
└── .streamlit/     config.toml (green theme)
```

## Train locally on your own GPU (recommended) and generate the report

Tested target: an 8 GB laptop GPU (RTX 4060). **Plug the laptop in and set Windows power mode to *Best performance*** — on battery the GPU is power-capped and runs several times slower.

```bash
pip install -r requirements-train.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # CUDA build of PyTorch
# Dataset: download PlantVillage from Kaggle (https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset),
# unzip anywhere, then point --raw_data at the folder (class folders are found recursively).
python -m src.run_all --raw_data D:/datasets/plantvillage --preset standard
```

One command runs everything and is **resumable** (re-run it after an interruption): dataset cache → train baseline and improved models → main evaluation → hyperparameter studies → downstream experiments → **report**.

| Preset | Epochs (main / sweep) | Time on an RTX 4060 Laptop GPU, plugged in |
|---|---|---|
| `quick` | 30 / 10 | shorter than `standard` (not timed) |
| `standard` | 100 / 25 | roughly 4-5 h (estimated from the run below) |
| `full` | 200 / 40 | considerably longer (not timed) |

The committed results took about 4 h with 20-epoch sweeps, 2 classifier seeds and a smaller downstream grid:

```bash
python -m src.run_all --raw_data <PlantVillage folder> --preset standard --sweep_epochs 20 --ds_seeds 2     --stages data train evaluate sweep_sampler sweep_epochs sweep_latency sweep_train downstream
python -m src.downstream --grid --seeds 2 --grid_synth 0 500 --grid_guidance 1.0 2.0
python -m src.report
```

Hyperparameter studies (`src/sweep.py`, `src/downstream.py --grid`): DDIM steps (linear vs cosine), η, guidance scale, x̂₀ clipping, training length (snapshots), batch size/latency/memory, learning rate, EMA decay, network width, label-dropout rate, cosine offset *s*, and the downstream grid (real fraction × synthetic amount × guidance, synthetic-only).

The report is written to `report/LeafSynth_Report.docx` (plus `.md`, and `.pdf` if Microsoft Word is installed). Regenerate any time with `python -m src.report`; tables and numbers are read from `results/`, and the explanations were written for the committed results. Run a single stage with e.g. `python -m src.run_all --stages sweep_train report`.

## Train on Google Colab (free T4) — alternative

1. Push this repo to GitHub (see below), then open `notebooks/train_on_colab.ipynb` in Colab (*File → Open notebook → GitHub*). Set **Runtime → T4 GPU**.
2. Edit the first code cell (GitHub user, HF repo, epochs) and run all cells. They: clone the repo → download PlantVillage with your `kaggle.json` → train baseline & improved → evaluate → downstream → upload checkpoints to the Hugging Face Hub → push `results/` to GitHub.

Or manually:

```bash
pip install -r requirements-train.txt
bash scripts/download_data.sh data                       # needs ~/.kaggle/kaggle.json
python -m src.train --schedule linear --name baseline --epochs 150
python -m src.train --schedule cosine --name improved --epochs 150
python -m src.evaluate --n_images 1000
python -m src.downstream --synth_per_class 500
python scripts/update_readme.py                          # refresh the tables below
python scripts/hf_upload.py upload --repo YOUR_HF_USER/leafsynth-diffusion
```

Dataset handling: class folders are found **recursively by normalised name** (lowercase, letters only — so `Tomato___Early_blight` and `Tomato_Early_blight` both match), preferring the `color/` variant; images are resized to 64×64 RGB, split 90/10 per class with seed 42 and cached as a uint8 tensor. Diffusion models only see the train split; FID/KID use the held-out test split.

## Run the app locally

```bash
pip install -r requirements.txt
# the two trained models are included in checkpoints/; to fetch them from the Hub instead:
python scripts/hf_upload.py download --repo YOUR_HF_USER/leafsynth-diffusion     # -> checkpoints/
streamlit run app/Home.py
```

Without checkpoints the app starts in **demo mode** and shows whatever is in `results/`. GPU/CPU is auto-detected; on CPU image counts are capped, DDIM-25 is the default and DDPM-1000 shows a slowness warning.

Environment variables: `LEAFSYNTH_HF_REPO` (Hub repo to download checkpoints from on first run), `LEAFSYNTH_CKPT_DIR`, `LEAFSYNTH_RESULTS_DIR`.

## Results

> Measured on an RTX 4060 Laptop GPU (100 epochs per model, one seed). Tables are filled from `results/` by `python scripts/update_readme.py`. Full analysis: [`report/LeafSynth_Report.docx`](report/LeafSynth_Report.docx) ([PDF](report/LeafSynth_Report.pdf)).

**Headline:** DDIM with η = 1 and 50 steps is **20× faster** than DDPM-1000 for a modest FID cost (49.3 vs 45.1). Deterministic DDIM (η = 0), the original plan, was much worse (FID ≈ 118 with the cosine model), and the cosine schedule gave no consistent advantage over linear. Synthetic images made no measurable difference in the headline 10 %-real classifier test, With only 2 % real data (119 images) macro-F1 rose from 0.51 to 0.84, but the image generator had been trained on **all** the training photos, so this overstates what synthetic data could do in a real shortage.

### Ablation: quality vs speed

<!-- METRICS:START -->
| Config                 |   FID ↓ |   KID ↓ |   Latency / img (s) |   Single image (s) |   Total N=500 (s) |   Speed-up × |
|:-----------------------|--------:|--------:|--------------------:|-------------------:|------------------:|-------------:|
| Linear + DDPM-1000     |  45.15  |   0.013 |               1.066 |             18.393 |           532.998 |        1     |
| Linear + DDIM-50       |  98.364 |   0.046 |               0.053 |              1.026 |            26.631 |       20.014 |
| Cosine + DDPM-1000     |  51.452 |   0.016 |               1.067 |             19.689 |           533.376 |        0.999 |
| Cosine + DDIM-100      | 118.644 |   0.064 |               0.106 |              1.894 |            53.227 |       10.014 |
| Cosine + DDIM-50       | 118.188 |   0.063 |               0.053 |              0.95  |            26.653 |       19.998 |
| Cosine + DDIM-25       | 118.624 |   0.061 |               0.027 |              0.505 |            13.333 |       39.975 |
| Cosine + DDIM-10       | 138.553 |   0.075 |               0.011 |              0.188 |             5.343 |       99.764 |
| Linear + DDIM-50 (η=1) |  49.892 |   0.018 |               0.053 |              0.997 |            26.685 |       19.974 |
| Cosine + DDIM-50 (η=1) |  49.337 |   0.015 |               0.053 |              0.982 |            26.669 |       19.986 |
| Cosine + DDIM-25 (η=1) |  56.881 |   0.024 |               0.027 |              0.611 |            13.338 |       39.961 |

*Device: NVIDIA GeForce RTX 4060 Laptop GPU.*
<!-- METRICS:END -->

FID/KID are computed against the real held-out test images; latency = batched wall-clock time per image; speed-up = baseline total time ÷ row total time. With a small number of generated images FID is biased upward, so compare rows *relatively*.

![Speed vs quality](results/speed_vs_quality.png)
![Training loss](results/loss_curves.png)

### Downstream: does synthetic data help?

ResNet18 trained on 10 % of the real training images vs. 10 % real + synthetic images from the improved model; evaluated on the real test set.

<!-- DOWNSTREAM:START -->
| Training set            |   # real |   # synthetic |   Test accuracy |   Macro-F1 |
|:------------------------|---------:|--------------:|----------------:|-----------:|
| Real 10% only           |      596 |             0 |          0.8997 |     0.8849 |
| Real 10% + synthetic    |      596 |          2000 |          0.8937 |     0.8786 |
| Real 100% (upper bound) |     5964 |             0 |          0.9872 |     0.9849 |
<!-- DOWNSTREAM:END -->

### Samples (top row: Linear + DDPM-1000, bottom row: Cosine + DDIM-50, η = 1; same label and seed)

![Late blight](results/samples/compare_late_blight.png)

## Create the GitHub repo and push

```bash
cd leafsynth-diffusion
gh repo create leafsynth-diffusion --public --source=. --remote=origin --push
# or, without gh: create an empty repo on github.com, then
git remote add origin https://github.com/YOUR_USER/leafsynth-diffusion.git
git push -u origin main
```

## Deploy on Streamlit Community Cloud

1. `results/`, `requirements.txt` and the two final models are committed, so no extra step is needed. Optionally, to host the models on the Hub: `python scripts/hf_upload.py upload --repo YOUR_HF_USER/leafsynth-diffusion` (use a public model repo, or add `HF_TOKEN` as a secret for a private one).
2. Go to <https://share.streamlit.io> → **Create app** → select your GitHub repo, branch `main`, main file path **`app/Home.py`**.
3. **Advanced settings → Secrets**:
   ```toml
   LEAFSYNTH_HF_REPO = "YOUR_HF_USER/leafsynth-diffusion"
   ```
4. Deploy. On first run the app downloads the checkpoints from the Hub. Streamlit Cloud is CPU-only, so counts are capped and DDIM-25 is the default.

## Limitations

* 64×64 images from a single dataset (PlantVillage: lab-style backgrounds); the synthetic images are not a substitute for field data.
* FID/KID are computed with ImageNet-Inception features on small sample counts; use them for relative comparison.
* Downstream gains depend on the scarcity level and classifier; see `results/downstream.csv` for the exact setup.
* The generator used for the downstream tests was trained on the full training split, including photos hidden from the low-data classifiers.

## References

Ho et al. 2020 (DDPM) · Nichol & Dhariwal 2021 (cosine schedule) · Song et al. 2021 (DDIM) · Ho & Salimans 2022 (classifier-free guidance) · Hughes & Salathé 2015 (PlantVillage).

---
© 2026 Sourav Chakraborty (Reg. No. 2548050), M.Sc. Data Science, Christ University — MIT licence.
