# Accelerating Class-Conditional Diffusion Models for Synthetic Crop Disease Image Generation using DDIM Sampling and Cosine Noise Scheduling

**Project report — LeafSynth**  
**Author:** KISHORE K (RA2612052010004)  
**Generated:** 2026-11-29  
**Hardware / software:** NVIDIA GeForce RTX 4060 Laptop GPU, PyTorch 2.6.0+cu124

This report is generated automatically from the experiment outputs in `results/`; every table, figure and interpretation sentence is computed from those files.


## 1. Abstract

Diffusion models produce high-fidelity, diverse and class-controllable images, but ancestral DDPM sampling needs 1000 sequential network evaluations per image. We implement a class-conditional UNet diffusion model from scratch in PyTorch to synthesise 64×64 tomato-leaf disease images (Healthy, Early blight, Late blight, Bacterial spot; PlantVillage) and accelerate sampling with a cosine noise schedule and DDIM sub-sequence sampling. Against the baseline (linear schedule, DDPM-1000; FID 45.1), the improved model (cosine schedule, DDIM-50 with η=1; FID 49.3) generates images **20.0× faster** (1.07s → 0.05s per image), with FID 9.3 % above the baseline's. We further study how quality and speed change with the number of sampling steps, DDIM η, guidance scale, x̂₀ clipping, training length, learning rate, EMA decay, network width, label-dropout rate and the cosine offset, and test the practical value of the synthetic images by training a plant-disease classifier with scarce real data. The best accelerated configuration measured was **Cosine + DDIM-50 (η=1)** (FID 49.3, 20.0× faster). In the downstream test, synthetic images changed macro-F1 from 0.51 to 0.84 when only 2% of the real training data (119 images) was available, and from 0.885 to 0.879 at the pre-set 10 % level.


## 2. Introduction and motivation

Plant-disease classifiers need many labelled photographs, but images of particular diseases — especially early-stage or rare ones — are costly to collect and annotate. Synthetic images from a class-conditional generative model can augment small datasets. Diffusion models are currently the strongest family for this purpose (stable training, high fidelity, good coverage), but their sampling cost makes them impractical for interactive tools and low-cost hardware. This project asks: **how much of the sampling cost can be removed without hurting quality, and does the resulting synthetic data help a downstream classifier?**

Contributions: (1) a from-scratch class-conditional DDPM/DDIM implementation with classifier-free guidance; (2) a controlled baseline vs. improved comparison with FID, KID and latency; (3) hyperparameter studies; (4) a downstream data-scarcity experiment; (5) the *LeafSynth* Streamlit application.


## 3. Phase 1 — Comparative study of generative architectures


### 1. The four families in one paragraph each

**Transformer (autoregressive).** Models the joint distribution as a product of conditionals, `p(x) = ∏ p(x_i | x_<i)`, and uses self-attention to condition each token on all previous ones (GPT family; for images: Image GPT, DALL·E 1, Parti, VQ-token models). Images must first be tokenised (pixels or VQ codes) and generated one token at a time.

**GAN.** A generator `G(z)` and a discriminator `D(x)` play a minimax game, `min_G max_D E[log D(x)] + E[log(1 − D(G(z)))]`. Generation is a single forward pass of `G` (DCGAN, StyleGAN, BigGAN).

**VAE.** An encoder `q_φ(z|x)` and a decoder `p_θ(x|z)` are trained to maximise the ELBO, `E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))`. Generation decodes a sample `z ~ N(0, I)` in one pass (VAE, β-VAE, VQ-VAE).

**Diffusion.** A fixed forward process gradually adds Gaussian noise; a network is trained to reverse it (DDPM, DDIM, Latent Diffusion/Stable Diffusion). Generation iteratively denoises pure noise over `T` network evaluations.

### 2. Comparison table

| Axis | Transformer (AR) | GAN | VAE | Diffusion |
|---|---|---|---|---|
| **Training stability** | Very stable: plain cross-entropy likelihood, scales predictably. Needs large data/compute. | Least stable: adversarial min-max, oscillation, **mode collapse**, vanishing gradients; needs tricks (spectral norm, R1, two-time-scale LR). | Stable: single, well-behaved ELBO objective. Risk of *posterior collapse* with strong decoders. | Stable: simple regression (MSE on noise), no adversary, no collapse. Slow to converge (many iterations). |
| **Output quality** | High at scale, strong global coherence and text conditioning; token quantisation can cost fine detail. | Very sharp, high-fidelity samples in narrow domains (faces); weaker diversity/coverage. | Blurry, over-smoothed samples (Gaussian likelihood + KL regularisation); good coverage. | State-of-the-art fidelity **and** diversity/coverage; excellent conditioning (class, text) via guidance. |
| **Generation speed** | Slow: sequential, `H·W` (or #tokens) steps; KV-cache helps but cost grows with resolution. | **Fastest**: one forward pass. | **Fast**: one forward pass of the decoder. | **Slowest** (baseline): `T≈1000` sequential network evaluations; mitigated by DDIM / distillation / latent space. |
| **Latent-space interpretability** | No explicit continuous latent; "latent" is the token sequence/hidden states. Controllable through prompts. | Implicit latent `z`; StyleGAN's `W` space is well disentangled and editable, but no encoder (inversion needed). | **Best**: explicit, smooth, low-dimensional latent with an encoder; interpolation and attribute arithmetic work naturally; β-VAE for disentanglement. | Latent is the noise trajectory `x_T`; with DDIM (η=0) the map `x_T → x_0` is deterministic and invertible, enabling interpolation/editing, but it is high-dimensional and not semantically structured. |
| **Likelihood / evaluation** | Exact likelihood. | None (implicit). | Lower bound. | Lower bound (and exact via the probability-flow ODE). |
| **Typical failure mode** | Exposure bias, slow decoding. | Mode collapse, training divergence. | Blurriness. | Slow sampling, compute cost. |

### 3. Discussion by axis

#### Training stability
Likelihood-based models (Transformer, VAE, Diffusion) optimise a fixed, non-adversarial objective, so loss curves are meaningful and training is reproducible. GANs optimise a moving target; the generator and discriminator can fall out of balance, and a perfect discriminator provides no gradient. For a small, domain-specific dataset such as ~6,000 tomato-leaf images this matters: GANs overfit the discriminator quickly and often collapse onto a few leaf appearances, which is precisely what we do *not* want when the generated images are meant to increase the diversity of a training set.

#### Output quality
Diffusion models beat GANs on FID and on distribution coverage (Dhariwal & Nichol, 2021, "Diffusion Models Beat GANs on Image Synthesis"). VAEs trade sharpness for coverage. Autoregressive transformers reach comparable quality but at much larger model/data scale. For plant disease images, fine texture (lesion edges, chlorosis, spots) is the discriminative signal, so blur (VAE) is harmful, and mode collapse (GAN) removes variability.

#### Generation speed
This is the one axis where diffusion loses: one image costs `T` network evaluations. GANs and VAEs need one. Transformers need one per token. Because quality and stability favour diffusion but latency does not, the weakness is the best target for an *engineering/mathematical* improvement — it is not an inherent limit of the model class, as DDIM shows.

#### Latent-space interpretability
VAEs lead, thanks to an explicit encoder and a regularised, continuous latent. StyleGAN offers an excellent *learned* intermediate space. Diffusion's latent is a noise tensor of full image dimensionality; it is not semantically organised, but deterministic samplers make it a consistent code, and class/text conditioning provides *semantic control through the condition* rather than through the latent.

### 4. Decision

For synthetic crop-disease generation we need (i) stable training on a small dataset, (ii) high-fidelity lesion texture, (iii) coverage/diversity so that synthetic images add information, and (iv) explicit class control. **Diffusion** satisfies all four; its single weakness — sampling speed — is well-defined and addressable.

→ **Chosen architecture: class-conditional diffusion model (DDPM).**
→ **Chosen limitation: slow sampling (1000 sequential steps).**
→ See [`phase2_proposal.md`](phase2_proposal.md) for the proposed fix.

### 5. References

1. Goodfellow et al., *Generative Adversarial Nets*, NeurIPS 2014.
2. Kingma & Welling, *Auto-Encoding Variational Bayes*, ICLR 2014.
3. Vaswani et al., *Attention Is All You Need*, NeurIPS 2017.
4. Ho, Jain & Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020.
5. Song, Meng & Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021.
6. Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, ICML 2021.
7. Dhariwal & Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021.
8. Ho & Salimans, *Classifier-Free Diffusion Guidance*, 2022.
9. Karras et al., *A Style-Based Generator Architecture for GANs*, CVPR 2019.
10. Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022.


## 4. Phase 2 — Chosen architecture, limitation and proposed fix

**Architecture:** class-conditional denoising diffusion (DDPM). **Limitation:** sampling needs `T = 1000` sequential UNet evaluations. **Fix:** (A) cosine noise schedule, (B) DDIM sampling on a sub-sequence of timesteps.

### Denoising diffusion

Forward process with $\alpha_t = 1-\beta_t$, $\bar\alpha_t=\prod_{s\le t}\alpha_s$:

$$q(x_t\mid x_0)=\mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\;(1-\bar\alpha_t)\mathbf I\big),\qquad x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$$

Training objective (ε-prediction, label dropout $p=0.1$ replaces $c$ by a null token $\varnothing$):

$$\mathcal L=\mathbb E_{x_0,t,\epsilon,c}\,\big\|\epsilon-\epsilon_\theta(x_t,t,c)\big\|^2$$

Ancestral (DDPM) sampling:

$$x_{t-1}=\frac1{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t,c)\Big)+\sigma_t z$$

### The limitation

Every step consumes the previous step's output, so latency ≈ $T\cdot t_{\text{UNet}}$ and cannot be parallelised over time. GANs and VAEs need a single pass. Merely using fewer steps with the ancestral sampler fails because its update assumes a small step $t\to t-1$.

### Fix A — cosine schedule

$$\bar\alpha_t=\frac{f(t)}{f(0)},\quad f(t)=\cos^2\!\Big(\frac{t/T+s}{1+s}\cdot\frac\pi2\Big),\quad \beta_t=1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}\;(\le 0.999),\quad s=0.008$$

The linear schedule drives the signal-to-noise ratio to ≈0 early, wasting the last part of the chain (Figure 1). The cosine schedule decays $\bar\alpha_t$ gradually, so each retained timestep was expected to carry useful denoising work (Section on results reports whether this held).


![Linear vs cosine noise schedules (Figure 1)](figures/schedules.png)

*Figure: Linear vs cosine noise schedules (Figure 1)*


**Interpretation**

- Linear: ᾱ falls below 0.01 at t≈673 (of 1000) and below 1e-4 at t≈954, so the last ≈327 steps operate on almost pure noise.
- Cosine: ᾱ falls below 0.01 only at t≈935, i.e. the useful denoising range is spread over almost the whole chain.

### Fix B — DDIM sampling

Because $\mathcal L$ depends only on the marginals $q(x_t|x_0)$, a family of non-Markovian reverse processes shares the same trained network. With $\hat x_0=(x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta)/\sqrt{\bar\alpha_t}$, a jump between any timesteps $\tau_i>\tau_{i-1}$ is

$$x_{\tau_{i-1}}=\sqrt{\bar\alpha_{\tau_{i-1}}}\,\hat x_0+\sqrt{1-\bar\alpha_{\tau_{i-1}}-\sigma_{\tau_i}^2}\;\epsilon_\theta(x_{\tau_i},\tau_i,c)+\sigma_{\tau_i}z,\qquad \sigma_{\tau_i}=\eta\sqrt{\tfrac{1-\bar\alpha_{\tau_{i-1}}}{1-\bar\alpha_{\tau_i}}}\sqrt{1-\tfrac{\bar\alpha_{\tau_i}}{\bar\alpha_{\tau_{i-1}}}}$$

$\eta=1$ recovers DDPM and $\eta=0$ is deterministic. Using $S$ uniformly spaced steps gives a theoretical speed-up of $T/S$. We clip $\hat x_0$ to $[-1,1]$. **Classifier-free guidance:** $\tilde\epsilon=\epsilon_\theta(x_t,t,\varnothing)+w\,(\epsilon_\theta(x_t,t,c)-\epsilon_\theta(x_t,t,\varnothing))$.


## 5. Dataset

**PlantVillage** (Hughes & Salathé, 2015; Kaggle distribution) is a collection of leaf photographs taken on a uniform background, labelled by plant species and disease. We use the *tomato* subset restricted to four classes: **Healthy, Early blight, Late blight, Bacterial spot**. Class folders are located recursively by *normalised name* (lower-case, letters only), so both `Tomato___Early_blight` and `Tomato_Early_blight` match, and the `color/` variant is preferred over `grayscale/` and `segmented/`. Images are resized to **64×64 RGB**, split per class into a fixed **90 % train / 10 % test** set (seed 42), and cached as a uint8 tensor. The diffusion models and the classifier are trained on the train split only; FID/KID and classifier accuracy are measured against the held-out real test split.

| Class          |   Train |   Test |   Total |
|:---------------|--------:|-------:|--------:|
| Healthy        |    1432 |    159 |    1591 |
| Early blight   |     900 |    100 |    1000 |
| Late blight    |    1718 |    191 |    1909 |
| Bacterial spot |    1914 |    213 |    2127 |
| **Total**      |    5964 |    663 |    6627 |


![Number of images per class and split](figures/dataset_counts.png)

*Figure: Number of images per class and split*


![Random real training images (rows = classes)](figures/dataset_samples.png)

*Figure: Random real training images (rows = classes)*


**Interpretation**

- The dataset is moderately imbalanced (largest/smallest class ratio 2.13); generated sets in this project are class-balanced by construction.
- With 5964 training images, the 10 % data-scarcity regime used later corresponds to ≈596 real images.


## 6. Implementation

**Network** (`src/unet.py`, from scratch): class-conditional UNet; sinusoidal time embedding → MLP; GroupNorm with at least 4 channels per group; class embedding with an extra *null* class; residual blocks (GroupNorm, SiLU, dropout) with the time+class embedding added in every block; 5 resolution levels (64→32→16→8→4, channel multipliers 1-2-4-8-8, base 32); multi-head self-attention at 16×16 and in the bottleneck; skip connections. **Training** (`src/train.py`): ε-prediction MSE, T=1000, Adam with 500-step warm-up and gradient clipping 1.0, horizontal-flip augmentation, EMA weights, fp16 mixed precision with GradScaler. **Sampling** (`src/diffusion.py`): DDPM ancestral and DDIM (configurable steps, η, x̂₀ clipping) with classifier-free guidance.

| Model    | Schedule   |   Params (M) |   Epochs |   Batch |     LR |   EMA |   Label dropout |   Steps trained |
|:---------|:-----------|-------------:|---------:|--------:|-------:|------:|----------------:|----------------:|
| baseline | linear     |         23.9 |      100 |      64 | 0.0002 | 0.999 |             0.1 |            9300 |
| improved | cosine     |         23.9 |      100 |      64 | 0.0002 | 0.999 |             0.1 |            9300 |

The baseline and the improved model use the *same* seed, data, architecture, hyperparameters and training budget; **only the noise schedule differs.**

**Evaluation protocol.** *FID* and *KID* (Inception-v3 pool features, `torchmetrics`) compare generated images to the real held-out test images. *Latency per image* is the batched wall-clock time of generating N images divided by N (with CUDA synchronisation); *single-image latency* uses batch size 1; *speed-up* is the baseline's total time divided by the row's total time. Generated sets are class-balanced and use identical seeds across configurations.


## 7. A problem found during the work: normalisation and colour shift

The first full training run produced leaves in clearly wrong colours (blue, purple, pink, neon yellow) with both schedules. The cause was the GroupNorm helper: it chose 32 groups for 32-channel layers, i.e. **one channel per group** (instance normalisation), including the layer just before the output. That removes the mean of every channel, which carries colour information. A width study run with the faulty code pointed to it: FID was lower where each group held more channels (that comparison also changes model size, so the direct test is the fixed run in the last row). The fix requires at least 4 channels per group. All other results in this report were produced **after** the fix.

| Run (25 epochs, cosine, DDIM-50, eta=0, N=300)   |   Min. channels per group |   FID |
|:-------------------------------------------------|--------------------------:|------:|
| Faulty code, width 32                            |                         1 | 256   |
| Faulty code, width 24                            |                         3 | 217.2 |
| Faulty code, width 40                            |                         5 | 163.1 |
| Fixed code, width 32                             |                         4 | 186.4 |

![Samples before the fix](figures/prefix_example.png)

*Figure: samples from the faulty models, Late blight (top: linear, DDPM-1000; bottom: cosine, DDIM-50).*


## 8. Main results: baseline vs improved

| Configuration          |   FID ↓ |   KID ↓ |   Latency/img (s) |   Single image (s) |   Total, N=500 (s) |   Speed-up × |
|:-----------------------|--------:|--------:|------------------:|-------------------:|-------------------:|-------------:|
| Linear + DDPM-1000     |  45.15  |   0.013 |             1.066 |             18.393 |            532.998 |        1     |
| Linear + DDIM-50       |  98.364 |   0.046 |             0.053 |              1.026 |             26.631 |       20.014 |
| Cosine + DDPM-1000     |  51.452 |   0.016 |             1.067 |             19.689 |            533.376 |        0.999 |
| Cosine + DDIM-100      | 118.644 |   0.064 |             0.106 |              1.894 |             53.227 |       10.014 |
| Cosine + DDIM-50       | 118.188 |   0.063 |             0.053 |              0.95  |             26.653 |       19.998 |
| Cosine + DDIM-25       | 118.624 |   0.061 |             0.027 |              0.505 |             13.333 |       39.975 |
| Cosine + DDIM-10       | 138.553 |   0.075 |             0.011 |              0.188 |              5.343 |       99.764 |
| Linear + DDIM-50 (η=1) |  49.892 |   0.018 |             0.053 |              0.997 |             26.685 |       19.974 |
| Cosine + DDIM-50 (η=1) |  49.337 |   0.015 |             0.053 |              0.982 |             26.669 |       19.986 |
| Cosine + DDIM-25 (η=1) |  56.881 |   0.024 |             0.027 |              0.611 |             13.338 |       39.961 |

*Device: NVIDIA GeForce RTX 4060 Laptop GPU. "Linear" rows use the baseline network, "Cosine" rows the improved network; DDIM rows are deterministic (η = 0) unless marked η=1.*

![Speed vs quality](figures/speed_vs_quality.png)

*Figure: FID against latency per image (log scale); grey = linear-trained, green = cosine-trained (η=1 points at 50 steps nearly coincide).*


![Training loss of the baseline (linear) and improved (cosine) model](figures/loss_curves.png)

*Figure: Training loss of the baseline (linear) and improved (cosine) model*

![Real and generated images](figures/overview.png)

*Figure: two images per class (columns: Healthy, Early blight, Late blight, Bacterial spot). Rows: real test images, Linear + DDPM-1000, Cosine + DDIM-50 (η=0), Cosine + DDIM-50 (η=1).*

![bacterial_spot](figures/compare_bacterial_spot.png)

*Bacterial spot — top row: Linear + DDPM-1000, bottom row: Cosine + DDIM-50, η=1 (same label and seed).*

![early_blight](figures/compare_early_blight.png)

*Early blight — top row: Linear + DDPM-1000, bottom row: Cosine + DDIM-50, η=1 (same label and seed).*

![healthy](figures/compare_healthy.png)

*Healthy — top row: Linear + DDPM-1000, bottom row: Cosine + DDIM-50, η=1 (same label and seed).*

![late_blight](figures/compare_late_blight.png)

*Late blight — top row: Linear + DDPM-1000, bottom row: Cosine + DDIM-50, η=1 (same label and seed).*


**Interpretation**

- **Cosine + DDIM-50**: 20.0× faster in total time (0.053s vs 1.066s per image); FID 118.2 (+161.8 %, worse than the baseline's 45.1); KID 0.0625 vs 0.0130.
- **Cosine + DDIM-25**: 40.0× faster in total time (0.027s vs 1.066s per image); FID 118.6 (+162.7 %, worse than the baseline's 45.1); KID 0.0613 vs 0.0130.
- **Cosine + DDIM-10**: 99.8× faster in total time (0.011s vs 1.066s per image); FID 138.6 (+206.9 %, worse than the baseline's 45.1); KID 0.0751 vs 0.0130.
- **Cosine + DDIM-50 (η=1)**: 20.0× faster in total time (0.053s vs 1.066s per image); FID 49.3 (+9.3 %, worse than the baseline's 45.1); KID 0.0155 vs 0.0130.
- **Cosine + DDIM-25 (η=1)**: 40.0× faster in total time (0.027s vs 1.066s per image); FID 56.9 (+26.0 %, worse than the baseline's 45.1); KID 0.0237 vs 0.0130.
- **DDIM alone** (Linear + DDIM-50) reaches FID 98.4; adding the cosine schedule (Cosine + DDIM-50) gives 118.2 (+20.2 %) — at 50 steps the schedule gives no FID gain.
- **Schedule alone** (Cosine + DDPM-1000) FID 51.5 vs 45.1 for linear at identical sampling cost.
- Measured batched speed-up of DDIM-50 is 20.0× against an ideal T/S of 20× (100 % of ideal); single-image latency is 0.95s vs 18.39s for the baseline (19.4×).
- **Sampler noise, linear model, 50 steps:** FID 98.4 with η=0 and 49.9 with η=1 at the same cost.
- **Sampler noise, cosine model, 50 steps:** FID 118.2 with η=0 and 49.3 with η=1 at the same cost.
- **Plan versus outcome.** The proposal planned deterministic DDIM (η=0); measured at 50 steps it gave FID 118.2, against 49.3 with η=1, so the stochastic setting is adopted for the improved model. Cosine minus linear FID at matched samplers: DDPM-1000 +6.3, DDIM-50 +19.8, DDIM-50 (η=1) -0.6 (negative favours cosine); the cosine schedule gave no consistent advantage in these runs. 
- The two models are separate training runs with one seed each, and FID uses only 500 generated images (biased upward), so differences of a few percent should not be over-interpreted.


## 9. Hyperparameter study A — sampler settings (no retraining)

### A1. Number of DDIM steps, linear vs cosine


![FID/KID vs number of DDIM steps for both schedules](figures/a1_steps.png)

*Figure: FID/KID vs number of DDIM steps for both schedules*

|   Steps |   FID linear |   FID cosine |   Latency cosine (s/img) |
|--------:|-------------:|-------------:|-------------------------:|
|       5 |      202.88  |      197.767 |                    0.005 |
|      10 |      146.102 |      148.9   |                    0.011 |
|      25 |      111.409 |      130.082 |                    0.027 |
|      50 |      107.87  |      129.705 |                    0.053 |
|     100 |      103.457 |      129.75  |                    0.107 |
|     250 |      101.867 |      130.466 |                    0.267 |


**Interpretation**

- baseline (linear): best FID 101.9 at S=250; within 10 % of best from S=25 onward.
- improved (cosine): best FID 129.7 at S=50; within 10 % of best from S=25 onward.
- At the smallest budget (S=5) FID is 202.9 (linear) vs 197.8 (cosine); there is no meaningful difference between the schedules.

### A2. DDIM stochasticity η


![FID vs η for several step budgets](figures/a2_eta.png)

*Figure: FID vs η for several step budgets*

|    η |      10 |      25 |      50 |     100 |
|-----:|--------:|--------:|--------:|--------:|
| 0    | 148.9   | 130.082 | 129.705 | 129.75  |
| 0.25 | 149.236 | 118.116 | 117.695 | 118.722 |
| 0.5  | 132.491 | 103.434 |  95.028 |  93.272 |
| 1    |  93.719 |  64.008 |  57.077 |  56.584 |


**Interpretation**

- S=10: best η=1 (FID 93.7); η=0 → 148.9, η=1 → 93.7.
- S=25: best η=1 (FID 64.0); η=0 → 130.1, η=1 → 64.0.
- S=50: best η=1 (FID 57.1); η=0 → 129.7, η=1 → 57.1.
- S=100: best η=1 (FID 56.6); η=0 → 129.8, η=1 → 56.6.
- FID(η=1) − FID(η=0) is -55.2 at S=10 and -73.2 at S=100: stochastic sampling (η=1) gives better FID at both budgets.

### A3. Classifier-free guidance scale w


![Effect of guidance scale on FID and diversity](figures/a3_guidance.png)

*Figure: Effect of guidance scale on FID and diversity*

|   w |   FID ↓ |   KID ↓ |   Diversity |   Latency/img (s) |
|----:|--------:|--------:|------------:|------------------:|
| 1   | 129.705 |   0.063 |      70.173 |             0.053 |
| 1.5 | 123.663 |   0.057 |      69.203 |             0.112 |
| 2   | 122.057 |   0.054 |      67.965 |             0.112 |
| 3   | 118.208 |   0.052 |      65.129 |             0.112 |
| 5   | 119.576 |   0.052 |      59.356 |             0.112 |


**Interpretation**

- FID is lowest at w=3 (FID 118.2); w=1 is plain conditional sampling.
- Intra-class diversity decreases with w (70.2 → 59.4); the classic guidance trade-off (class adherence vs diversity) is visible.
- Guidance with w≠1 costs two network passes per step: latency 0.053s → 0.112s per image.

### A4. x̂₀ clipping


![FID with and without x̂₀ clipping](figures/a4_clip.png)

*Figure: FID with and without x̂₀ clipping*


**Interpretation**

- S=10: clip 148.9 vs no clip 356.2.
- S=25: clip 130.1 vs no clip 352.0.
- S=50: clip 129.7 vs no clip 347.1.


## 10. Hyperparameter study B — training length


![FID of EMA checkpoints during training (DDIM-50 and DDIM-10, η=1)](figures/b_epochs.png)

*Figure: FID of EMA checkpoints during training (DDIM-50 and DDIM-10, η=1)*

|   epoch |   FID linear (DDIM-50) |   FID cosine (DDIM-50) |
|--------:|-----------------------:|-----------------------:|
|      10 |                141.93  |                119.693 |
|      25 |                 77.062 |                 67.786 |
|      50 |                 64.363 |                 57.994 |
|      75 |                 60.352 |                 57.097 |
|     100 |                 57.468 |                 57.077 |


**Interpretation**

- DDIM-50, baseline: FID 141.9 at epoch 10 → 57.5 at epoch 100; still improving at the last checkpoint.
- DDIM-50, improved: FID 119.7 at epoch 10 → 57.1 at epoch 100; levelled off (less than 2 % change since epoch 75).
- DDIM-10, baseline: FID 187.4 at epoch 10 → 88.3 at epoch 100; levelled off (less than 2 % change since epoch 75).
- DDIM-10, improved: FID 146.5 at epoch 10 → 93.7 at epoch 100; best at epoch 25.


## 11. Hyperparameter study C — batch size, latency and memory


![Per-image latency and throughput vs batch size](figures/c_latency.png)

*Figure: Per-image latency and throughput vs batch size*

| Config    |   bs=1 |    bs=4 |   bs=16 |   bs=64 |
|:----------|-------:|--------:|--------:|--------:|
| DDIM-10   |  0.262 |   0.056 |   0.017 |   0.01  |
| DDIM-100  |  2.469 |   0.508 |   0.111 |   0.1   |
| DDIM-25   |  0.641 |   0.166 |   0.029 |   0.025 |
| DDIM-50   |  1.018 |   0.281 |   0.071 |   0.05  |
| DDPM-1000 | 18.481 |   –     |   1.182 |   1.005 |

*Seconds per image; – = not measured.*


**Interpretation**

- DDIM-25: per-image latency drops 25.5× from batch 1 to batch 64 — a GPU is under-utilised by a single image.
- DDIM-50: per-image latency drops 20.3× from batch 1 to batch 64 — a GPU is under-utilised by a single image.
- At batch 64, DDIM-25 is 40.0× faster per image than DDPM-1000.
- Peak GPU memory during sampling was at most 0.63 GB.


## 12. Hyperparameter study D — training hyperparameters

Every configuration below is a **separate training run of 20 epochs** (shorter than the main runs) from the same seed and data; one hyperparameter is changed at a time relative to the reference (cosine schedule, lr 2e-4, EMA 0.999, base width 32, label dropout 0.1, cosine s = 0.008). Models are scored with DDIM-50 (η=1, w=1) and DDIM-10. Absolute FIDs are therefore *not comparable* with the main results — only the trends are.


![FID of retrained models, one hyperparameter varied at a time](figures/d_train_sweeps.png)

*Figure: FID of retrained models, one hyperparameter varied at a time*


**Noise schedule**

| Run        | Noise schedule   |   Params (M) |   Final loss |   Train time (s) |   FID DDIM-10 |   FID DDIM-50 |
|:-----------|:-----------------|-------------:|-------------:|-----------------:|--------------:|--------------:|
| ref_cosine | cosine           |         23.9 |       0.0415 |              383 |        90.944 |        71.468 |
| linear     | linear           |         23.9 |       0.0232 |              383 |       116.78  |        82.682 |


**Learning rate**

| Run        |   Learning rate |   Params (M) |   Final loss |   Train time (s) |   FID DDIM-10 |   FID DDIM-50 |
|:-----------|----------------:|-------------:|-------------:|-----------------:|--------------:|--------------:|
| lr1e-4     |          0.0001 |         23.9 |       0.0448 |              384 |       113.481 |        90.661 |
| ref_cosine |          0.0002 |         23.9 |       0.0415 |              383 |        90.944 |        71.468 |
| lr5e-4     |          0.0005 |         23.9 |       0.0389 |              384 |        92.568 |        68.035 |


**EMA decay**

| Run        |   EMA decay |   Params (M) |   Final loss |   Train time (s) |   FID DDIM-10 |   FID DDIM-50 |
|:-----------|------------:|-------------:|-------------:|-----------------:|--------------:|--------------:|
| ema0.99    |      0.99   |         23.9 |       0.0415 |              384 |        90.652 |        70.731 |
| ref_cosine |      0.999  |         23.9 |       0.0415 |              383 |        90.944 |        71.468 |
| ema0.9999  |      0.9999 |         23.9 |       0.0415 |              384 |        90.944 |        71.468 |


**Base width**

| Run        |   Base width |   Params (M) |   Final loss |   Train time (s) |   FID DDIM-10 |   FID DDIM-50 |
|:-----------|-------------:|-------------:|-------------:|-----------------:|--------------:|--------------:|
| base24     |           24 |         13.5 |       0.0466 |              296 |       119.824 |       103.778 |
| ref_cosine |           32 |         23.9 |       0.0415 |              383 |        90.944 |        71.468 |
| base40     |           40 |         37.3 |       0.04   |              567 |        83.123 |        64.846 |


**Label dropout**

| Run        |   Label dropout |   Params (M) |   Final loss |   Train time (s) |   FID DDIM-10 |   FID DDIM-50 |
|:-----------|----------------:|-------------:|-------------:|-----------------:|--------------:|--------------:|
| pu0.0      |             0   |         23.9 |       0.0414 |              383 |        90.275 |        71.873 |
| ref_cosine |             0.1 |         23.9 |       0.0415 |              383 |        90.944 |        71.468 |
| pu0.2      |             0.2 |         23.9 |       0.0416 |              383 |        96.856 |        74.683 |


**Cosine offset s**

| Run        |   Cosine offset s |   Params (M) |   Final loss |   Train time (s) |   FID DDIM-10 |   FID DDIM-50 |
|:-----------|------------------:|-------------:|-------------:|-----------------:|--------------:|--------------:|
| s0.0       |             0     |         23.9 |       0.0462 |              383 |        99.46  |        74.565 |
| ref_cosine |             0.008 |         23.9 |       0.0415 |              383 |        90.944 |        71.468 |
| s0.05      |             0.05  |         23.9 |       0.0328 |              379 |        85.467 |        72.532 |


**Interpretation**

- **Noise schedule**: best value schedule=cosine (FID 71.5); reference cosine → 71.5. Spread across the tested values: 11.2 FID (worst schedule=linear).
- **Learning rate**: best value lr=0.0005 (FID 68.0); reference 0.0002 → 71.5. Spread across the tested values: 22.6 FID (worst lr=0.0001).
- **EMA decay**: best value ema=0.99 (FID 70.7); reference 0.999 → 71.5. Spread across the tested values: 0.7 FID (worst ema=0.9999).
- **Base width**: best value base=40 (FID 64.8); reference 32 → 71.5. Spread across the tested values: 38.9 FID (worst base=24). Parameters range 13.5–37.3 M.
- **Label dropout**: best value p_uncond=0.1 (FID 71.5); reference 0.1 → 71.5. Spread across the tested values: 3.2 FID (worst p_uncond=0.2).
- **Cosine offset s**: best value cosine_s=0.008 (FID 71.5); reference 0.008 → 71.5. Spread across the tested values: 3.1 FID (worst cosine_s=0.0).
- With only 10 sampling steps the equal-budget linear model scores FID 116.8 vs 90.9 for cosine.
- Each configuration is a single run scored on 300 images: gaps of only a few FID points (for example between neighbouring EMA, label-dropout or cosine-offset values) should be read as ties.
- EMA decay above the reference gave an identical result: the warm-up rule `min(decay, (1+n)/(10+n))` stays below both values for the whole short run, so these runs do not test the larger decay.

### D7. Label dropout × guidance scale


![Guidance response for models trained with different label-dropout rates](figures/d7_pu_guidance.png)

*Figure: Guidance response for models trained with different label-dropout rates*


**Interpretation**

- Reference model (p=0.1), η=1: FID 71.5 at w=1 → 87.6 at w=4, so extra guidance worsens FID under this sampler (study A3, run with η=0, showed the opposite trend: the effect of guidance depends on the sampler).
- A model trained without label dropout (p=0) has never seen the null label; guidance w>1 is harmful there (FID 71.9 at w=1 → 297.6 at w=4); label dropout is needed for classifier-free guidance.


## 13. Downstream utility — synthetic data for a data-scarce classifier

A ResNet18 (trained from scratch, 64×64, AdamW + one-cycle LR, flip augmentation; mean ± std over seeds) is trained on a stratified fraction of the real training images, optionally plus class-balanced synthetic images from the improved model (DDIM-50, η = 1), and evaluated on the real held-out test set (accuracy and macro-F1).

### Headline experiment

| setup                   |   n_real |   n_synthetic |   accuracy |   accuracy_std |   macro_f1 |   macro_f1_std |
|:------------------------|---------:|--------------:|-----------:|---------------:|-----------:|---------------:|
| Real 10% only           |      596 |             0 |     0.8997 |         0.0068 |     0.8849 |         0.0057 |
| Real 10% + synthetic    |      596 |          2000 |     0.8937 |         0.0068 |     0.8786 |         0.0088 |
| Real 100% (upper bound) |     5964 |             0 |     0.9872 |         0.0023 |     0.9849 |         0.0022 |


**Interpretation**

- Adding 2000 synthetic images changes test accuracy 0.900 → 0.894 (-0.6 pts) and macro-F1 0.885 → 0.879 (-0.6 pts).
- The 100 % real upper bound reaches 0.987 accuracy. The accuracy difference from adding synthetic data is within the seed-to-seed spread, so no measurable effect was found in this setting.

### Grid: real fraction × amount of synthetic data


![Test performance vs number of synthetic images (guidance w=2)](figures/e_downstream_grid.png)

*Figure: Test performance vs number of synthetic images (guidance w=2)*

Macro-F1:

|   Real fraction |   +0/class |   +500/class |
|----------------:|-----------:|-------------:|
|            0.02 |      0.506 |        0.84  |
|            0.05 |      0.851 |        0.868 |
|            0.1  |      0.88  |        0.885 |
|            0.2  |      0.932 |        0.915 |


**Interpretation**

- 2% real (119 images): macro-F1 0.506 → best 0.840 (+500/class, +33.4 pts).
- 5% real (299 images): macro-F1 0.851 → best 0.868 (+500/class, +1.6 pts).
- 10% real (596 images): macro-F1 0.880 → best 0.885 (+500/class, +0.5 pts).
- 20% real (1193 images): macro-F1 0.932 → best 0.932 (+0/class, +0.0 pts).
- Judged against twice the seed-to-seed standard deviation, synthetic data **improved** macro-F1 at real fraction(s): 2%, 5%; **lowered** it at: 20%; made **no measurable difference** at: 10% (only 2 classifier seeds, so this threshold is rough).

### Guidance scale of the synthetic data (10 % real)

|   w |   # synthetic |   Accuracy |   Macro-F1 |
|----:|--------------:|-----------:|-----------:|
|   1 |          2000 |      0.872 |      0.854 |
|   2 |          2000 |      0.899 |      0.885 |


**Interpretation**

- Best guidance for the downstream task: w=2 (macro-F1 0.885); the best scale for classifier utility need not equal the best scale for FID.

### Synthetic-only training (train on synthetic, test on real)

|   w |   # synthetic |   Accuracy |   Macro-F1 |
|----:|--------------:|-----------:|-----------:|
|   1 |          2000 |      0.786 |      0.777 |
|   2 |          2000 |      0.806 |      0.799 |


**Interpretation**

- Best synthetic-only model: accuracy 0.806 vs 0.988 for the 100 % real upper bound — the gap shows how far synthetic images are from replacing real data.


## 14. Outcome of the proposal's hypotheses

| Hypothesis                                                             | Outcome       | Evidence                                                                                                                                       |
|:-----------------------------------------------------------------------|:--------------|:-----------------------------------------------------------------------------------------------------------------------------------------------|
| H1: DDIM-S is about T/S times faster                                   | Supported     | DDIM-50 measured 20.0× (ideal 20×)                                                                                                             |
| H2: Cosine + DDIM-50 is no worse than the baseline                     | Not supported | FID 118.2 (η=0) and 49.3 (η=1) vs 45.1                                                                                                         |
| H3: at few steps the cosine model beats the linear model               | Not supported | cosine − linear FID at 50 steps: +19.8 (η=0), -0.6 (η=1), main models at 100 epochs; cosine was ahead after shorter training (studies B and D) |
| H4: 10 % real + synthetic beats 10 % real                              | Not supported | macro-F1 0.885 → 0.879                                                                                                                         |
| H4 at a scarcer setting (2% real, from the grid; not the pre-set test) | Supported     | macro-F1 0.506 → 0.840                                                                                                                         |

Why deterministic sampling lagged so far behind stochastic sampling here was not isolated. One plausible explanation is that the small, briefly trained network makes systematic prediction errors that a deterministic trajectory accumulates and that injected noise partly corrects; testing it would need longer training.


## 15. Discussion, limitations and threats to validity

- **Single training seed.** Each diffusion model was trained once per configuration; differences of a few percent in FID are within plausible seed-to-seed variation.
- **Small-sample FID/KID.** Metrics use a few hundred to ~1000 generated images and ~660 real test images; FID is biased upward at such sizes and the Inception features are ImageNet-trained. Rankings are meaningful; absolute values are not comparable with published FIDs.
- **Shortened sweep training.** Hyperparameter-sweep models are trained for fewer epochs than the main models, so a hyperparameter that helps early convergence (e.g. a larger learning rate) may not be best at convergence.
- **Dataset.** PlantVillage images are lab-style leaves on uniform backgrounds at 64×64; synthetic images do not substitute for field data, and downstream gains are measured on the same distribution.
- **Latency is hardware-specific.** Timings are for the GPU listed above and include fp16 autocast; relative speed-ups are more transferable than absolute seconds.
- **Sampler selection.** Sampler settings were compared on the same test split used for the final tables (there is no separate validation split), so best-row figures are mildly optimistic.
- **Linear-vs-cosine comparison.** Each row pairing a schedule with a sampler uses the network trained with that schedule; 'schedule' effects therefore combine training-time and sampling-time effects.


## 16. Conclusion

We implemented a class-conditional diffusion model from scratch, identified sequential 1000-step sampling as its key limitation, and addressed it with a cosine noise schedule and DDIM sampling. With η=1, Cosine + DDIM-50 is 20.0× and Cosine + DDIM-25 is 40.0× faster than the baseline, at FID 49.3 / 56.9 versus 45.1. The proposal planned deterministic DDIM (η=0); measured at 50 steps it gave FID 118.2, against 49.3 with η=1, so the stochastic setting is adopted for the improved model. Cosine minus linear FID at matched samplers: DDPM-1000 +6.3, DDIM-50 +19.8, DDIM-50 (η=1) -0.6 (negative favours cosine); the cosine schedule gave no consistent advantage in these runs. The best accelerated configuration, Cosine + DDIM-50 (η=1), is 20.0× faster with FID 49.3, 9.3 % higher (worse) than the baseline. The hyperparameter studies quantify how step count, η, guidance, training length and training hyperparameters move the speed–quality trade-off, and the downstream experiment tests whether the synthetic images are useful in practice. The accompanying LeafSynth web app exposes the generator, a live baseline-vs-improved comparison, the benchmarks, and a dataset builder.
In the downstream test, synthetic images changed macro-F1 from 0.51 to 0.84 when only 2% of the real training data (119 images) was available, and from 0.885 to 0.879 at the pre-set 10 % level.

**Future work:** more training seeds and larger generated sets for tighter confidence intervals; higher resolution / latent diffusion; distilled few-step samplers; evaluating with a plant-specific feature extractor; and field-condition test images.


## 17. References

1. Ho, Jain & Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS 2020.
1. Nichol & Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML 2021.
1. Song, Meng & Ermon. Denoising Diffusion Implicit Models. ICLR 2021.
1. Ho & Salimans. Classifier-Free Diffusion Guidance. 2022.
1. Dhariwal & Nichol. Diffusion Models Beat GANs on Image Synthesis. NeurIPS 2021.
1. Heusel et al. GANs Trained by a Two Time-Scale Update Rule (FID). NeurIPS 2017.
1. Bińkowski et al. Demystifying MMD GANs (KID). ICLR 2018.
1. Hughes & Salathé. An open access repository of images on plant health (PlantVillage). 2015.
1. He et al. Deep Residual Learning for Image Recognition. CVPR 2016.