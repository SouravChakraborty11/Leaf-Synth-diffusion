# Phase 2 — Proposal: Accelerating Diffusion Sampling

**Author:** Sourav Chakraborty (Reg. No. 2548050), M.Sc. Data Science, Christ University

**Architecture:** class-conditional denoising diffusion model (DDPM)
**Limitation:** slow sampling — 1000 sequential network evaluations per image
**Proposed fix:** (A) cosine noise schedule, (B) DDIM sampling on a sub-sequence of timesteps (plus classifier-free guidance for class control).

---

## 1. Background: DDPM

Let `x_0 ~ q(x_0)` be a data image scaled to `[-1, 1]`. The **forward process** adds noise in `T` steps with variances `β_1 … β_T`:

```
q(x_t | x_{t-1}) = N( sqrt(1 − β_t) · x_{t-1},  β_t · I )
```

Define `α_t = 1 − β_t` and `ᾱ_t = ∏_{s=1..t} α_s`. Then any `x_t` can be sampled directly:

```
q(x_t | x_0) = N( sqrt(ᾱ_t) · x_0,  (1 − ᾱ_t) · I )
x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 − ᾱ_t) · ε,     ε ~ N(0, I)
```

The **reverse process** `p_θ(x_{t-1} | x_t) = N( μ_θ(x_t, t), σ_t² I )` is learned. Parameterising the mean through a noise-prediction network `ε_θ`:

```
μ_θ(x_t, t) = 1/sqrt(α_t) · ( x_t − β_t / sqrt(1 − ᾱ_t) · ε_θ(x_t, t) )
```

and the simplified training objective of Ho et al. is

```
L_simple = E_{x_0, t~U{1..T}, ε~N(0,I)} [ ‖ ε − ε_θ( sqrt(ᾱ_t) x_0 + sqrt(1 − ᾱ_t) ε, t ) ‖² ]
```

**Class conditioning and guidance.** `ε_θ(x_t, t, c)` receives a class label `c`; during training `c` is replaced by a null token `∅` with probability `p = 0.1`. At sampling time (Ho & Salimans):

```
ε̃ = ε_θ(x_t, t, ∅) + w · ( ε_θ(x_t, t, c) − ε_θ(x_t, t, ∅) )
```

**Baseline sampling** (ancestral): starting from `x_T ~ N(0, I)`,

```
x_{t-1} = 1/sqrt(α_t) · ( x_t − β_t / sqrt(1 − ᾱ_t) · ε_θ(x_t, t) ) + σ_t z,     z ~ N(0, I),  t = T … 1
```

with `σ_t² = β̃_t = (1 − ᾱ_{t-1}) / (1 − ᾱ_t) · β_t`.

## 2. The limitation

Because every step takes the previous step's output, the `T = 1000` evaluations are strictly sequential:

```
latency ≈ T · t_UNet(batch)
```

For our ≈24 M-parameter UNet on a free Colab T4 or a CPU-only Streamlit host, this is seconds-to-minutes per image, which rules out interactive use and large-scale dataset synthesis. The 1000-step update is written for adjacent steps `t → t−1`, so using `S ≪ T` steps needs an update that is valid between any two timesteps.

> **Note added after the experiments:** the plan below uses deterministic DDIM (`η = 0`). In our tests it gave much worse images than `η = 1` (which behaves like DDPM on fewer steps), so the final model uses `η = 1`. See `LeafSynth_Report.pdf`.

## 3. Fix A — cosine noise schedule

### 3.1 Why the linear schedule is wasteful
With `β_t` linearly spaced in `[10⁻⁴, 0.02]`, `ᾱ_t` falls quickly: for `t` in the last ~20–30 % of the chain the signal-to-noise ratio is already ≈ 0, so those steps carry almost no information and the network spends capacity (and sampling steps) on pure noise. At low resolution (64×64) the effect is stronger than at high resolution (Nichol & Dhariwal, 2021).

### 3.2 Definition
Rather than choosing `β_t`, choose the cumulative signal level directly:

```
ᾱ_t = f(t) / f(0),     f(t) = cos²( (t/T + s) / (1 + s) · π/2 ),     s = 0.008

β_t = 1 − ᾱ_t / ᾱ_{t−1},   clipped to β_t ≤ 0.999
```

The offset `s` prevents `β_t` from being too small near `t = 0` (smaller than the 8-bit quantisation of pixels). The clipping prevents a singularity at `t = T`.

### 3.3 Property
`ᾱ_t` decreases almost linearly in the middle of the chain and flattens near both ends, so the SNR `ᾱ_t / (1 − ᾱ_t)` changes **gradually and evenly** across timesteps. Each timestep is "worth" roughly the same amount of denoising work. This is exactly the condition under which dropping timesteps (Fix B) costs the least.

## 4. Fix B — DDIM sampling

### 4.1 Derivation
Song et al. observe that the training objective `L_simple` depends only on the marginals `q(x_t | x_0)`, not on the joint `q(x_{1:T} | x_0)`. Hence there is a *family* of non-Markovian forward processes, indexed by `σ = (σ_1, …, σ_T)`, with the same marginals:

```
q_σ(x_{t-1} | x_t, x_0) = N( sqrt(ᾱ_{t-1}) · x_0 + sqrt(1 − ᾱ_{t-1} − σ_t²) · (x_t − sqrt(ᾱ_t) x_0) / sqrt(1 − ᾱ_t),  σ_t² I )
```

and the **same trained network** `ε_θ` can be used to generate from any member of it. Replacing `x_0` with its estimate from the network,

```
x̂_0(x_t, t) = ( x_t − sqrt(1 − ᾱ_t) · ε_θ(x_t, t) ) / sqrt(ᾱ_t)
```

gives the generalised update

```
x_{t-1} = sqrt(ᾱ_{t-1}) · x̂_0  +  sqrt(1 − ᾱ_{t-1} − σ_t²) · ε_θ(x_t, t)  +  σ_t · z
```

with

```
σ_t = η · sqrt( (1 − ᾱ_{t-1}) / (1 − ᾱ_t) ) · sqrt( 1 − ᾱ_t / ᾱ_{t-1} )
```

* `η = 1` → recovers the DDPM ancestral sampler.
* `η = 0` → `σ_t = 0`: the process is **deterministic** (an ODE discretisation); `x_T → x_0` is a fixed map.

### 4.2 Skipping steps
Because the derivation never uses the fact that `t−1` is the *adjacent* index, the update is valid between any two timesteps `τ_i > τ_{i-1}` of a sub-sequence `τ ⊂ {1,…,T}` of length `S`:

```
x_{τ_{i-1}} = sqrt(ᾱ_{τ_{i-1}}) · x̂_0 + sqrt(1 − ᾱ_{τ_{i-1}} − σ_{τ_i}²) · ε_θ(x_{τ_i}, τ_i) + σ_{τ_i} z
```

We use a uniformly spaced `τ` (`τ_i = round(i · (T−1)/(S−1))`) and `S ∈ {100, 50, 25, 10}`. The cost drops from `T` to `S` evaluations:

```
speed-up ≈ T / S      (e.g. 1000 / 50 = 20×,  1000 / 25 = 40×)
```

### 4.3 Practical details
* **x̂_0 clipping**: `x̂_0` is clipped to `[-1, 1]` and `ε` re-derived from the clipped value, which stabilises the first (very noisy) steps — most important for the cosine schedule where `ᾱ_T ≈ 0`.
* The last step maps to `ᾱ_prev = 1`, so the final output equals `x̂_0`.
* **Guidance** is applied to `ε` before the update, so DDIM and CFG compose freely (2 UNet passes per step when `w ≠ 1`).

## 5. Why the two fixes are combined (expectation before the experiments)

| | Linear schedule | Cosine schedule |
|---|---|---|
| **DDPM-1000** | baseline | reference quality |
| **DDIM-S (small S)** | quality drops as `S` shrinks (late timesteps are wasted, and the sub-sequence covers uninformative SNR ranges) | quality retained down to small `S` (even SNR coverage) |

The cosine schedule makes each retained timestep informative, and DDIM makes it legal to retain only a few. The ablation in Phase 3 separates the two effects:

| Config | Isolates |
|---|---|
| Linear + DDPM-1000 | **baseline** |
| Linear + DDIM-50 | effect of DDIM alone |
| Cosine + DDPM-1000 | effect of the schedule alone |
| Cosine + DDIM-100 / 50 / 25 / 10 | combined effect, speed–quality frontier |

## 6. Hypotheses to test (Phase 3)

1. **H1 (speed):** per-image latency of Cosine + DDIM-`S` is ≈ `T/S` times lower than Linear + DDPM-1000.
2. **H2 (quality):** FID/KID of Cosine + DDIM-50 is no worse than — and plausibly better than — the baseline's.
3. **H3 (schedule):** at equal small `S`, the cosine model has better FID than the linear model.
4. **H4 (utility):** a classifier trained on 10 % real + synthetic images achieves higher accuracy / macro-F1 on real test data than one trained on the 10 % real images alone.

Results are reported in the README and in `results/` and are not claimed in advance here.

## 7. Implementation map

| Component | File |
|---|---|
| Linear / cosine schedules | `src/schedules.py` |
| Noise-prediction UNet with class embedding + null class | `src/unet.py` |
| Training loss, DDPM sampler, DDIM sampler, CFG | `src/diffusion.py` |
| Training (AMP, EMA, label dropout) | `src/train.py` |
| FID, KID, latency, ablation | `src/evaluate.py` |
| Downstream classifier experiment | `src/downstream.py` |

## 8. References
* Ho, Jain, Abbeel — *Denoising Diffusion Probabilistic Models* (2020)
* Nichol, Dhariwal — *Improved Denoising Diffusion Probabilistic Models* (2021)
* Song, Meng, Ermon — *Denoising Diffusion Implicit Models* (2021)
* Ho, Salimans — *Classifier-Free Diffusion Guidance* (2022)
