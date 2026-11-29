# Phase 1 — Comparative Study of Generative Architectures

**Author:** Sourav Chakraborty (Reg. No. 2548050), M.Sc. Data Science, Christ University
**Scope:** Transformers, GANs, VAEs and Diffusion models, compared on four axes: training stability, output quality, generation speed and latent-space interpretability. The comparison is qualitative and draws on the published literature; the quantitative evidence for the chosen architecture (diffusion) is produced in Phase 3.

---

## 1. The four families in one paragraph each

**Transformer (autoregressive).** Models the joint distribution as a product of conditionals, `p(x) = ∏ p(x_i | x_<i)`, and uses self-attention to condition each token on all previous ones (GPT family; for images: Image GPT, DALL·E 1, Parti, VQ-token models). Images must first be tokenised (pixels or VQ codes) and generated one token at a time.

**GAN.** A generator `G(z)` and a discriminator `D(x)` play a minimax game, `min_G max_D E[log D(x)] + E[log(1 − D(G(z)))]`. Generation is a single forward pass of `G` (DCGAN, StyleGAN, BigGAN).

**VAE.** An encoder `q_φ(z|x)` and a decoder `p_θ(x|z)` are trained to maximise the ELBO, `E_q[log p(x|z)] − KL(q(z|x) ‖ p(z))`. Generation decodes a sample `z ~ N(0, I)` in one pass (VAE, β-VAE, VQ-VAE).

**Diffusion.** A fixed forward process gradually adds Gaussian noise; a network is trained to reverse it (DDPM, DDIM, Latent Diffusion/Stable Diffusion). Generation iteratively denoises pure noise over `T` network evaluations.

## 2. Comparison table

| Axis | Transformer (AR) | GAN | VAE | Diffusion |
|---|---|---|---|---|
| **Training stability** | Very stable: plain cross-entropy likelihood, scales predictably. Needs large data/compute. | Least stable: adversarial min-max, oscillation, **mode collapse**, vanishing gradients; needs tricks (spectral norm, R1, two-time-scale LR). | Stable: single, well-behaved ELBO objective. Risk of *posterior collapse* with strong decoders. | Stable: simple regression (MSE on noise), no adversary, no collapse. Slow to converge (many iterations). |
| **Output quality** | High at scale, strong global coherence and text conditioning; token quantisation can cost fine detail. | Very sharp, high-fidelity samples in narrow domains (faces); weaker diversity/coverage. | Blurry, over-smoothed samples (Gaussian likelihood + KL regularisation); good coverage. | State-of-the-art fidelity **and** diversity/coverage; excellent conditioning (class, text) via guidance. |
| **Generation speed** | Slow: sequential, `H·W` (or #tokens) steps; KV-cache helps but cost grows with resolution. | **Fastest**: one forward pass. | **Fast**: one forward pass of the decoder. | **Slowest** (baseline): `T≈1000` sequential network evaluations; mitigated by DDIM / distillation / latent space. |
| **Latent-space interpretability** | No explicit continuous latent; "latent" is the token sequence/hidden states. Controllable through prompts. | Implicit latent `z`; StyleGAN's `W` space is well disentangled and editable, but no encoder (inversion needed). | **Best**: explicit, smooth, low-dimensional latent with an encoder; interpolation and attribute arithmetic work naturally; β-VAE for disentanglement. | Latent is the noise trajectory `x_T`; with DDIM (η=0) the map `x_T → x_0` is deterministic and invertible, enabling interpolation/editing, but it is high-dimensional and not semantically structured. |
| **Likelihood / evaluation** | Exact likelihood. | None (implicit). | Lower bound. | Lower bound (and exact via the probability-flow ODE). |
| **Typical failure mode** | Exposure bias, slow decoding. | Mode collapse, training divergence. | Blurriness. | Slow sampling, compute cost. |

## 3. Discussion by axis

### Training stability
Likelihood-based models (Transformer, VAE, Diffusion) optimise a fixed, non-adversarial objective, so loss curves are meaningful and training is reproducible. GANs optimise a moving target; the generator and discriminator can fall out of balance, and a perfect discriminator provides no gradient. For a small, domain-specific dataset such as ~6,000 tomato-leaf images this matters: GANs overfit the discriminator quickly and often collapse onto a few leaf appearances, which is precisely what we do *not* want when the generated images are meant to increase the diversity of a training set.

### Output quality
Diffusion models beat GANs on FID and on distribution coverage (Dhariwal & Nichol, 2021, "Diffusion Models Beat GANs on Image Synthesis"). VAEs trade sharpness for coverage. Autoregressive transformers reach comparable quality but at much larger model/data scale. For plant disease images, fine texture (lesion edges, chlorosis, spots) is the discriminative signal, so blur (VAE) is harmful, and mode collapse (GAN) removes variability.

### Generation speed
This is the one axis where diffusion loses: one image costs `T` network evaluations. GANs and VAEs need one. Transformers need one per token. Because quality and stability favour diffusion but latency does not, the weakness is the best target for an *engineering/mathematical* improvement — it is not an inherent limit of the model class, as DDIM shows.

### Latent-space interpretability
VAEs lead, thanks to an explicit encoder and a regularised, continuous latent. StyleGAN offers an excellent *learned* intermediate space. Diffusion's latent is a noise tensor of full image dimensionality; it is not semantically organised, but deterministic samplers make it a consistent code, and class/text conditioning provides *semantic control through the condition* rather than through the latent.

## 4. Decision

For synthetic crop-disease generation we need (i) stable training on a small dataset, (ii) high-fidelity lesion texture, (iii) coverage/diversity so that synthetic images add information, and (iv) explicit class control. **Diffusion** satisfies all four; its single weakness — sampling speed — is well-defined and addressable.

→ **Chosen architecture: class-conditional diffusion model (DDPM).**
→ **Chosen limitation: slow sampling (1000 sequential steps).**
→ See [`phase2_proposal.md`](phase2_proposal.md) for the proposed fix.

## 5. References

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
