# Overview

**Task:** study a generative architecture, choose one of its limitations, reduce it, and use the result in a real-world application.

**Architecture:** diffusion model.  **Limitation:** slow image generation.  **Modification:** cosine noise schedule and DDIM sampling.  **Use case:** generating tomato leaf disease images.

**Code repository:** <https://github.com/SouravChakraborty11/Leaf-Synth-diffusion>

**Table 1.** Assignment phases and where they are covered.

| Phase | Requirement | Delivered |
|---|---|---|
| 1 | Comparative study | Section 1: four architectures, four criteria |
| 2 | Bottleneck selection and proposed change | Section 2: measured bottleneck and equations |
| 3 | Baseline and improved model, metrics | Section 3: FID, KID, latency, classifier test |
| 4 | Real-world demo | Section 4: Streamlit application |

**Table 2.** Headline result (500 generated images).

| Measure | Baseline | Improved |
|---|---|---|
| Noise schedule and sampler | Linear, DDPM | Cosine, DDIM (η = 1) |
| Steps per image | 1000 | 50 |
| Time per image (s) | 1.066 | 0.053 |
| Speed-up | 1× | 20.0× |
| FID (lower is better) | 45.1 | 49.3 |
| KID (lower is better) | 0.0130 | 0.0155 |

# 1. Phase 1: Comparative study

## 1.1 How each architecture generates an image

![Figure 1. Generation process of the four architectures.](figures/architectures.png)

## 1.2 Comparison on the four criteria

Tables 3 and 4 summarise published work [1–8]. Only the diffusion model was built and measured in this project.

**Table 3.** Comparison across the four criteria.

| Criterion | Transformer | GAN | VAE | Diffusion |
|---|---|---|---|---|
| Training stability | Stable | Often unstable | Stable | Stable |
| Output quality | High with large models and data | Sharp; may miss variety | Often blurry | High and varied |
| Generation speed | Slow: one pass per token | Fast: one pass | Fast: one pass | Slow: one pass per step |
| Latent space interpretability | Limited | Moderate | Highest | Limited |

**Table 4.** Advantages and disadvantages.

| Architecture | Main advantage | Main disadvantage |
|---|---|---|
| Transformer | Models long-range relationships | Needs much data; sequential generation |
| GAN | Fast, sharp images | Mode collapse and unstable training |
| VAE | Structured latent space | Blurry images |
| Diffusion | Stable training, high quality and variety | Many steps per image |

**Table 5.** Published image quality results (FID, lower is better), from Dhariwal and Nichol [6].

| Dataset (ImageNet) | BigGAN-deep (GAN) | ADM-G (diffusion) |
|---|---|---|
| 128 × 128 | 6.02 | 2.97 |
| 256 × 256 | 6.95 | 4.59 |

## 1.3 Selection

The diffusion model was selected for its stable training, image quality and variety. The disadvantage addressed is the number of steps needed to generate each image.

# 2. Phase 2: Bottleneck and proposal

## 2.1 How the diffusion model works

**Forward process (training data preparation).** Noise is added to a real image $x_0$ at a randomly chosen step $t$ between 1 and $T = 1000$:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$

$\bar\alpha_t$ is the share of the original image signal that remains at step $t$.

**Training.** The network receives the noisy image, the step and the class, and learns to predict the added noise:

$$L = \left\lVert \epsilon - \epsilon_\theta(x_t, t, c) \right\rVert^2$$

**Generation.** Starting from pure noise, the network is applied repeatedly to remove noise.

## 2.2 The bottleneck

The standard sampler (DDPM [1]) calls the network 1000 times in sequence. On the test laptop this takes **18.4 s for a single image** and 1.066 s per image in batches of 100.

![Figure 2. Measured generation time grows in proportion to the number of steps.](figures/latency_steps.png)

## 2.3 Change A: cosine noise schedule [3]

$$\bar\alpha_t = \frac{f(t)}{f(0)}, \qquad f(t) = \cos^2\left(\frac{t/T + s}{1+s}\cdot\frac{\pi}{2}\right), \qquad s = 0.008$$

The baseline uses the linear schedule, in which the per-step noise rises evenly from 0.0001 to 0.02.

![Figure 3. Signal remaining at each step for the two schedules.](figures/schedules.png)

![Figure 4. One real leaf with noise added. The cosine schedule keeps the leaf visible for longer.](figures/noising.png)

## 2.4 Change B: DDIM sampling [2]

DDIM visits only a subset of the steps. At each visited step it estimates the clean image and moves directly to the previous visited step $s$:

$$\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\epsilon_\theta}{\sqrt{\bar\alpha_t}}$$

$$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s-\sigma^2}\,\epsilon_\theta + \sigma z, \qquad \sigma = \eta\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}$$

$\eta = 0$ adds no random noise during generation. $\eta = 1$ adds the same amount as DDPM run on the same subset of steps. The same trained network is used; no retraining is needed.

**Plan and change after testing.** The proposal specified $\eta = 0$. Both values were tested; $\eta = 1$ gave lower FID (Section 3.4) and is used in the final model.

# 3. Phase 3: Implementation and benchmarking

## 3.1 Dataset

PlantVillage [9], downloaded from Kaggle: four tomato leaf classes, resized to 64 × 64 pixels, split 90% training and 10% test per class (random seed 42).

**Table 6.** Number of images.

| Class | Training | Test | Total |
|---|---|---|---|
| Healthy | 1432 | 159 | 1591 |
| Early blight | 900 | 100 | 1000 |
| Late blight | 1718 | 191 | 1909 |
| Bacterial spot | 1914 | 213 | 2127 |
| **All** | 5964 | 663 | 6627 |

![Figure 5. Real training images, one class per row.](figures/dataset_samples.png)

## 3.2 Models, training and measures

**Table 7.** Settings shared by the baseline and improved models.

| Item | Value |
|---|---|
| Network | U-Net written in PyTorch, 23.9 million parameters |
| Class conditioning | Class label input; hidden for 10% of training samples |
| Training | 100 epochs (9,300 updates), batch size 64 |
| Optimiser setting | Learning rate 0.0002 |
| Other | Random horizontal flip; moving average of weights (0.999); mixed precision |
| Hardware | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| Difference between models | Noise schedule only: linear (baseline), cosine (improved) |

![Figure 6. Training loss. The two values are not directly comparable because the schedules differ.](figures/loss.png)

**Table 8.** Measures.

| Measure | Meaning | Better |
|---|---|---|
| FID [10] | Distance between features of generated and real images | Lower |
| KID [11] | A similar distance, more reliable for small sets | Lower |
| Time per image | Generation time in batches of 100, divided by images | Lower |
| Accuracy | Share of correct classifier answers | Higher |
| Macro-F1 | Score from 0 to 1 giving each class equal weight | Higher |

## 3.3 Benchmark results

Each configuration generated 500 images, compared with the 663 real test images.

**Table 9.** All benchmarked configurations.

| Configuration | FID | KID (mean ± std) | s / image | Speed-up |
|---|---|---|---|---|
| **Linear + DDPM-1000** | 45.1 | 0.0130 ± 0.0019 | 1.066 | 1.0× |
| Linear + DDIM-50 | 98.4 | 0.0465 ± 0.0050 | 0.053 | 20.0× |
| Cosine + DDPM-1000 | 51.5 | 0.0159 ± 0.0031 | 1.067 | 1.0× |
| Cosine + DDIM-100 | 118.6 | 0.0641 ± 0.0059 | 0.106 | 10.0× |
| Cosine + DDIM-50 | 118.2 | 0.0625 ± 0.0061 | 0.053 | 20.0× |
| Cosine + DDIM-25 | 118.6 | 0.0613 ± 0.0063 | 0.027 | 40.0× |
| Cosine + DDIM-10 | 138.6 | 0.0751 ± 0.0063 | 0.011 | 99.8× |
| Linear + DDIM-50 (η=1) | 49.9 | 0.0181 ± 0.0026 | 0.053 | 20.0× |
| **Cosine + DDIM-50 (η=1)** | 49.3 | 0.0155 ± 0.0023 | 0.053 | 20.0× |
| Cosine + DDIM-25 (η=1) | 56.9 | 0.0237 ± 0.0028 | 0.027 | 40.0× |

In this table and the figures, DDIM rows without an η label use η = 0.

![Figure 7. FID of every configuration (grey: linear schedule, green: cosine).](figures/main_fid.png)

![Figure 8. Quality against generation time.](figures/tradeoff.png)

- Speed: the improved model is 20.0 times faster than the baseline.
- Quality: FID is 49.3 for the improved model and 45.1 for the baseline (9.3% higher).
- Randomness: cosine DDIM-50 gives FID 118.2 with η = 0 and 49.3 with η = 1.
- Schedule at 1000 steps: linear 45.1, cosine 51.5.
- Schedule at 50 steps, η = 1: linear 49.9, cosine 49.3.
- Schedule at 50 steps, η = 0: linear 98.4, cosine 118.2.

![Figure 9. Two images per class, left to right: healthy, early blight, late blight, bacterial spot. Rows from top: real; linear DDPM-1000; cosine DDIM-50 with η = 0; cosine DDIM-50 with η = 1.](figures/overview.png)

![Figure 10. Early blight: baseline (top row) and improved model (bottom row).](figures/compare_early_blight.png)

![Figure 11. Late blight: baseline (top row) and improved model (bottom row).](figures/compare_late_blight.png)

## 3.4 Effect of the settings

These experiments use 300 generated images per point. **FID depends on the number of images, so compare these values only with each other, not with Section 3.3.**

![Figure 12. Effect of the number of steps, η and the schedule.](figures/steps_eta.png)

**Table 10.** FID by steps and η (cosine model).

| Steps | η = 0 | η = 0.25 | η = 0.5 | η = 1 |
|---|---|---|---|---|
| 10 | 148.9 | 149.2 | 132.5 | 93.7 |
| 25 | 130.1 | 118.1 | 103.4 | 64.0 |
| 50 | 129.7 | 117.7 | 95.0 | 57.1 |
| 100 | 129.8 | 118.7 | 93.3 | 56.6 |

![Figure 13. Effect of training length (DDIM-50, η = 1).](figures/training_length.png)

**Table 11.** FID by training length.

| Epochs | Linear | Cosine |
|---|---|---|
| 10 | 141.9 | 119.7 |
| 25 | 77.1 | 67.8 |
| 50 | 64.4 | 58.0 |
| 75 | 60.4 | 57.1 |
| 100 | 57.5 | 57.1 |

![Figure 14. Effect of training settings (one change at a time).](figures/training_settings.png)

Each setup was trained once for 20 epochs. Reference setup: cosine schedule, learning rate 0.0002, weight average 0.999, width 32, class hidden 10%, s = 0.008. Differences of a few FID points between single runs are not conclusive.

**Table 12.** Training settings: size and result.

| Setup | Parameters (M) | Training time (s) | FID |
|---|---|---|---|
| Reference setup | 23.9 | 383 | 71.5 |
| Linear schedule | 23.9 | 383 | 82.7 |
| Learning rate 0.0001 | 23.9 | 384 | 90.7 |
| Learning rate 0.0005 | 23.9 | 384 | 68.0 |
| Weight average 0.99 | 23.9 | 384 | 70.7 |
| Network width 24 | 13.5 | 296 | 103.8 |
| Network width 40 | 37.3 | 567 | 64.8 |
| Class never hidden | 23.9 | 383 | 71.9 |
| Class hidden 20% | 23.9 | 383 | 74.7 |
| Cosine offset s = 0 | 23.9 | 383 | 74.6 |
| Cosine offset s = 0.05 | 23.9 | 379 | 72.5 |

**Table 13.** Class guidance (η = 1, 20-epoch models). A value of 1 means no extra guidance.

| Guidance | Class hidden 10% in training | Class never hidden |
|---|---|---|
| 1 | 71.5 | 71.9 |
| 2 | 74.7 | 250.7 |
| 4 | 87.6 | 297.6 |

**Table 14.** Class guidance with η = 0 (100-epoch cosine model, 50 steps).

| Guidance | FID |
|---|---|
| 1 | 129.7 |
| 1.5 | 123.7 |
| 2 | 122.1 |
| 3 | 118.2 |
| 5 | 119.6 |

**Table 15.** Limiting the estimated clean image to the valid pixel range (η = 0).

| Steps | With limit | Without limit |
|---|---|---|
| 10 | 148.9 | 356.2 |
| 25 | 130.1 | 352.0 |
| 50 | 129.7 | 347.1 |

![Figure 15. Effect of batch size on generation time.](figures/batch_latency.png)

**Table 16.** Seconds per image by batch size.

| Method | Batch 1 | Batch 16 | Batch 64 |
|---|---|---|---|
| DDPM, 1000 steps | 18.481 | 1.182 | 1.005 |
| DDIM, 50 steps | 1.018 | 0.071 | 0.050 |
| DDIM, 25 steps | 0.641 | 0.029 | 0.025 |

## 3.5 Use of generated images in a classifier

A ResNet18 classifier [12] was trained to name the disease and tested on the 663 real test images. Generated images came from the improved model (DDIM-50, η = 1, guidance 2). Results are the mean of 2 runs ± standard deviation.

**Table 17.** Planned test.

| Training data | Real | Generated | Accuracy | Macro-F1 |
|---|---|---|---|---|
| 10% of real images | 596 | 0 | 0.900 ± 0.007 | 0.885 ± 0.006 |
| 10% real + 2,000 generated | 596 | 2000 | 0.894 ± 0.007 | 0.879 ± 0.009 |
| All real images (reference) | 5964 | 0 | 0.987 ± 0.002 | 0.985 ± 0.002 |

![Figure 16. Classifier score with and without 2,000 generated images (separate set of runs).](figures/classifier.png)

**Table 18.** Additional test with different amounts of real data.

| Share of real images | Real images | Macro-F1, real only | Macro-F1, real + generated |
|---|---|---|---|
| 2% | 119 | 0.506 | 0.840 |
| 5% | 299 | 0.851 | 0.868 |
| 10% | 596 | 0.880 | 0.885 |
| 20% | 1193 | 0.932 | 0.915 |

- Planned test: macro-F1 0.885 without and 0.879 with generated images. No improvement.
- 2% real images: macro-F1 rose from 0.51 to 0.84.
- Trained on generated images only: best macro-F1 0.80.

**Condition on these results:** the image generator was trained on all training images, including those withheld from the classifier in the low-data runs. The gain at 2% therefore does not show what would happen if only 2% of the images existed. That case was not tested.

## 3.6 Defect found and corrected

The first models produced wrongly coloured leaves (Figure 17). Group normalisation, a rescaling operation inside the network, was acting on single channels in some layers. It was changed to use at least four channels per group.

![Figure 17. Output of the models before the correction.](figures/before_fix.png)

**Table 19.** Test runs for the correction (25 epochs, cosine, DDIM-50, η = 0, 300 images).

| Run | Minimum channels per group | FID |
|---|---|---|
| Faulty code, width 32 | 1 | 256.0 |
| Faulty code, width 24 | 3 | 217.2 |
| Faulty code, width 40 | 5 | 163.1 |
| Fixed code, width 32 | 4 | 186.4 |

All other results in this report were produced with the corrected network.

## 3.7 Expected and observed outcomes

**Table 20.** Proposal expectations against measurements.

| Expectation | Outcome | Evidence |
|---|---|---|
| Fewer steps give a proportional speed-up | Met | 20× fewer steps, 20.0× faster |
| Improved model matches baseline quality | Not fully met | FID 49.3 vs 45.1 |
| Cosine schedule beats linear with few steps | Not met | FID, cosine vs linear, 50 steps: η = 1, 49.3 vs 49.9; η = 0, 118.2 vs 98.4 |
| Generated images help with 10% real data | Not met | Macro-F1 0.885 → 0.879 |

## 3.8 Limitations

- Each model configuration was trained once.
- FID and KID use a few hundred images and are not comparable with published values.
- Images are 64 × 64 pixels with plain backgrounds; field photographs were not tested.
- Sampling settings were compared using the test images.
- The classifier tests use two runs per setting, and the generator saw all training images.

# 4. Phase 4: Real-world demo

**LeafSynth** is a Streamlit web application for creating tomato leaf disease images, for example to build practice or experimental image sets.

**Table 21.** Application pages.

| Page | Function |
|---|---|
| Home | Project summary |
| Generate | Create images for a chosen disease class |
| Compare | Run baseline and improved models side by side with timing |
| Benchmarks | Show the measured results |
| Dataset Builder | Create and download a set of labelled images |
| Method | Explain the approach |

![Figure 18. Home page.](figures/app_home.png)

![Figure 19. Generate page: four images with 25 steps.](figures/app_generate.png)

![Figure 20. Compare page: live run of both models on two images.](figures/app_compare.png)

![Figure 21. Benchmarks page.](figures/app_benchmarks.png)

![Figure 22. Dataset Builder page.](figures/app_dataset_builder.png)

Times shown in the application are for very small batches on first use, so they differ from the benchmark values in Section 3.

**To run locally:**

```
pip install -r requirements.txt
streamlit run app/Home.py
```

# 5. Conclusion

Sampling with 50 DDIM steps (η = 1) reduced generation time from 1.066 s to 0.053 s per image (20.0× faster), with FID changing from 45.1 to 49.3. The cosine schedule showed no clear FID advantage over the linear schedule after full training. The planned classifier test showed no benefit from generated images. The model is available through the LeafSynth application.

# References

\[1\] Ho, Jain, Abbeel. Denoising Diffusion Probabilistic Models. NeurIPS 2020.

\[2\] Song, Meng, Ermon. Denoising Diffusion Implicit Models. ICLR 2021.

\[3\] Nichol, Dhariwal. Improved Denoising Diffusion Probabilistic Models. ICML 2021.

\[4\] Goodfellow et al. Generative Adversarial Nets. NeurIPS 2014.

\[5\] Kingma, Welling. Auto-Encoding Variational Bayes. ICLR 2014.

\[6\] Dhariwal, Nichol. Diffusion Models Beat GANs on Image Synthesis. NeurIPS 2021.

\[7\] Vaswani et al. Attention Is All You Need. NeurIPS 2017.

\[8\] Ho, Salimans. Classifier-Free Diffusion Guidance. 2022.

\[9\] Hughes, Salathé. An open access repository of images on plant health. 2015.

\[10\] Heusel et al. GANs Trained by a Two Time-Scale Update Rule. NeurIPS 2017.

\[11\] Bińkowski et al. Demystifying MMD GANs. ICLR 2018.

\[12\] He et al. Deep Residual Learning for Image Recognition. CVPR 2016.
