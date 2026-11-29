# Faster Diffusion Models for Generating Crop Disease Images

*Accelerating Class-Conditional Diffusion Models for Synthetic Crop Disease Image Generation using DDIM Sampling and Cosine Noise Scheduling*

**Author:** KISHORE K (RA2612052010004)  
**Date:** 29 November 2026

## 1. Summary

We built a model that draws new pictures of tomato leaves for a chosen condition: healthy, early blight, late blight or bacterial spot. It is a **diffusion model**: it starts from random noise and removes the noise step by step until a leaf appears. The standard version needs 1000 steps per picture, which is slow. We tried to make it faster with two changes: a different way of adding noise during training (**cosine schedule**) and a method that skips steps (**DDIM**).

|  | Standard model | Faster model |
|---|---|---|
| Steps per image | 1000 | 50 |
| Time per image (seconds) | 1.07 | 0.053 |
| FID score (lower is better) | 45.1 | 49.3 |

**Main findings**

- The faster model is **20 times faster**. Its FID score is 9% worse than the standard model's.
- Skipping steps worked well only when some randomness was kept at each step. The fully non-random version we planned gave poor images.
- The cosine schedule helped early in training, but after full training it showed no clear benefit.
- Adding generated images did not clearly improve a disease classifier that had 10% of the real data.

## 2. The problem

A computer program that recognises plant diseases needs many labelled photos. Photos of some diseases are hard to collect. A generative model can create extra pictures.

Diffusion models make good pictures but are slow, because each picture needs the neural network to run many times, one after another. The goal of this project is to **reduce the number of steps while keeping picture quality**.

## 3. Choosing the model type

|  | Transformer | GAN | VAE | Diffusion |
|---|---|---|---|---|
| How it makes an image | One small piece at a time | In one pass | In one pass | Removes noise over many steps |
| Training | Stable, needs a lot of data | Often unstable | Stable | Stable |
| Image quality | Good with very large models | Sharp, but may lack variety | Often blurry | Sharp and varied |
| Speed | Slow | Fast | Fast | Slowest |
| Easy to interpret its internal code? | Limited | Partly | Yes, the best | Limited |

These are general strengths and weaknesses reported in published work; we only built the diffusion model. We chose it because its training is stable and its image quality and variety are strong. Its main weakness, slow generation, is the problem this project works on.

## 4. Dataset

We used the **PlantVillage** dataset (downloaded from Kaggle), which contains photos of single leaves on a plain background. We took four tomato classes and resized every photo to 64×64 pixels. 90% of each class was used for training and 10% was kept aside for testing.

| Class | Training | Test | Total |
|---|---|---|---|
| Healthy | 1432 | 159 | 1591 |
| Early blight | 900 | 100 | 1000 |
| Late blight | 1718 | 191 | 1909 |
| Bacterial spot | 1914 | 213 | 2127 |
| **All** | 5964 | 663 | 6627 |

![dataset_samples](figures/dataset_samples.png)

*Figure 1. Real training photos, one class per row.*

## 5. How the model works

### Training: learn to remove noise

We take a real photo and mix it with random noise. The amount of noise depends on a step number *t* from 1 to 1000:

$$x_t = \sqrt{a_t}\;x_0 + \sqrt{1-a_t}\;\epsilon$$

Here $x_0$ is the real photo, $\epsilon$ is the random noise, $x_t$ is the noisy photo, and $a_t$ sets how much of the original photo remains (close to 1 at the start, close to 0 at the end). The network is shown $x_t$, the step number and the class name, and learns to guess the noise $\epsilon$.

### Generating: start from noise

To make a new image we start with pure noise and repeatedly remove a bit of the predicted noise. The standard method, **DDPM**, uses all 1000 steps and adds a little fresh randomness at each one.

### Change A: cosine noise schedule

The *schedule* decides how quickly $a_t$ falls. The standard (linear) schedule destroys the photo early, so many late steps work on almost pure noise. The cosine schedule makes $a_t$ fall more gradually:

$$a_t = \frac{f(t)}{f(0)},\qquad f(t) = \cos^2\left(\frac{t/1000 + 0.008}{1.008}\cdot\frac{\pi}{2}\right)$$

![schedules](figures/schedules.png)

*Figure 2. How much of the original photo remains at each step.*

### Change B: DDIM, which skips steps

DDIM uses only some of the 1000 steps, for example 50. At each of these it first estimates the clean image from the noisy one, then jumps to the next chosen step. The same trained network is used; nothing is retrained.

A setting called **η (eta)** controls the randomness added at each jump. **η = 0** adds none, so the same starting noise always gives the same image. **η = 1** adds the same kind of randomness as DDPM; in fact DDIM with η = 1 works the same way as DDPM run on the smaller set of steps. We planned to use η = 0 and tested both.

### Network and training settings

| Item | Value |
|---|---|
| Network | U-Net, written from scratch in PyTorch (about 23.9 million parameters) |
| Class control | The class is given to the network; it is hidden 10% of the time during training so the model also learns to work without it |
| Training length | 100 passes over the training data (9,300 updates) |
| Batch size and learning rate | 64 images, 0.0002 |
| Other | Random left-right flips; a running average of the weights is used for generation |
| Computer | Laptop with an NVIDIA RTX 4060 graphics card (8 GB) |

We trained two models with the same settings except for the noise schedule: a **linear** one and a **cosine** one.

## 6. How we measured

- **FID** compares a set of generated images with a set of real images, using features from a standard image-recognition network. **Lower is better.**
- **KID** is a similar measure that is less affected by small set sizes. **Lower is better.**
- **Time per image** is the total generation time, in batches of 100, divided by the number of images.
- The main results use 500 generated images and 663 real test photos. The later experiments use 300 generated images to save time. **FID changes with the number of images, so compare values only within the same experiment.**

## 7. Main results

| Schedule | Method | FID | KID | Seconds per image | Speed-up |
|---|---|---|---|---|---|
| Linear | DDPM, 1000 steps (standard) | 45.1 | 0.013 | 1.066 | 1× |
| Cosine | DDPM, 1000 steps | 51.5 | 0.016 | 1.067 | 1× |
| Linear | DDIM, 50 steps, η = 0 | 98.4 | 0.046 | 0.053 | 20× |
| Cosine | DDIM, 50 steps, η = 0 (original plan) | 118.2 | 0.063 | 0.053 | 20× |
| Linear | DDIM, 50 steps, η = 1 | 49.9 | 0.018 | 0.053 | 20× |
| Cosine | **DDIM, 50 steps, η = 1 (chosen)** | 49.3 | 0.015 | 0.053 | 20× |
| Cosine | DDIM, 25 steps, η = 1 | 56.9 | 0.024 | 0.027 | 40× |

![main_fid](figures/main_fid.png)

*Figure 3. Quality of each method (grey: linear schedule, green: cosine schedule).*

![overview](figures/overview.png)

*Figure 4. Two images per class (columns, in pairs: healthy, early blight, late blight, bacterial spot). Rows from top: real photos; linear model with DDPM; cosine model with DDIM, 50 steps, η = 0; cosine model with DDIM, 50 steps, η = 1.*

**What this shows**

- **Speed:** 50 steps instead of 1000 makes generation about 20 times faster, and 25 steps about 40 times faster.
- **Quality:** the chosen faster method scores 49.3 against 45.1 for the standard one. It is close, but not equal.
- **Randomness matters:** with η = 0 the cosine model scores 118.2; with η = 1 it scores 49.3, at the same speed. With η = 0, every step count from 10 to 100 was poor (FID 118 to 139), and many images have odd colours or dark patches. We did not test why. A possible reason is that our network is small and briefly trained, and the added randomness helps to correct its mistakes.
- **Schedule:** at 1000 steps the linear model is better (45.1 against 51.5). With 50 steps and η = 1 the two are practically tied (49.9 and 49.3). So the speed-up comes from using fewer steps with η = 1, not from the cosine schedule.

## 8. Effect of changing the settings

### Number of steps and η

![steps_eta](figures/steps_eta.png)

*Figure 5. Cosine model: quality against number of steps for three values of η.*

| Steps | η = 0 | η = 0.25 | η = 0.5 | η = 1 |
|---|---|---|---|---|
| 10 | 148.9 | 149.2 | 132.5 | 93.7 |
| 25 | 130.1 | 118.1 | 103.4 | 64.0 |
| 50 | 129.7 | 117.7 | 95.0 | 57.1 |
| 100 | 129.8 | 118.7 | 93.3 | 56.6 |

η = 1 gave the best quality at every step count tested. With η = 1, going from 10 to 50 steps improves FID from 94 to 57, but doubling again to 100 steps gives almost nothing (57). **About 50 steps is a good choice.**

### Training length

![training_length](figures/training_length.png)

*Figure 6. Quality during training (DDIM, 50 steps, η = 1).*

| Passes | Linear | Cosine |
|---|---|---|
| 10 | 141.9 | 119.7 |
| 25 | 77.1 | 67.8 |
| 50 | 64.4 | 58.0 |
| 75 | 60.4 | 57.1 |
| 100 | 57.5 | 57.1 |

Quality improves quickly at first and much more slowly after about 50 passes. The cosine model is ahead early on; by 100 passes the two are about the same.

### Training settings

For each row we retrained the model for 20 passes (shorter than the main models), changing one setting from the starting setup (cosine schedule, learning rate 0.0002, weight-averaging factor 0.999, network width 32, class hidden 10% of the time). Images were generated with DDIM, 50 steps, η = 1.

| Setup | Network parameters (millions) | FID |
|---|---|---|
| Starting setup | 23.9 | 71.5 |
| Linear schedule | 23.9 | 82.7 |
| Learning rate 0.0001 | 23.9 | 90.7 |
| Learning rate 0.0005 | 23.9 | 68.0 |
| Weight-averaging factor 0.99 | 23.9 | 70.7 |
| Smaller network (width 24) | 13.5 | 103.8 |
| Larger network (width 40) | 37.3 | 64.8 |
| Class never hidden | 23.9 | 71.9 |
| Class hidden 20% of the time | 23.9 | 74.7 |
| Cosine offset 0 (instead of 0.008) | 23.9 | 74.6 |
| Cosine offset 0.05 | 23.9 | 72.5 |

- **Network size had the largest effect:** FID 104 (smaller), 71 (starting), 65 (larger). The larger network also took longer to train.
- **Learning rate:** 0.0001 was clearly worse (FID 91); 0.0005 was slightly better than the starting value in this short run (68).
- **Schedule:** in short training the cosine model beat the linear one (71 against 83).
- The other differences are small. Each setup was trained once, so differences of a few points should be treated as ties.
- A weight-averaging factor of 0.9999 was also run, but in such short training it behaves exactly like 0.999, so it tells us nothing and is left out of the table.

### Class guidance

*Guidance* pushes the image more strongly towards the requested class. A value of 1 means no extra push.

| Guidance | FID, class hidden 10% in training | FID, class never hidden |
|---|---|---|
| 1 | 71.5 | 71.9 |
| 2 | 74.7 | 250.7 |
| 4 | 87.6 | 297.6 |

Guidance only works if the class was sometimes hidden during training; otherwise the images break down. With η = 1, stronger guidance made FID worse. In a separate test with η = 0 it helped a little (FID 130 without guidance, 118 at best), so its effect depends on the generation method.

### Keeping pixel values in range

At each step the estimated clean image is limited to the valid pixel range. Removing this limit made results far worse (FID 347 against 130; 50 steps, η = 0), so we always keep it.

### Generating several images at once

| Method | 1 image at a time | 16 at a time | 64 at a time |
|---|---|---|---|
| DDPM, 1000 steps | 18.481 | 1.182 | 1.005 |
| DDIM, 50 steps | 1.018 | 0.071 | 0.050 |
| DDIM, 25 steps | 0.641 | 0.029 | 0.025 |

Values are seconds per image. The graphics card is much more efficient when it makes many images together. A single image takes 18.5 s with the standard method and 1.0 s with 50 steps.

## 9. Do the generated images help a classifier?

We trained a standard image classifier (ResNet18) to name the disease, and tested it on the real test photos. Generated images came from the cosine model (DDIM, 50 steps, η = 1, guidance 2). **Accuracy** is the share of correct answers. **Macro-F1** is a score from 0 to 1 that gives each class equal importance.

### Planned test: 10% of the real training photos

| Training data | Real | Generated | Accuracy | Macro-F1 |
|---|---|---|---|---|
| 10% real photos only | 596 | 0 | 0.900 | 0.885 |
| 10% real + 2,000 generated | 596 | 2000 | 0.894 | 0.879 |
| All real photos (for reference) | 5964 | 0 | 0.987 | 0.985 |

Generated images **did not help** here: macro-F1 went from 0.885 to 0.879, a difference about as small as the variation between repeated runs (each result is the average of 2 runs).

### Extra test: other amounts of real data

| Share of real photos | Real photos | Macro-F1, real only | Macro-F1, real + generated |
|---|---|---|---|
| 2% | 119 | 0.506 | 0.840 |
| 5% | 299 | 0.851 | 0.868 |
| 10% | 596 | 0.880 | 0.885 |
| 20% | 1193 | 0.932 | 0.915 |

These are separate runs from the planned test, so the 10% values differ slightly from the table above. That gap is ordinary run-to-run variation.

![classifier](figures/classifier.png)

*Figure 7. Classifier score with and without generated images.*

With very little real data (2%) the score rose sharply, from 0.51 to 0.84. At 5% and 10% the change was small, and at 20% the generated images lowered the score slightly. A classifier trained only on generated images reached 0.80.

**Important caution:** the image generator was trained on **all** the training photos. In the low-data tests, the generated images therefore carry information from real photos that the classifier was not given. The large gain at 2% would probably be much smaller if the generator had also been limited to 2% of the photos; we did not test this. These numbers show that the generated images contain useful class information, **not** that this method solves a real data shortage. The test photos were never used to train the generator or the classifier.

## 10. A problem we found and fixed

Our first trained models produced leaves in wrong colours such as blue, purple and pink. The cause was in a part of the network that rescales internal values (called group normalisation). In some layers it rescaled every channel separately, which can throw away information about overall colour. We changed it so that at least four channels are rescaled together.

![before_fix](figures/before_fix.png)

*Figure 8. Images from the faulty models.*

In a direct test with the same network width and 25 training passes (DDIM, 50 steps, η = 0), FID improved from 256 before the fix to 186 after it, and most colours looked natural. All other results in this report were produced after the fix.

## 11. What worked and what did not

| What we expected | Result | Evidence |
|---|---|---|
| Fewer steps make generation proportionally faster | Yes | 50 steps: 20× faster |
| The faster model is as good as the standard one | No, slightly worse | FID 49.3 against 45.1 (with η = 0: 118.2) |
| The cosine schedule is better than linear with few steps | No clear benefit after full training | η = 1: 49.3 against 49.9 |
| Generated images help a classifier with 10% real data | No clear effect | Macro-F1 0.885 to 0.879 |

## 12. Limitations

- Each model was trained only once, so small differences may be due to chance.
- FID was measured on a few hundred images, so the values should not be compared with other studies.
- The models are small and were trained for a short time on one laptop.
- The photos have plain backgrounds and were reduced to 64×64 pixels. Results may not carry over to photos taken in the field.
- Generation settings such as η were compared using the test photos, so the chosen result may be slightly optimistic.
- In the classifier tests the generator had seen all the training photos.
- The retraining and classifier experiments used fewer passes or repeats to save time.

## 13. Conclusion and next steps

Using 50 DDIM steps with η = 1 made image generation 20 times faster (1.07 s to 0.053 s per image) with a small loss of quality (FID 45.1 to 49.3). The randomness setting mattered much more than the noise schedule.

Next steps: train longer with a larger network, repeat each experiment several times, and train the generator only on the photos the classifier is allowed to see.

A web application (LeafSynth, built with Streamlit) lets a user generate images, compare the two models and download a set of generated images.

## 14. References

1. Ho, Jain and Abbeel. Denoising Diffusion Probabilistic Models. 2020.
2. Song, Meng and Ermon. Denoising Diffusion Implicit Models. 2021.
3. Nichol and Dhariwal. Improved Denoising Diffusion Probabilistic Models. 2021.
4. Ho and Salimans. Classifier-Free Diffusion Guidance. 2022.
5. Heusel et al. GANs Trained by a Two Time-Scale Update Rule (introduces FID). 2017.
6. Binkowski et al. Demystifying MMD GANs (introduces KID). 2018.
7. Hughes and Salathé. An open access repository of images on plant health (PlantVillage). 2015.
8. He et al. Deep Residual Learning for Image Recognition. 2016.
