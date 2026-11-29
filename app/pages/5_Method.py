import streamlit as st

import utils as U

U.setup("Method", "📐", "Why diffusion sampling is slow, and how the cosine schedule + DDIM fix it.")

st.header("1 · Denoising diffusion (DDPM)")
st.write("The forward process gradually corrupts an image $x_0$ with Gaussian noise over $T=1000$ steps:")
st.latex(r"q(x_t\mid x_{t-1})=\mathcal N\!\big(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t\mathbf I\big)")
st.write("With $\\alpha_t=1-\\beta_t$ and $\\bar\\alpha_t=\\prod_{s\\le t}\\alpha_s$, any step has a closed form:")
st.latex(r"x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,\mathbf I)")
st.write("A UNet $\\epsilon_\\theta$ is trained to predict the noise (class-conditional, with 10% label dropout):")
st.latex(r"\mathcal L=\mathbb E_{x_0,t,\epsilon,c}\big\|\epsilon-\epsilon_\theta(x_t,t,c)\big\|^2")
st.write("Sampling reverses the chain one step at a time:")
st.latex(r"x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t,c)\Big)+\sigma_t z")

st.header("2 · The bottleneck: 1000 sequential steps")
st.write("Every image needs $T=1000$ forward passes of the UNet, and they cannot be parallelised across "
         "time because each step depends on the previous output. Generation latency is therefore")
st.latex(r"\text{latency}\approx T\cdot t_{\text{UNet}}")
st.write("which is orders of magnitude slower than a GAN or VAE (one pass). Reducing $T$ naively with "
         "the ancestral sampler destroys quality — we need a sampler designed for few steps.")

st.header("3 · Fix A: cosine noise schedule")
st.write("The linear schedule destroys information too quickly near the end of the chain (many "
         "steps are almost pure noise), wasting steps. Nichol & Dhariwal define $\\bar\\alpha_t$ directly:")
st.latex(r"\bar\alpha_t=\frac{f(t)}{f(0)},\qquad f(t)=\cos^2\!\Big(\frac{t/T+s}{1+s}\cdot\frac{\pi}{2}\Big),\quad s=0.008")
st.latex(r"\beta_t=1-\frac{\bar\alpha_t}{\bar\alpha_{t-1}}\quad(\text{clipped to }0.999)")
st.write("$\\bar\\alpha_t$ decays almost linearly through the middle and changes slowly near both ends, so "
         "every timestep carries useful signal-to-noise ratio — which is exactly what a sub-sampled "
         "sequence of timesteps needs.")

st.header("4 · Fix B: DDIM sampling")
st.write("DDIM (Song et al.) reuses the *same trained network* but defines a non-Markovian reverse process. "
         "First estimate the clean image:")
st.latex(r"\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t,c)}{\sqrt{\bar\alpha_t}}")
st.write("then jump between *any* two timesteps $\\tau_i>\\tau_{i-1}$ of a chosen sub-sequence:")
st.latex(r"x_{\tau_{i-1}}=\sqrt{\bar\alpha_{\tau_{i-1}}}\,\hat x_0+\sqrt{1-\bar\alpha_{\tau_{i-1}}-\sigma_{\tau_i}^2}\;\epsilon_\theta(x_{\tau_i},\tau_i,c)+\sigma_{\tau_i}z")
st.latex(r"\sigma_{\tau_i}=\eta\sqrt{\tfrac{1-\bar\alpha_{\tau_{i-1}}}{1-\bar\alpha_{\tau_i}}}\sqrt{1-\tfrac{\bar\alpha_{\tau_i}}{\bar\alpha_{\tau_{i-1}}}}")
st.write("$\\eta=1$ recovers DDPM; $\\eta=0$ is deterministic. We use $S\\in\\{10,25,50,100\\}$ steps instead of "
         "1000, giving a $\\approx T/S$ speed-up. We also clip $\\hat x_0$ to $[-1,1]$.")

st.header("5 · Classifier-free guidance")
st.latex(r"\tilde\epsilon=\epsilon_\theta(x_t,t,\varnothing)+w\big(\epsilon_\theta(x_t,t,c)-\epsilon_\theta(x_t,t,\varnothing)\big)")
st.write("$w=1$ is the plain conditional model; $w>1$ increases class fidelity at the cost of diversity "
         "(and one extra UNet pass per step).")

st.header("Baseline vs. improved")
st.table({"": ["Noise schedule", "Sampler", "Network evaluations / image"],
          "Baseline": ["Linear (1e-4 → 0.02)", "DDPM ancestral", "1000"],
          "Improved": ["Cosine (s = 0.008)", "DDIM (η = 1)", "10 – 100 (default 25)"]})
