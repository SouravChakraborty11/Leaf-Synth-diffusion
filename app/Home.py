import streamlit as st

import utils as U

U.setup("LeafSynth", "🌿", "Fast, class-conditional synthetic tomato-leaf disease images "
        "from a diffusion model with a cosine schedule and DDIM sampling.")

c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.subheader("The problem")
    st.write(
        "Plant-disease classifiers need thousands of labelled leaf photos, but real images of "
        "*rare or early-stage* diseases are scarce and expensive to collect and annotate. "
        "Diffusion models can synthesise realistic, class-labelled images — yet the standard "
        "DDPM needs **1000 sequential network evaluations per image**, which is too slow for "
        "interactive tools or cheap hardware.")
    st.subheader("Our fix")
    st.write(
        "We replace the linear noise schedule with the **cosine schedule** and the 1000-step "
        "ancestral sampler with **DDIM** (25–50 steps, η = 1), staying close in image quality while "
        "cutting generation time by an order of magnitude.")
with c2:
    st.subheader("Agriculture use case")
    st.markdown(
        "- 🍅 Augment small datasets for **Healthy, Early blight, Late blight, Bacterial spot**\n"
        "- 📦 Export an *ImageFolder* dataset in one click (**Dataset Builder**)\n"
        "- 📈 Test whether synthetic images help a classifier (see **Benchmarks**)\n"
        "- ⚡ Run on a laptop CPU / free cloud tier")

st.subheader("Key results")
s, ds = U.load_summary(), U.load_downstream()
cols = st.columns(4)
if s and "baseline" in s and "improved" in s:
    b, i = s["baseline"], s["improved"]
    U.card(cols[0], f"{i['speedup_vs_baseline']:.1f}×", "Speed-up", "Cosine+DDIM-50 (η=1) vs Linear+DDPM-1000")
    U.card(cols[1], f"{i['fid']:.1f}", "FID (improved)", f"baseline {b['fid']:.1f} · lower is better")
    U.card(cols[2], f"{i['latency_per_image_s']:.2f}s", "Latency / image", f"baseline {b['latency_per_image_s']:.2f}s")
    if ds is not None and len(ds) >= 2:
        gain = (ds.macro_f1.iloc[1] - ds.macro_f1.iloc[0]) * 100
        U.card(cols[3], f"{gain:+.1f} pts", "Macro-F1 gain", "10% real + synthetic vs 10% real")
    else:
        U.card(cols[3], "—", "Macro-F1 gain", "run downstream.py")
else:
    for c, l in zip(cols, ["Speed-up", "FID (improved)", "Latency / image", "Macro-F1 gain"]):
        U.card(c, "—", l, "no results yet")
    st.info("No benchmark results found in `results/`. Train the models with the Colab notebook "
            "and commit `results/` to populate this page.")

st.subheader("Sample gallery")
imgs = U.sample_images()
if imgs:
    cols = st.columns(2)
    for k, p in enumerate(imgs):
        cname = p.stem.replace("improved_", "").replace("_", " ").title()
        cols[k % 2].image(str(p), caption=f"{cname} — synthetic (Cosine + DDIM-50, η=1)",
                          width="stretch")
else:
    st.caption("Sample images appear here after `python -m src.evaluate` has been run.")

st.divider()
st.caption("Author: Sourav Chakraborty (Reg. No. 2548050), M.Sc. Data Science, Christ University · Class-conditional diffusion, implemented from scratch in PyTorch.")
