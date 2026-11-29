import streamlit as st

import utils as U

U.setup("Compare", "⚖️", "Baseline (linear + DDPM-1000) vs. improved (cosine + DDIM) with live timing.")

if not U.need_models("baseline", "improved"):
    st.stop()

base, imp = U.get_bundle("baseline"), U.get_bundle("improved")
keys, names = U.class_names(imp)

c1, c2, c3, c4 = st.columns(4)
cls = c1.selectbox("Disease class", range(len(keys)), format_func=lambda i: names[i])
n = c2.slider("Images", 1, U.MAX_COMPARE, min(2, U.MAX_COMPARE))
steps = c3.slider("Improved: DDIM steps", 5, 100, 25)
seed = c4.number_input("Seed", 0, 2**31 - 1, 0)
guidance = st.slider("Guidance scale", 1.0, 6.0, 1.0, 0.5)
base_steps = st.select_slider("Baseline DDPM steps", options=[1000], value=1000,
                              help="The baseline always uses the full 1000-step ancestral sampler.")
if U.ON_CPU:
    st.warning("Running on CPU: the 1000-step baseline will take a while. "
               "Keep the image count small.")

if st.button("Run comparison", type="primary"):
    left, right = st.columns(2)
    with right:
        bar = st.progress(0.0, text="Improved ...")
        i_img, i_t = U.generate_images(imp, [cls] * n, "ddim", steps, guidance, seed,
                                       progress=lambda f: bar.progress(min(f, 1.0), text="Improved ..."))
        bar.empty()
    with left:
        bar = st.progress(0.0, text="Baseline (1000 steps) ...")
        b_img, b_t = U.generate_images(base, [cls] * n, "ddpm", 1000, guidance, seed,
                                       progress=lambda f: bar.progress(min(f, 1.0), text="Baseline (1000 steps) ..."))
        bar.empty()
    st.session_state["cmp"] = (b_img, b_t, i_img, i_t, steps)

if "cmp" in st.session_state:
    b_img, b_t, i_img, i_t, st_steps = st.session_state["cmp"]
    left, right = st.columns(2)
    with left:
        st.subheader("Baseline · Linear + DDPM-1000")
        st.metric("Time", f"{b_t:.2f} s")
        U.show_grid(list(b_img), cols=min(2, len(b_img)), factor=4)
    with right:
        st.subheader(f"Improved · Cosine + DDIM-{st_steps} (η = 1)")
        st.metric("Time", f"{i_t:.2f} s", delta=f"{(1 - i_t / b_t) * 100:.0f}% faster", delta_color="normal")
        U.show_grid(list(i_img), cols=min(2, len(i_img)), factor=4)
    st.success(f"⚡ Speed-up: **{b_t / i_t:.1f}×** faster with the improved model "
               f"({st_steps} vs 1000 network evaluations).")
