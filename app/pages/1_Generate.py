import streamlit as st

import utils as U

U.setup("Generate", "🧪", "Create synthetic leaf images for a chosen disease class.")

if not U.need_models("improved"):
    st.stop()

bundle = U.get_bundle("improved")
keys, names = U.class_names(bundle)

with st.sidebar:
    st.header("Settings")
    cls = st.selectbox("Disease class", range(len(keys)), format_func=lambda i: names[i])
    n = st.slider("Number of images", 1, U.MAX_GENERATE, min(4, U.MAX_GENERATE))
    sampler = st.radio("Sampler", ["DDIM", "DDPM"], horizontal=True)
    if sampler == "DDIM":
        steps = st.slider("Sampling steps", 5, 250, 25)
        eta = st.slider("η (1 = stochastic, best quality · 0 = deterministic)", 0.0, 1.0, 1.0, 0.1)
    else:
        steps, eta = 1000, 0.0
        st.caption("DDPM always uses all 1000 steps.")
        if U.ON_CPU:
            st.warning("DDPM with 1000 steps is very slow on CPU. Prefer DDIM.")
    guidance = st.slider("Guidance scale (CFG)", 1.0, 6.0, 1.0, 0.5)
    seed = st.number_input("Seed", 0, 2**31 - 1, 0)
    go = st.button("Generate", type="primary", width="stretch")

st.write(f"Model: **{bundle.config['schedule']}** schedule · {sampler} · "
         f"{steps} steps · guidance {guidance} · device `{U.DEVICE}`")
if go:
    bar = st.progress(0.0, text="Sampling ...")
    imgs, dt = U.generate_images(bundle, [cls] * n, sampler.lower(), steps, guidance, seed, eta,
                                 progress=lambda f: bar.progress(min(f, 1.0), text="Sampling ..."))
    bar.empty()
    st.session_state["gen"] = (imgs, dt, names[cls])

if "gen" in st.session_state:
    imgs, dt, cname = st.session_state["gen"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Class", cname)
    c2.metric("Total time", f"{dt:.2f} s")
    c3.metric("Per image", f"{dt / len(imgs):.2f} s")
    U.show_grid(list(imgs), [f"{cname} #{i + 1}" for i in range(len(imgs))],
                cols=min(4, len(imgs)))
else:
    st.info("Pick settings in the sidebar and press **Generate**.")
