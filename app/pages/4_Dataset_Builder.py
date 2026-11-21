import streamlit as st

import utils as U

U.setup("Dataset Builder", "📦", "Generate N images per class and download an ImageFolder-ready ZIP.")

if not U.need_models("improved"):
    st.stop()

bundle = U.get_bundle("improved")
keys, names = U.class_names(bundle)

c1, c2, c3, c4 = st.columns(4)
n = c1.slider("Images per class", 1, U.MAX_PER_CLASS, min(4, U.MAX_PER_CLASS))
steps = c2.slider("DDIM steps", 5, 100, 25)
guidance = c3.slider("Guidance scale", 1.0, 6.0, 2.0, 0.5)
seed = c4.number_input("Seed", 0, 2**31 - 1, 0)
chosen = st.multiselect("Classes", range(len(keys)), default=list(range(len(keys))),
                        format_func=lambda i: names[i])
if U.ON_CPU:
    st.warning(f"CPU mode: capped at {U.MAX_PER_CLASS} images per class.")
st.caption(f"Total: {n * len(chosen)} images · layout `leafsynth_dataset/<class>/<class>_0001.png`")

if st.button("Build dataset", type="primary", disabled=not chosen):
    out, bar, total = {}, st.progress(0.0, text="Generating ..."), 0.0
    for k, ci in enumerate(chosen):
        imgs, dt = U.generate_images(bundle, [ci] * n, "ddim", steps, guidance, seed + ci)
        out[keys[ci]] = list(imgs); total += dt
        bar.progress((k + 1) / len(chosen), text=f"Generated {names[ci]}")
    bar.empty()
    st.session_state["zip"] = (U.make_zip(out), out, total)

if "zip" in st.session_state:
    data, out, total = st.session_state["zip"]
    st.success(f"Generated {sum(len(v) for v in out.values())} images in {total:.1f}s "
               f"({len(data) / 1e6:.2f} MB zip).")
    st.download_button("⬇️ Download ZIP", data, "leafsynth_dataset.zip", "application/zip",
                       type="primary")
    for k, v in out.items():
        st.markdown(f"**{k}**")
        U.show_grid(v[:6], cols=6, factor=2)
    st.code("from torchvision.datasets import ImageFolder\n"
            "ds = ImageFolder('leafsynth_dataset')", language="python")
