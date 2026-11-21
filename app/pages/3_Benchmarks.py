import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils as U

U.setup("Benchmarks", "📊", "Quality (FID / KID), speed and downstream usefulness — loaded from results/.")

m, ds = U.load_metrics(), U.load_downstream()
if m is None:
    st.info("`results/metrics.csv` not found. Run `python -m src.evaluate` (see the Colab notebook) "
            "and commit the `results/` folder.")
    st.stop()

m = m.copy()
m["Schedule"] = m.schedule.str.title()
tab1, tab2, tab3, tab4 = st.tabs(["Speed vs quality", "Ablation table", "Training loss", "Downstream"])

with tab1:
    fig = px.scatter(m, x="latency_per_image_s", y="fid", color="Schedule", symbol="sampler",
                     text="config", log_x=True, size_max=14,
                     color_discrete_map={"Linear": U.GREY, "Cosine": U.GREEN},
                     labels={"latency_per_image_s": "Latency per image (s, log)", "fid": "FID (lower = better)"})
    fig.update_traces(marker=dict(size=13), textposition="top center")
    fig.update_layout(height=480, margin=dict(t=30))
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(m, x="config", y="speedup_vs_baseline", color="Schedule",
                           color_discrete_map={"Linear": U.GREY, "Cosine": U.GREEN},
                           title="Speed-up vs. baseline (×)").update_layout(xaxis_title=None),
                    width="stretch")
    c2.plotly_chart(px.bar(m, x="config", y="kid_mean", error_y="kid_std", color="Schedule",
                           color_discrete_map={"Linear": U.GREY, "Cosine": U.GREEN},
                           title="KID (lower = better)").update_layout(xaxis_title=None),
                    width="stretch")

with tab2:
    show = m[["config", "steps", "fid", "kid_mean", "latency_per_image_s", "single_image_latency_s",
              "total_time_s", "speedup_vs_baseline"]].rename(columns={
        "config": "Config", "steps": "Steps", "fid": "FID ↓", "kid_mean": "KID ↓",
        "latency_per_image_s": "Latency/img (s)", "single_image_latency_s": "Single-image (s)",
        "total_time_s": f"Total for N={int(m.n_images.iloc[0])} (s)", "speedup_vs_baseline": "Speed-up ×"})
    st.dataframe(show.round(4), width="stretch", hide_index=True)
    st.caption(f"Device: {m.device.iloc[0]} · FID/KID computed against the real held-out test split.")
    st.download_button("Download metrics.csv", m.drop(columns="Schedule").to_csv(index=False),
                       "metrics.csv", "text/csv")

with tab3:
    fig = go.Figure()
    for name, col in (("baseline", U.GREY), ("improved", U.GREEN)):
        d = U.load_loss(name)
        if d is not None:
            fig.add_trace(go.Scatter(x=d.epoch, y=d.loss, name=name, line=dict(color=col)))
    fig.update_layout(xaxis_title="Epoch", yaxis_title="Epsilon MSE", height=420)
    st.plotly_chart(fig, width="stretch")
    st.caption("Losses of the two schedules are not directly comparable in absolute terms "
               "(different noise-level distributions); both are shown for training stability.")

with tab4:
    if ds is None:
        st.info("`results/downstream.csv` not found. Run `python -m src.downstream`.")
    else:
        long = ds.melt(id_vars="setup", value_vars=["accuracy", "macro_f1"],
                       var_name="metric", value_name="score")
        st.plotly_chart(px.bar(long, x="setup", y="score", color="metric", barmode="group",
                               color_discrete_sequence=[U.GREEN, "#a5d6a7"],
                               title="ResNet18 on the real test set").update_layout(xaxis_title=None),
                        width="stretch")
        st.dataframe(ds.round(4), width="stretch", hide_index=True)
