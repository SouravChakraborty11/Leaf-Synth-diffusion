"""One-command local pipeline: data -> train -> evaluate -> sweeps -> downstream -> report.

    python -m src.run_all --raw_data D:/datasets/plantvillage --preset standard

Presets (RTX 4060-class laptop GPU, plugged in; times are rough estimates):
    smoke     a few minutes, only to check that everything runs
    quick     ~2-3 h   (30 epochs, small sweeps)
    standard  ~8-12 h  (100 epochs, 25-epoch sweeps)           <- recommended
    full      ~1.5-2 days (200 epochs, 40-epoch sweeps, N=1000)

Every stage is resumable: finished stages are skipped, training resumes from its last saved epoch.
Use --stages to run a subset, e.g. --stages report.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

PRESETS = {
    "smoke":    dict(epochs=2, sweep_epochs=1, n_images=40, sweep_n=40, ds_epochs=2, ds_seeds=1, ds_synth=20,
                     grid_synth=[0, 10], grid_fracs=[0.1, 0.2], grid_guid=[1.0, 2.0], fid_feature=64),
    "quick":    dict(epochs=30, sweep_epochs=10, n_images=300, sweep_n=200, ds_epochs=20, ds_seeds=2, ds_synth=300,
                     grid_synth=[0, 100, 300], grid_fracs=[0.05, 0.10, 0.20], grid_guid=[1.0, 2.0], fid_feature=2048),
    "standard": dict(epochs=100, sweep_epochs=25, n_images=500, sweep_n=300, ds_epochs=30, ds_seeds=3, ds_synth=500,
                     grid_synth=[0, 100, 250, 500], grid_fracs=[0.02, 0.05, 0.10, 0.20], grid_guid=[1.0, 2.0, 4.0],
                     fid_feature=2048),
    "full":     dict(epochs=200, sweep_epochs=40, n_images=1000, sweep_n=500, ds_epochs=40, ds_seeds=3, ds_synth=1000,
                     grid_synth=[0, 100, 250, 500, 1000], grid_fracs=[0.02, 0.05, 0.10, 0.20],
                     grid_guid=[1.0, 2.0, 4.0], fid_feature=2048),
}
STAGES = ["data", "train", "evaluate", "sweep_sampler", "sweep_epochs", "sweep_latency", "sweep_train",
          "downstream", "downstream_grid", "report"]


def run(cmd, log):
    print("\n$", " ".join(map(str, cmd)), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as lf:
        p = subprocess.Popen([sys.executable, "-u", "-m", *map(str, cmd)], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                             env={**os.environ, "PYTHONUTF8": "1"})
        for line in p.stdout:
            lf.write(line); lf.flush()
            if not line.startswith("\r"):
                print("  " + line.rstrip()[:200], flush=True)
        if p.wait():
            raise SystemExit(f"stage failed (see {log})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_data", help="folder containing the PlantVillage class folders (searched recursively)")
    ap.add_argument("--data", default="data/tomato64.pt")
    ap.add_argument("--preset", choices=list(PRESETS), default="standard")
    ap.add_argument("--stages", nargs="*", default=STAGES, choices=STAGES)
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--report_dir", default="report")
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--force", action="store_true", help="recompute finished sweep/eval stages")
    ap.add_argument("--fake", action="store_true", help="(smoke test) generate a fake dataset first")
    ap.add_argument("--sweep_epochs", type=int, help="override the preset's epochs for the retraining sweeps")
    ap.add_argument("--ds_seeds", type=int, help="override the preset's classifier seeds")
    a = ap.parse_args()
    P = dict(PRESETS[a.preset])
    for k in ("sweep_epochs", "ds_seeds"):
        if getattr(a, k):
            P[k] = getattr(a, k)
    res, ck = Path(a.results_dir), Path(a.ckpt_dir)
    logs = res / "logs"
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    force = ["--force"] if a.force else []
    small = ["--base", "24", "--ch_mult", "1", "2", "--num_res", "1", "--attn_res", "8"] if a.preset == "smoke" else []

    if "data" in a.stages and (not Path(a.data).exists() or a.force):
        if a.fake:
            run(["src.data", "--fake", "data/fake_raw", "--root", "data/fake_raw", "--out", a.data,
                 "--size", a.size, "--fake_n", 16], logs / "data.log")
        else:
            if not a.raw_data:
                raise SystemExit("--raw_data is required to build the dataset cache")
            run(["src.data", "--root", a.raw_data, "--out", a.data, "--size", a.size], logs / "data.log")

    if "train" in a.stages:
        E = P["epochs"]
        snaps = sorted({max(1, round(E * f)) for f in (0.1, 0.25, 0.5, 0.75)} - {E})
        for sched, name in (("linear", "baseline"), ("cosine", "improved")):
            run(["src.train", "--data", a.data, "--schedule", sched, "--name", name, "--epochs", E,
                 "--snapshots", *snaps, "--ckpt_dir", a.ckpt_dir, "--results_dir", a.results_dir,
                 "--resume", *small], logs / f"train_{name}.log")

    common = ["--data", a.data, "--ckpt_dir", a.ckpt_dir, "--fid_feature", P["fid_feature"]]
    if "evaluate" in a.stages and (not (res / "metrics.csv").exists() or a.force):
        run(["src.evaluate", "--data", a.data, "--ckpt_dir", a.ckpt_dir, "--results_dir", a.results_dir,
             "--n_images", P["n_images"], "--fid_feature", P["fid_feature"], "--kid_subset", 100,
             "--grid_per_class", 8, "--single_repeats", 2], logs / "evaluate.log")

    sweep = ["src.sweep", *common, "--out", res / "sweeps", "--n_images", P["sweep_n"],
             "--sweep_epochs", P["sweep_epochs"], *force]
    for st in ("sampler", "epochs", "latency", "train"):
        if f"sweep_{st}" in a.stages:
            run([*sweep, "--stage", st], logs / f"sweep_{st}.log")

    ds = ["src.downstream", "--data", a.data, "--ckpt", ck / "improved.pt", "--epochs", P["ds_epochs"],
          "--seeds", P["ds_seeds"], "--synth_per_class", P["ds_synth"]]
    if "downstream" in a.stages:
        run([*ds, "--results_dir", a.results_dir], logs / "downstream.log")
    if "downstream_grid" in a.stages:
        run([*ds, "--results_dir", a.results_dir, "--grid", "--grid_fracs", *P["grid_fracs"],
             "--grid_synth", *P["grid_synth"], "--grid_guidance", *P["grid_guid"], *force],
            logs / "downstream_grid.log")

    if "report" in a.stages:
        run(["src.report", "--results_dir", a.results_dir, "--data", a.data, "--ckpt_dir", a.ckpt_dir,
             "--out", a.report_dir], logs / "report.log")
    print(f"\nall requested stages finished in {(time.time() - t0) / 3600:.2f} h")


if __name__ == "__main__":
    main()
