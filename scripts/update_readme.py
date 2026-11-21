"""Fill the results tables in README.md from results/metrics.csv and results/downstream.csv.

    python scripts/update_readme.py            # edits README.md in place
Tables live between <!-- METRICS:START/END --> and <!-- DOWNSTREAM:START/END --> markers.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def replace(text, tag, body):
    pat = re.compile(rf"(<!-- {tag}:START -->).*?(<!-- {tag}:END -->)", re.S)
    return pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(2)}", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default=str(ROOT / "results"))
    ap.add_argument("--readme", default=str(ROOT / "README.md"))
    a = ap.parse_args()
    res, readme = Path(a.results_dir), Path(a.readme)
    text = readme.read_text(encoding="utf-8")
    if (res / "metrics.csv").exists():
        m = pd.read_csv(res / "metrics.csv")
        cols = ["config", "fid", "kid_mean", "latency_per_image_s", "single_image_latency_s",
                "total_time_s", "speedup_vs_baseline"]
        names = ["Config", "FID ↓", "KID ↓", "Latency / img (s)", "Single image (s)",
                 f"Total N={int(m.n_images.iloc[0])} (s)", "Speed-up ×"]
        t = m[cols].round(3); t.columns = names
        text = replace(text, "METRICS", t.to_markdown(index=False) + f"\n\n*Device: {m.device.iloc[0]}.*")
    if (res / "downstream.csv").exists():
        d = pd.read_csv(res / "downstream.csv")
        t = d[["setup", "n_real", "n_synthetic", "accuracy", "macro_f1"]].round(4)
        t.columns = ["Training set", "# real", "# synthetic", "Test accuracy", "Macro-F1"]
        text = replace(text, "DOWNSTREAM", t.to_markdown(index=False))
    readme.write_text(text, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
