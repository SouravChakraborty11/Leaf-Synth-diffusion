"""Upload / download checkpoints to / from the Hugging Face Hub.

    huggingface-cli login            # or: export HF_TOKEN=hf_xxx
    python scripts/hf_upload.py upload   --repo YOUR_USER/leafsynth-diffusion
    python scripts/hf_upload.py download --repo YOUR_USER/leafsynth-diffusion

Only the small inference checkpoints (baseline.pt, improved.pt; fp16 EMA weights) are
transferred, never the *_resume.pt training states.
"""
import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

FILES = ["baseline.pt", "improved.pt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["upload", "download"])
    ap.add_argument("--repo", default=os.environ.get("LEAFSYNTH_HF_REPO"), required=False,
                    help="e.g. your-username/leafsynth-diffusion")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    if not a.repo:
        ap.error("--repo (or env LEAFSYNTH_HF_REPO) is required")
    ck = Path(a.ckpt_dir)

    if a.action == "upload":
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        api.create_repo(a.repo, repo_type="model", private=a.private, exist_ok=True)
        for f in FILES:
            if (ck / f).exists():
                print(f"uploading {f} ({(ck / f).stat().st_size / 1e6:.0f} MB) ...")
                api.upload_file(path_or_fileobj=str(ck / f), path_in_repo=f, repo_id=a.repo)
            else:
                print(f"skip {f}: not found in {ck}")
        print(f"done: https://huggingface.co/{a.repo}")
    else:
        ck.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            p = hf_hub_download(a.repo, f, local_dir=str(ck), token=os.environ.get("HF_TOKEN"))
            print("downloaded", p)


if __name__ == "__main__":
    main()
