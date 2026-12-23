"""Download the real base model into <artifacts>/merged (used when building without adapters,
or to cache it). Records the exact Hugging Face revision for reproducibility."""
import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vantyx.common import art, load_config, write_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base-only.json")
ap.add_argument("--revision", default="main")
a = ap.parse_args()
from huggingface_hub import HfApi, snapshot_download  # noqa: E402

cfg = load_config(a.config)
sha = HfApi().model_info(cfg["base_model"], revision=a.revision).sha
snapshot_download(cfg["base_model"], revision=sha, local_dir=art(cfg, "merged"),
                  allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE"])
write_json(art(cfg, "evidence", "base_model.json"), {"repo": cfg["base_model"], "revision": sha})
print("revision", sha)
