"""Workflow 3: merge both adapters into a new copy of the base model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vantyx.common import ROOT, art, gguf_path, path
from vantyx import train

TITLE = "merge"


def inputs(cfg):
    return [train.adapter_dir(cfg, "marketing"), train.adapter_dir(cfg, "automation")]


run = train.merge
verify = train.verify_merged


if __name__ == "__main__":
    from vantyx.pipeline import cli
    sys.exit(cli(only=3))
