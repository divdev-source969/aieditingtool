"""Workflow 1: marketing LoRA adapter."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vantyx.common import ROOT, art, gguf_path, path
from vantyx import train

TITLE = "marketing training"


def inputs(cfg):
    return [path(p) for p in cfg["data"]["marketing"]]


def run(cfg):
    train.train(cfg, "marketing", cfg["data"]["marketing"])


def verify(cfg):
    train.verify_adapter(cfg, "marketing")


if __name__ == "__main__":
    from vantyx.pipeline import cli
    sys.exit(cli(only=1))
