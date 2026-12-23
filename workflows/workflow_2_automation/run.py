"""Workflow 2: automation/tool-calling LoRA, trained on top of the marketing adapter."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vantyx.common import ROOT, art, gguf_path, path
from vantyx import train

TITLE = "automation training"


def inputs(cfg):
    return [path(p) for p in cfg["data"]["automation"]] + [train.adapter_dir(cfg, "marketing")]


def run(cfg):
    train.verify_adapter(cfg, "marketing")
    train.train(cfg, "automation", cfg["data"]["automation"], parent="marketing")


def verify(cfg):
    train.verify_adapter(cfg, "automation", parent="marketing")


if __name__ == "__main__":
    from vantyx.pipeline import cli
    sys.exit(cli(only=2))
