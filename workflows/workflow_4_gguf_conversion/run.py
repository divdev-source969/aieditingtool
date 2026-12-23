"""Workflow 4: merged model -> f16 GGUF."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vantyx.common import ROOT, art, gguf_path, path
from vantyx import gguf

TITLE = "GGUF conversion"


def inputs(cfg):
    return [art(cfg, "merged")]


run = gguf.convert


def verify(cfg):
    gguf.validate(gguf.intermediate(cfg))


if __name__ == "__main__":
    from vantyx.pipeline import cli
    sys.exit(cli(only=4))
