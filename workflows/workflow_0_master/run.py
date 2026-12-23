"""Workflow 0: run 1-6 in order; stop at the first failure."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vantyx.common import ROOT, art, gguf_path, path

if __name__ == "__main__":
    from vantyx.pipeline import cli
    sys.exit(cli(only=0))
