"""Workflow 6: verify everything and build the release ZIP."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vantyx.common import ROOT, art, gguf_path, path
import zipfile
from vantyx import release
from vantyx.common import StageError

TITLE = "release"
ZIP = ROOT / "dist" / "VANTYX-AI-FACTORY.zip"


def inputs(cfg):
    return [ROOT / d for d in release.INCLUDE_DIRS] + [gguf_path(cfg)]


def run(cfg):
    release.release(cfg, source_only=cfg["release"].get("source_only", False))


def verify(cfg):
    if not zipfile.is_zipfile(ZIP):
        raise StageError("release ZIP missing or invalid")


if __name__ == "__main__":
    from vantyx.pipeline import cli
    sys.exit(cli(only=6))
