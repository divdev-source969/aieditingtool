"""Workflow 5: quantize, then measure memory, speed and tool calling."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from vantyx.common import ROOT, art, gguf_path, path
import json
from vantyx import gguf, serve
from vantyx.common import StageError, sha256

TITLE = "quantize and benchmark"


def inputs(cfg):
    return [gguf.intermediate(cfg), path(cfg["benchmark"]["cases"])]


def run(cfg):
    gguf.quantize(cfg)
    serve.benchmark(cfg)


def verify(cfg):
    gguf.validate(gguf_path(cfg), expect_quantized=True)
    try:
        report = json.loads(art(cfg, "benchmarks", "benchmark.json").read_text())
    except (OSError, ValueError) as e:
        raise StageError(f"no benchmark report: {e}")
    if not report.get("passed") or report.get("sha256") != sha256(gguf_path(cfg)):
        raise StageError("benchmark not passed for this model file")


if __name__ == "__main__":
    from vantyx.pipeline import cli
    sys.exit(cli(only=5))
