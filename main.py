import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from vantyx.pipeline import cli

if __name__ == "__main__":
    sys.exit(cli())
