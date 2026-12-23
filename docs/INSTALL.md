# Installation
Python 3.12 (tested). Running a finished GGUF needs only Python and llama.cpp:

    python scripts/setup_llama.py          # pinned llama.cpp b13400, checksum verified (needs git)

Conversion and training:

    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
    pip install -r requirements/train.txt
    pip install ./vendor/llama.cpp/src/gguf-py

MCP client: `pip install -r requirements/mcp.txt`. Video: install FFmpeg (ffmpeg and ffprobe on PATH).
Tests: `pip install -r requirements/dev.txt && python -m pytest`.
