# Windows 10/11 (untested on real Windows)
1. Install Python 3.12, Git and FFmpeg; add them to PATH.
2. `python scripts\setup_llama.py`
3. Copy your GGUF to `artifacts\gguf\vantyx-ai-4b-q4.gguf`.
4. RUN_DIAGNOSTICS.bat, then RUN_MODEL.bat. Also RUN_VIDEO_FACTORY.bat, RUN_MCP_SETUP.bat, RUN_ALL.bat.

Old CPUs without AVX2 run much slower. Set `serve.threads` to your physical core count.
