# VANTYX AI FACTORY
BUILD. TRAIN. QUANTIZE. AUTOMATE.

Seven workflows that fine-tune Qwen3-4B with two LoRA adapters, convert to GGUF, quantize to Q4_K_M,
measure memory, and package a release.

**Status: the VANTYX model has not been trained and `vantyx-ai-4b-q4.gguf` does not exist yet.**
See [docs/STATUS.md](docs/STATUS.md) for what was actually executed.

## Run it on GitHub
1. Extract the ZIP, then push the *contents* of `VANTYX-AI-FACTORY/` to a new repository (include the hidden `.github` folder; `git push` does, drag-and-drop may not).
2. Actions tab:
   - **ci** runs on every push: tests, all workflows on a tiny test model, synthetic 4B memory benchmark.
   - **build real 4B Q4_K_M GGUF** (manual): `mode=base` builds untrained Qwen3-4B; `mode=trained` needs `adapters/`.
3. Download results from the run's *Artifacts* section. A ~2.5 GB artifact counts against storage quota on private repositories, and exceeds the 2 GiB per-file limit of GitHub Releases.

GitHub's standard runners have no GPU: train with `notebooks/train_colab.ipynb` (see [docs/TRAINING.md](docs/TRAINING.md)).

## Run it locally
```
python main.py diagnostics
python scripts/setup_llama.py
python main.py                 # workflow 0: runs 1-6, stops at the first failure
python main.py --workflow 5
python main.py --resume
python main.py --skip-training
python main.py --rebuild gguf  # workflows 4-5
python main.py --rebuild zip   # workflow 6
python main.py serve           # OpenAI-compatible server on 127.0.0.1:11434
```

| # | Workflow | Output |
|---|---|---|
| 0 | Orchestrator | preflight, ordering, verification, diagnostics |
| 1 | Marketing LoRA | artifacts/adapters/marketing |
| 2 | Automation LoRA, trained on top of 1 | artifacts/adapters/automation |
| 3 | Merge (base, then 1, then 2) | artifacts/merged |
| 4 | GGUF f16 | artifacts/gguf/intermediate |
| 5 | Q4_K_M and benchmark gate | artifacts/gguf, artifacts/benchmarks |
| 6 | Release ZIP | dist/VANTYX-AI-FACTORY.zip |

Exit codes: 0 ok, 1 stage failed, 2 bad config, 3 missing dependency or resource.

Layout: `src/vantyx` code, `workflows/` one folder per workflow, `configs/`, `datasets/`, `mcp/`, `video/`, `tests/`.
