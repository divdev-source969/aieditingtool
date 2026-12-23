# What was actually executed (build sandbox: Ubuntu 24.04, 1 CPU, 3.9 GB RAM, no GPU, no Hugging Face)

| Item | Status | Evidence |
|---|---|---|
| Workflows 1-6 | Executed (workflow 6 source-only) on a **tiny test model** with the real Qwen3 tokenizer, real llama.cpp b13400 | docs/evidence/SMOKE_* |
| Workflows 1-6 on real Qwen3-4B | **NOT executed** | - |
| Workflow 6 | Executed source-only (no model) | MANIFEST.json |
| Workflow 0 | Ran 1-6 end to end on the test model with `--source-only`, then `--resume` skipped all six | docs/evidence/SMOKE_* |
| VANTYX training | **NOT done**. No business dataset exists yet | - |
| vantyx-ai-4b-q4.gguf | **Does NOT exist** | - |
| 4B memory | Measured with **synthetic** weights only | docs/MEMORY_REPORT.md |
| Unit and integration tests | 15 passed | tests/ |
| Sample video | Rendered 1080x1920, 10 s, title cards | video/sample_ad.json |
| GitHub Actions | actionlint checked; **never run on GitHub** | - |
| OpenCode | Tool round trip with scripted model; transport test with llama-server | docs/evidence/opencode_test.txt |
| Ollama | **Not tested** | - |
| Windows | **Not tested** (binaries pinned with checksum; launchers written) | - |
| QLoRA, GPU training, Colab notebook | **Not tested** | - |
| External MCP services | **Not connected** (no credentials); local demo server tested | tests/ |

The Ponytail skill files were read and their approach applied in this chat session. The `/ponytail full`
slash command and independent review agents are Claude Code features and were not run.
