# Troubleshooting
- Exit 3: read the message and artifacts/logs/diagnostic-preflight.json.
- Server exit -9 or 137: out of memory. Lower serve.context, use kv_type q4_0, close programs.
- "synthetic records were excluded": add your data (docs/TRAINING.md).
- "parent adapter changed": rerun workflow 2.
- Benchmark failed: read artifacts/benchmarks/benchmark.md. A Q3_K_M fallback is built beside the Q4 file;
  to ship it, set quantize.type and model_file in a config and rerun workflow 5.
- Port in use: Ollama also uses 11434; stop it or change serve.port.
- GitHub job out of disk: the build workflow frees space first; larger runners help.
