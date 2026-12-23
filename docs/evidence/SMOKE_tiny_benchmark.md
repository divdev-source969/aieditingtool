# Benchmark: smoke-tiny-q4.gguf

Weights: **smoke-tiny (not VANTYX)**. KV cache: q8_0. mmap: off.

File: 36.7 MiB. Budget: 4096 MiB (process peak, excludes the OS).

| Context | Peak RSS MiB | Load s | Prompt tok/s | Gen tok/s | Status |
|---|---|---|---|---|---|
| 2048 | 108 | 0.41 | 11317.3 | 136.1 | ok |
| 4096 | 109 | 0.4 | 6168.0 | 132.0 | ok |
| 8192 | 114 | 0.41 | 4096.4 | 105.6 | ok |

Tool accuracy: 1.0. Text accuracy: 1.0.
Result: PASS
