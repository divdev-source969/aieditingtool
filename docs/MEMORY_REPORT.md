# Memory benchmark: Qwen3-4B shape, Q4_K_M

**SYNTHETIC WEIGHTS.** The file has Qwen3-4B's exact shapes (4,022,468,096 parameters; 216 Q4_K, 37 Q6_K,
145 F32 tensors) but all weights are zero. llama.cpp b13400, CPU, file 2381.6 MiB.
This is strong evidence for memory use and no evidence about quality. Speeds are from a 1-CPU sandbox
with a short prompt and are not a prediction for your laptop.

| Context | KV cache | mmap | Peak RSS MiB | Gen tok/s (1 CPU sandbox) |
|---|---|---|---|---|
| 2048 | f16 | off | 3110 | 2.21 |
| 2048 | q8_0 | off | 2980 | 2.29 |
| 2048 | q8_0 | on | 3796 | 2.56 |
| 4096 | q8_0 | off | 3134 | 2.56 |
| 8192 | q8_0 | off | 3428 | 2.17 |
| 12288 | q8_0 | off | 3746 | 1.8 |
| 16384 | q8_0 | off | **OOM, did not start** | - |
| 16384 | q4_0 | off | 3476 | 1.99 |

Peak is the llama-server process only, **excluding the operating system**. A laptop with 4 GB *total*
RAM will swap or fail on Windows, which itself needs a large share of that. A 4 GB process budget is met
up to 12288 (q8_0) and 16384 (q4_0); the margin above 8192 is small.

- Default: 2048 context, q8_0 KV, mmap off. mmap on used about 800 MiB more (weights repacked in memory while the file stays mapped).
- q4_0 KV saves memory but may reduce quality; compare on real weights.

**Real-weight benchmark: not run.** Run the `build real 4B` Action or `python main.py --workflow 5`;
it writes `artifacts/benchmarks/benchmark.md` with the weight type stated.
