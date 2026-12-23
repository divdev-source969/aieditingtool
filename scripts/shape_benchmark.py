"""SYNTHETIC memory benchmark: a GGUF with Qwen3-4B's exact tensor shapes and zero weights,
quantized by the real llama-quantize to Q4_K_M. Memory use depends on shapes and types, so this
estimates the real model's RAM. It says NOTHING about output quality, and speed is indicative only.

Usage: python scripts/shape_benchmark.py TEMPLATE.gguf   (any Qwen3 GGUF with the Qwen3 tokenizer,
e.g. artifacts/smoke/gguf/intermediate/vantyx-f16.gguf)"""
import json, os, platform, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vantyx import serve  # noqa: E402
from vantyx.common import load_config, llama_bin, run, write_json  # noqa: E402

# Qwen/Qwen3-4B config.json
LAYERS, HIDDEN, FF, HEADS, KV_HEADS, HEAD_DIM, VOCAB = 36, 2560, 9728, 32, 8, 128, 151936
F16, F32 = 1, 0


def shapes(name):
    """Shapes in GGUF order (fastest dimension first)."""
    if name in ("token_embd.weight", "output.weight"):
        return (HIDDEN, VOCAB), F16
    part = name.split(".", 2)[-1] if name.startswith("blk.") else name
    table = {"attn_q.weight": (HIDDEN, HEADS * HEAD_DIM), "attn_k.weight": (HIDDEN, KV_HEADS * HEAD_DIM),
             "attn_v.weight": (HIDDEN, KV_HEADS * HEAD_DIM), "attn_output.weight": (HEADS * HEAD_DIM, HIDDEN),
             "ffn_gate.weight": (HIDDEN, FF), "ffn_up.weight": (HIDDEN, FF), "ffn_down.weight": (FF, HIDDEN)}
    if part in table:
        return table[part], F16
    if part in ("attn_q_norm.weight", "attn_k_norm.weight"):
        return (HEAD_DIM,), F32
    if part.endswith("norm.weight"):
        return (HIDDEN,), F32
    raise SystemExit(f"unexpected tensor in template: {name}")


def build(template, out):
    import gguf
    r = gguf.GGUFReader(template)
    w = gguf.GGUFWriter(out, "qwen3")
    override = {"block_count": LAYERS, "embedding_length": HIDDEN, "feed_forward_length": FF,
                "attention.head_count": HEADS, "attention.head_count_kv": KV_HEADS,
                "attention.key_length": HEAD_DIM, "attention.value_length": HEAD_DIM, "context_length": 40960}
    for key, f in r.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        short = key.split(".", 1)[1] if key.startswith("qwen3.") else None
        value = override.get(short, f.contents())
        if key == "tokenizer.ggml.tokens":
            value = value + [f"<pad{i}>" for i in range(VOCAB - len(value))]
        if key == "tokenizer.ggml.token_type":
            value = value + [4] * (VOCAB - len(value))
        sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(key, value, f.types[0], sub_type=sub)
    names = []
    for t in r.tensors:
        if t.name.startswith("blk.0."):
            names += [t.name.replace("blk.0.", f"blk.{i}.") for i in range(LAYERS)]
        elif not t.name.startswith("blk."):
            names.append(t.name)
    params = 0
    for name in names:
        shape, dtype = shapes(name)
        n = 1
        for d in shape:
            n *= d
        params += n
        nbytes = n * (2 if dtype == F16 else 4)
        w.add_tensor_info(name, list(reversed(shape)), __import__("numpy").dtype("float16" if dtype == F16 else "float32"), nbytes)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    end = w.fout[0].tell()
    w.close()
    align = 32
    size = (end + align - 1) // align * align
    for name in names:
        shape, dtype = shapes(name)
        n = 1
        for d in shape:
            n *= d
        size += (n * (2 if dtype == F16 else 4) + align - 1) // align * align
    os.truncate(out, size)  # sparse file: the zero weights use no disk space
    return params


def main():
    cfg = load_config()
    work = ROOT / "artifacts" / "synthetic"
    work.mkdir(parents=True, exist_ok=True)
    f16, q4 = work / "shape-f16.gguf", work / "qwen3-4b-SHAPE-ONLY-q4_k_m.gguf"
    if not q4.is_file():
        params = build(sys.argv[1], f16)
        print(f"parameters: {params:,}")
        run([llama_bin(cfg, "llama-quantize"), f16, q4.with_suffix(".tmp.gguf"), "Q4_K_M"])
        q4.with_suffix(".tmp.gguf").replace(q4)
        f16.unlink()
    out = work / "shape_benchmark.json"
    report = {"weights": "SYNTHETIC (zeros, Qwen3-4B shapes) - not a trained model", "quantization": "Q4_K_M",
              "file_mib": round(q4.stat().st_size / 2**20, 1), "host": f"{platform.system()}, {os.cpu_count()} CPU",
              "runs": []}
    matrix = [(2048, "f16", False), (2048, "q8_0", False), (2048, "q8_0", True), (4096, "q8_0", False),
              (8192, "q8_0", False), (12288, "q8_0", False), (16384, "q8_0", False), (16384, "q4_0", False)]
    for ctx, kv, mmap in matrix:
        cfg["serve"].update(kv_type=kv, mmap=mmap)
        cfg["benchmark"]["load_timeout_s"] = 200
        row = {"context": ctx, "kv": kv, "mmap": mmap}
        try:
            with serve.Server(cfg, q4, ctx, cfg["benchmark"]["port"], extra=() if mmap else ("--no-warmup",)) as s:
                row["load_s"] = s.load_s
                # A full-context prompt is slow on small CPUs; touching a quarter is enough because
                # llama.cpp allocates the KV cache for the whole context at startup.
                tm = serve.request(s.url + "/completion", {"prompt": "brand " * 200, "n_predict": 8})["timings"]
                row.update(peak_rss_mib=serve.peak_rss_mb(s.proc), generation_tok_s=round(tm["predicted_per_second"], 2))
        except Exception as e:  # recorded as a failed row, never hidden
            row["error"] = str(e)[:250]
        report["runs"].append(row)
        write_json(out, report)
        print(row, flush=True)


if __name__ == "__main__":
    main()
