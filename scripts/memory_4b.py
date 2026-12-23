"""Measure llama.cpp memory use for the exact Qwen3-4B shape without the real weights.

Writes an all-zero f16 GGUF with Qwen3-4B's tensors (sparse file, almost no disk), quantizes it with
the real llama-quantize, then loads it in llama-server and records peak memory per context size.
Memory depends on tensor shapes and types, not values. Speed is indicative only; output is garbage.
Needs about 6 GB of disk and the smoke model (for the real Qwen3 tokenizer metadata)."""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vantyx import gguf, serve
from vantyx.common import StageError, art, load_config, llama_bin, run, setup_logging, write_json

H, FF, LAYERS, HEADS, KV_HEADS, HEAD_DIM, VOCAB = 2560, 9728, 36, 32, 8, 128, 151936  # Qwen3-4B config.json


def write_shape(template, out):
    import numpy as np
    from gguf import GGMLQuantizationType as Q, GGUFReader, GGUFValueType, GGUFWriter
    over = {"qwen3.block_count": LAYERS, "qwen3.embedding_length": H, "qwen3.feed_forward_length": FF,
            "qwen3.attention.head_count": HEADS, "qwen3.attention.head_count_kv": KV_HEADS,
            "qwen3.attention.key_length": HEAD_DIM, "qwen3.attention.value_length": HEAD_DIM,
            "qwen3.context_length": 40960}
    w = GGUFWriter(str(out), "qwen3")
    for key, field in GGUFReader(template).fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        vtype = field.types[0]
        sub = field.types[-1] if vtype == GGUFValueType.ARRAY else None
        w.add_key_value(key, over.get(key, field.contents()), vtype, sub_type=sub)

    def add(name, shape):
        f32 = len(shape) == 1
        nbytes = int(np.prod(shape)) * (4 if f32 else 2)
        w.add_tensor_info(name, shape, np.dtype("float32" if f32 else "float16"), nbytes,
                          raw_dtype=Q.F32 if f32 else Q.F16)
        return nbytes

    q, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    total = add("token_embd.weight", (VOCAB, H)) + add("output_norm.weight", (H,))
    params = VOCAB * H + H
    for i in range(LAYERS):
        for name, shape in (("attn_norm", (H,)), ("attn_q", (q, H)), ("attn_k", (kv, H)), ("attn_v", (kv, H)),
                            ("attn_output", (H, q)), ("attn_q_norm", (HEAD_DIM,)), ("attn_k_norm", (HEAD_DIM,)),
                            ("ffn_norm", (H,)), ("ffn_gate", (FF, H)), ("ffn_up", (FF, H)), ("ffn_down", (H, FF))):
            total += add(f"blk.{i}.{name}.weight", shape)
            params += shape[0] * (shape[1] if len(shape) > 1 else 1)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    w.close()
    with open(out, "r+b") as f:  # zero tensor data as a sparse hole (+alignment padding)
        f.truncate(f.seek(0, 2) + total + 32 * 500)
    return params


def main():
    cfg = load_config()
    setup_logging(cfg)
    template = gguf.intermediate(load_config(ROOT / "configs" / "smoke.json"))
    if not template.is_file():
        sys.exit("run the smoke pipeline first (see README)")
    work = art(cfg, "memory_4b")
    work.mkdir(parents=True, exist_ok=True)
    f16 = work / "shape-f16.gguf"
    params = write_shape(template, f16)
    qtype = sys.argv[1] if len(sys.argv) > 1 else "Q4_K_M"
    model = work / f"SHAPE-ONLY-qwen3-4b-{qtype}.gguf"
    if not model.is_file():
        tmp = model.with_suffix(".partial.gguf")
        run([llama_bin(cfg, "llama-quantize"), f16, tmp, qtype])
        tmp.replace(model)
    f16.unlink()
    report_file = art(cfg, "benchmarks", f"memory_4b_{qtype}.json")
    report = {"what": "Qwen3-4B SHAPE with zero weights, not a trained model", "quantization": qtype,
              "parameters": params, "file_mb": round(model.stat().st_size / 2**20), "results": []}
    for ctx, kv_type in [(2048, "q8_0"), (2048, "f16"), (4096, "q8_0"), (8192, "q8_0"), (16384, "q8_0")]:
        c = json.loads(json.dumps(cfg))
        c["serve"]["kv_type"] = kv_type
        row = {"context": ctx, "kv": kv_type}
        try:
            with serve.Server(c, model, ctx, 18435) as s:
                prompt = [100 + i % 1000 for i in range(ctx - 16)]  # fill the whole KV cache once
                if ctx <= 2048:
                    t = serve.request(s.url + "/completion", {"prompt": prompt, "n_predict": 8, "cache_prompt": False}, 900)
                    row["prompt_tok_s"] = round(t["timings"]["prompt_per_second"], 1)
                    row["gen_tok_s"] = round(t["timings"]["predicted_per_second"], 1)
                    row["filled_context"] = True
                else:
                    serve.request(s.url + "/completion", {"prompt": prompt[:256], "n_predict": 4}, 900)
                    row["filled_context"] = False
                row.update(load_s=s.load_s, peak_rss_mb=serve.peak_rss_mb(s.proc))
        except (StageError, OSError, KeyError) as e:
            row["error"] = str(e)[-800:]
        report["results"].append(row)
        print(row, flush=True)
        write_json(report_file, report)


if __name__ == "__main__":
    main()
