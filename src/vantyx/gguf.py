"""GGUF conversion, validation and quantization via the pinned llama.cpp."""
import sys
from .common import PreflightError, StageError, art, gguf_path, llama_bin, log, path, run, require_modules


def intermediate(cfg):
    return art(cfg, "gguf", "intermediate", "vantyx-f16.gguf")


def convert(cfg):
    script = path(cfg["llama_dir"]) / "src" / "convert_hf_to_gguf.py"
    if not script.is_file():
        raise PreflightError("llama.cpp converter not found. Run: python scripts/setup_llama.py")
    require_modules("torch", "transformers", "gguf")
    out = intermediate(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.gguf")
    run([sys.executable, script, art(cfg, "merged"), "--outfile", tmp, "--outtype", "f16"])
    validate(tmp)
    tmp.replace(out)


def validate(p, expect_quantized=False):
    """Check header, architecture, tokenizer and chat template. Returns a summary."""
    require_modules("gguf")
    from gguf import GGUFReader
    if not p.is_file() or p.stat().st_size < 1024:
        raise StageError(f"GGUF missing or truncated: {p}")
    with open(p, "rb") as f:
        if f.read(4) != b"GGUF":
            raise StageError(f"not a GGUF file: {p}")
    try:
        r = GGUFReader(p)
        fields = r.fields
        val = lambda k: fields[k].contents() if k in fields else None
        arch = val("general.architecture")
        tokens = val("tokenizer.ggml.tokens")
        types = sorted({t.tensor_type.name for t in r.tensors})
        need = {"architecture": arch, "vocabulary": tokens, "tokenizer model": val("tokenizer.ggml.model"),
                "eos token": val("tokenizer.ggml.eos_token_id"), "chat template": val("tokenizer.chat_template"),
                "context length": val(f"{arch}.context_length"), "tensors": r.tensors}
        # Truncated files have tensor offsets past the end.
        end = max(int(t.data_offset) + int(t.n_bytes) for t in r.tensors)
    except StageError:
        raise
    except Exception as e:
        raise StageError(f"corrupt GGUF {p.name}: {e}")
    missing = [k for k, v in need.items() if v is None or (hasattr(v, "__len__") and not len(v))]
    if missing:
        raise StageError(f"{p.name}: missing {', '.join(missing)}")
    if end > p.stat().st_size:
        raise StageError(f"{p.name}: file is truncated")
    if expect_quantized and not any(t.startswith(("Q", "IQ")) for t in types):
        raise StageError(f"{p.name}: no quantized tensors")
    return {"architecture": arch, "vocab_size": len(tokens), "tensors": len(r.tensors),
            "tensor_types": types, "size_bytes": p.stat().st_size}


def quantize(cfg):
    q = cfg["quantize"]
    exe = llama_bin(cfg, "llama-quantize")
    targets = [(gguf_path(cfg), q["type"])]
    if q.get("fallback_type"):
        fb = gguf_path(cfg).with_name(gguf_path(cfg).stem + f"-{q['fallback_type'].lower()}.gguf")
        targets.append((fb, q["fallback_type"]))
    for out, qtype in targets:
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".partial.gguf")
        run([exe, intermediate(cfg), tmp, qtype])
        log.info("%s %s", qtype, validate(tmp, expect_quantized=True))
        tmp.replace(out)
