"""LoRA / QLoRA training, evaluation and adapter merging."""
import json, math, os, time
from pathlib import Path
from .common import Incomplete, StageError, PreflightError, art, gguf_path, log, path, sha256, write_json, ram_mb
from . import data as datamod


def encode(tok, rec, max_length):
    """One sample per assistant turn; loss only on that turn. Returns (samples, skipped)."""
    out, skipped = [], 0
    msgs, kw = rec["messages"], {"tools": rec.get("tools"), "enable_thinking": False, "tokenize": False}
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        full = tok.apply_chat_template(msgs[: i + 1], **kw)
        prompt = tok.apply_chat_template(msgs[:i], add_generation_prompt=True, **kw)
        ids = tok(full, add_special_tokens=False)["input_ids"]
        pre = tok(prompt, add_special_tokens=False)["input_ids"]
        if ids[: len(pre)] != pre:
            raise StageError("chat template is not prefix-stable for this tokenizer; cannot mask labels")
        if len(ids) > max_length:  # truncating would teach cut-off answers
            skipped += 1
            continue
        out.append({"input_ids": ids, "labels": [-100] * len(pre) + ids[len(pre):]})
    return out, skipped


def _collate(pad_id):
    def fn(batch):
        import torch
        n = max(len(x["input_ids"]) for x in batch)
        pad = lambda key, v: torch.tensor([x[key] + [v] * (n - len(x[key])) for x in batch])
        ids = pad("input_ids", pad_id)
        mask = torch.tensor([[1] * len(x["input_ids"]) + [0] * (n - len(x["input_ids"])) for x in batch])
        return {"input_ids": ids, "attention_mask": mask, "labels": pad("labels", -100)}
    return fn


def adapter_dir(cfg, name):
    return art(cfg, "adapters", name)


def _load_base(cfg, quantized=False):
    import torch
    from transformers import AutoModelForCausalLM
    gpu = torch.cuda.is_available()
    # CPU: train.dtype=bfloat16 halves memory, which a 4B model needs on a 16 GB machine.
    kw = {"torch_dtype": torch.float16 if gpu else getattr(torch, cfg["train"].get("dtype", "float32"))}
    if gpu:
        kw["device_map"] = {"": 0}
    if quantized:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = cfg["base_model"]
    local = path(base)
    rev = None if local.is_dir() else cfg.get("base_revision")
    return AutoModelForCausalLM.from_pretrained(str(local) if local.is_dir() else base, revision=rev, **kw)


def load_tokenizer(cfg):
    from transformers import AutoTokenizer
    local = path(cfg["base_model"])
    return AutoTokenizer.from_pretrained(str(local) if local.is_dir() else cfg["base_model"],
                                         revision=None if local.is_dir() else cfg.get("base_revision"))


def _adapter_hash(d):
    f = Path(d) / "adapter_model.safetensors"
    if not f.is_file():
        raise StageError(f"missing adapter weights: {f}")
    return sha256(f)


def train(cfg, name, sources, parent=None):
    """Train adapter `name`. `parent` is an adapter merged into the base first (sequential LoRA)."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    t, d = cfg["train"], cfg["data"]
    train_recs, val_recs, stats = datamod.load(
        sources, d["validation_fraction"], t["seed"], d.get("allow_synthetic", False))
    set_seed(t["seed"])
    tok = load_tokenizer(cfg)
    sets, skipped = [], 0
    for recs in (train_recs, val_recs):
        samples = []
        for r in recs:
            s, k = encode(tok, r, t["max_length"])
            samples += s
            skipped += k
        sets.append(samples)
    if not all(sets):
        raise StageError("no samples left after tokenization; raise train.max_length")
    stats.update(train_samples=len(sets[0]), validation_samples=len(sets[1]), too_long_skipped=skipped,
                 train_tokens=sum(len(x["input_ids"]) for x in sets[0]))
    out = adapter_dir(cfg, name)
    write_json(art(cfg, "reports", f"{name}_dataset.json"), stats)

    gpu = torch.cuda.is_available()
    qlora = bool(t.get("qlora")) and gpu
    if not gpu and not t.get("allow_cpu"):
        raise PreflightError("no CUDA GPU. Train on Colab (docs/TRAINING.md) or set train.allow_cpu")
    model = _load_base(cfg, quantized=qlora)
    if parent:
        if qlora:
            raise StageError("sequential training needs qlora=false (parent is merged into fp16 weights)")
        model = PeftModel.from_pretrained(model, adapter_dir(cfg, parent)).merge_and_unload()
    if qlora:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=t["lora_r"], lora_alpha=t.get("lora_alpha", t["lora_r"] * 2), lora_dropout=t.get("lora_dropout", 0.05),
        task_type="CAUSAL_LM", target_modules=t["target_modules"]))
    model.config.use_cache = False
    ckpt = art(cfg, "checkpoints", name)
    args = TrainingArguments(
        output_dir=str(ckpt), num_train_epochs=t["epochs"], per_device_train_batch_size=t["batch_size"],
        per_device_eval_batch_size=t["batch_size"], learning_rate=t["learning_rate"],
        gradient_accumulation_steps=t.get("accumulation", 1), logging_steps=t.get("logging_steps", 5),
        save_strategy="steps", save_steps=t.get("save_steps", 50), save_total_limit=1, eval_strategy="epoch", report_to=[], seed=t["seed"],
        fp16=gpu, use_cpu=not gpu, remove_unused_columns=False, label_names=["labels"],
        gradient_checkpointing=bool(t.get("gradient_checkpointing")) and (gpu or t.get("dtype") == "bfloat16"))
    if args.gradient_checkpointing:
        model.enable_input_require_grads()
    deadline = float(os.environ.get("VANTYX_DEADLINE") or "inf")
    step_limit = float(os.environ.get("VANTYX_STOP_AFTER_STEPS") or "inf")

    class Pause(TrainerCallback):
        steps = 0

        def on_step_end(self, args, state, control, **kw):
            self.steps += 1
            if time.time() >= deadline or self.steps >= step_limit:
                control.should_save = control.should_training_stop = True

    trainer = Trainer(model=model, args=args, train_dataset=sets[0], eval_dataset=sets[1], callbacks=[Pause()],
                      data_collator=_collate(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id))
    # Only resume checkpoints made with the same data and settings.
    from .common import fingerprint, path as p
    stamp = fingerprint([cfg["train"], cfg["data"], cfg["base_model"], parent], [p(s) for s in sources]
                        + ([adapter_dir(cfg, parent) / "adapter_model.safetensors"] if parent else []))
    mark = ckpt / "fingerprint.txt"
    last = None
    if mark.is_file() and mark.read_text() == stamp:
        last = get_last_checkpoint(str(ckpt))
    elif ckpt.exists():
        import shutil
        shutil.rmtree(ckpt)
    ckpt.mkdir(parents=True, exist_ok=True)
    mark.write_text(stamp)
    baseline = ckpt / "baseline.json"  # keep the untrained loss across resumed runs
    if baseline.is_file():
        before = json.loads(baseline.read_text())
    else:
        before = trainer.evaluate()["eval_loss"]
        write_json(baseline, before)
    result = trainer.train(resume_from_checkpoint=last)
    done, total = trainer.state.global_step, trainer.state.max_steps
    if done < total:
        raise Incomplete(f"{name}: paused at step {done}/{total}; run again to continue")
    after = trainer.evaluate()["eval_loss"]
    if not math.isfinite(result.training_loss) or not math.isfinite(after):
        raise StageError("training diverged (non-finite loss); lower train.learning_rate")
    model.save_pretrained(out)
    write_json(out / "vantyx_meta.json", {
        "base_model": cfg["base_model"], "base_revision": cfg.get("base_revision"),
        "parent": parent, "parent_sha256": _adapter_hash(adapter_dir(cfg, parent)) if parent else None})
    report = {"adapter": name, "train_loss": result.training_loss, "eval_loss_before": before,
              "eval_loss_after": after, "qlora": qlora, "device": "cuda" if gpu else "cpu",
              "synthetic_records_used": stats["synthetic_used"]}
    write_json(art(cfg, "reports", f"{name}_training.json"), report)
    log.info("%s: eval loss %.3f -> %.3f", name, before, after)
    return report


def verify_adapter(cfg, name, parent=None):
    import json
    d = adapter_dir(cfg, name)
    h = _adapter_hash(d)
    try:
        meta = json.loads((d / "vantyx_meta.json").read_text())
    except (OSError, ValueError) as e:
        raise StageError(f"{name}: adapter metadata unreadable: {e}")
    if meta["base_model"] != cfg["base_model"] or meta.get("base_revision") != cfg.get("base_revision"):
        raise StageError(f"{name}: adapter was trained on a different base model")
    if meta.get("parent") != parent or (parent and meta["parent_sha256"] != _adapter_hash(adapter_dir(cfg, parent))):
        raise StageError(f"{name}: parent adapter changed after training; retrain {name}")
    return h


def merge(cfg):
    """base -> +marketing -> +automation, saved as a new directory. Inputs are not modified."""
    import torch
    from peft import PeftModel
    verify_adapter(cfg, "marketing")
    verify_adapter(cfg, "automation", parent="marketing")
    total, avail = ram_mb()
    log.info("merging on CPU/GPU; a 4B fp16 model needs about 10 GB of memory (available: %s MiB)", avail)
    model = _load_base(cfg)
    for name in ("marketing", "automation"):
        model = PeftModel.from_pretrained(model, adapter_dir(cfg, name)).merge_and_unload()
    tok = load_tokenizer(cfg)
    if len(tok) > model.get_input_embeddings().num_embeddings:
        raise StageError("tokenizer has more tokens than the model embedding table")
    if not tok.chat_template:
        raise StageError("tokenizer has no chat template")
    out = art(cfg, "merged")
    model.config.use_cache = True
    model.to(torch.float16).save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)


def verify_merged(cfg):
    d = art(cfg, "merged")
    missing = [f for f in ("config.json", "tokenizer.json", "tokenizer_config.json") if not (d / f).is_file()]
    if missing or not list(d.glob("*.safetensors")):
        raise StageError(f"merged model incomplete: {missing or 'no weights'}")
