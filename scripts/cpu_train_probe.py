"""Time real LoRA training steps on CPU. Token ids are random: this measures cost, not quality."""
import json, os, platform, resource, sys, time
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

model_id = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-4B"
lengths = [int(x) for x in os.environ.get("PROBE_LENGTHS", "256,512").split(",")]
torch.set_num_threads(os.cpu_count())
flags = open("/proc/cpuinfo").read()
report = {"cpu": platform.processor() or platform.machine(), "threads": os.cpu_count(),
          "avx512_bf16": "avx512_bf16" in flags, "amx_bf16": "amx_bf16" in flags, "steps": []}


def peak_gb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)


def show(label):
    print(label, json.dumps(report), flush=True)


t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM", target_modules=[
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.config.use_cache = False
model.enable_input_require_grads()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.train()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
report.update(load_seconds=round(time.time() - t0), peak_rss_gb_after_load=peak_gb())
show("loaded")

for n in lengths:
    ids = torch.randint(100, 1000, (1, n))
    t0 = time.time()
    loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    sec = time.time() - t0
    report["steps"].append({"tokens": n, "seconds": round(sec, 1), "tokens_per_second": round(n / sec, 2),
                            "loss_finite": bool(torch.isfinite(loss)), "peak_rss_gb": peak_gb()})
    show("step")

tps = report["steps"][-1]["tokens_per_second"]
# Planning estimate for one adapter: 1000 examples x 300 tokens x 3 epochs.
report["estimated_hours_per_adapter"] = round(1000 * 300 * 3 / tps / 3600, 1)
show("result")
summary = os.environ.get("GITHUB_STEP_SUMMARY")
if summary:
    with open(summary, "a") as f:
        f.write("```json\n" + json.dumps(report, indent=2) + "\n```\n")
with open("probe.json", "w") as f:
    json.dump(report, f, indent=2)
