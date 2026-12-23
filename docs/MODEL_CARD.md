# Model card: VANTYX AI 4B (planned; not yet trained)
- Base: Qwen/Qwen3-4B, Apache-2.0, Qwen3 architecture and tokenizer, 4.02B parameters.
- Why: text-only, permissive, supported by the pinned llama.cpp converter and by transformers 4.57.
- Considered: Qwen3.5-4B is newer and may be stronger, but is multimodal and needs a newer
  transformers; it was not evaluated or tested here. Changing base needs a new shape benchmark.
- Method: LoRA (marketing), then LoRA (automation), merged; quantized Q4_K_M.
- Thinking mode is off in training and serving so prompts match.
- Limits: no live knowledge; may invent facts; a person must check claims in ads and approve actions.
- Quality and tool reliability: **not measured** (no trained model).
