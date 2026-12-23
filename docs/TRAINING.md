# Training
1. Put reviewed data in `datasets/private/marketing/` and `automation/` (.jsonl .json .csv .md .txt).
   The bundled examples are synthetic and excluded, so **workflow 1 fails until you add your own**.
   Aim for hundreds to thousands of examples per adapter.
2. GPU: `notebooks/train_colab.ipynb`, or the `train adapters` Action on a self-hosted runner labelled `gpu`.
3. Set `train.qlora` to true to use 4-bit loading for workflow 1 (needs bitsandbytes). Workflow 2 needs
   qlora=false because it merges adapter 1 into fp16 weights first.
4. Commit the adapter folders as `adapters/marketing` and `adapters/automation` (Git LFS), then run
   the build Action with mode=trained.

Checkpoints are saved each epoch and resumed only if data and settings are unchanged. Reports: artifacts/reports.
Set `base_revision` in configs/default.json to a commit hash for reproducible builds.

Record format:

    {"messages":[{"role":"user","content":".."},{"role":"assistant","content":".."}]}

Tool examples add `tools` and `tool_calls`; see datasets/examples/automation.jsonl.

Before trusting the model, replace datasets/examples/benchmark_cases.json with your own held-out cases.
