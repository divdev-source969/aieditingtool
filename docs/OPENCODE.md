# OpenCode
1. Start the server with enough context: `python main.py serve --config configs/opencode.json` (8192).
2. Copy `opencode/opencode.json.example` to `opencode.json` in your project.
3. `opencode run -m vantyx/vantyx-ai-4b "..."`

2K context does **not** work with OpenCode: its lean prompt measured 5371 tokens (7216 with default tools).
The example turns off four tools and asks before edit, bash and MCP calls.
For 16K use `configs/opencode-16k.json` (q4_0 KV) and raise `limit.context`.

Tested with OpenCode 1.19.6: a tool round trip with a scripted model, and request acceptance by
llama-server with a test model. Whether the real 4B calls tools reliably is **untested**.

Ollama: `ollama create vantyx -f opencode/Modelfile`; Ollama uses port 11434 too, and its tool-calling
template for this GGUF is **untested**. llama-server is the supported path.

Endpoints: /health, /v1/models, /v1/chat/completions (streaming). The server binds to 127.0.0.1,
allows only localhost origins, and has no API key: do not expose it.
