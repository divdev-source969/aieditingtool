# MCP and business automation
Registry: `mcp/registry.json`. Everything is disabled by default.

    python -m vantyx.mcp list                 # PYTHONPATH=src
    python -m vantyx.mcp test demo            # set "enabled": true for agent use
    python -m vantyx.mcp agent "What does TEE-01 cost?"   # needs the server with 8192 context
    python -m vantyx.mcp opencode > opencode.json

Secrets go in `.env` or environment variables; the registry rejects literal values and output is redacted.

Approval: a tool runs without asking only if listed in `auto_approve` **and** its name has no write/spend
word. Without an interactive terminal the answer is no. This covers publishing, price changes, spending,
messaging, deletion, cancellation and refunds. It gates by tool name, so also give each token the smallest
permissions. The OpenCode export sets `ask` for every MCP tool.

The built-in client supports stdio and bearer-token HTTP. OAuth servers (Google, Fourthwall, Meta devtools)
should be used through OpenCode, which handles sign-in.

Official endpoints were checked by web search in December 2026 and may change; none was connected here.
Permissions: Meta needs a Meta app with ads scopes; GitHub a fine-grained token; Google a Cloud OAuth
client with Gmail, Drive or Sheets scopes; Fourthwall and others, account sign-in.
