"""Local demo MCP server with fake shop data (no credentials). For connection and approval tests."""
from mcp.server.fastmcp import FastMCP

app = FastMCP("demo-shop")
PRICES = {"TEE-01": 24.0, "MUG-02": 14.5}


@app.tool()
def get_price(sku: str) -> str:
    """Read the price of a demo product."""
    return f"{sku}: {PRICES[sku]} USD" if sku in PRICES else f"unknown sku {sku}"


@app.tool()
def update_price(sku: str, price: float) -> str:
    """Change the price of a demo product (needs approval)."""
    if sku not in PRICES or price <= 0:
        return "rejected: unknown sku or non-positive price"
    PRICES[sku] = price
    return f"{sku} is now {price} USD"


if __name__ == "__main__":
    app.run()
