"""MCP server exposing the Finnhub tools.

Two ways to run it:
    python -m mcp_servers.finnhub.server                          # stdio (default)
    python -m mcp_servers.finnhub.server --transport http --port 8002

Each tool is a thin wrapper over FinnhubClient - the docstrings below are what a
client (or a router model) sees when it lists the tools, so they double as the
tool descriptions.
"""
import argparse

from mcp.server.mcpserver import MCPServer

from .client import FinnhubClient

mcp = MCPServer("finnhub")
client = FinnhubClient()


@mcp.tool()
def company_profile(ticker: str) -> dict:
    """Company profile: name, industry, market cap, exchange, country, IPO date."""
    return client.company_profile(ticker)


@mcp.tool()
def key_metrics(ticker: str) -> dict:
    """Key financials: P/E ratio, 52-week high/low, margins, ROE, revenue growth."""
    return client.key_metrics(ticker)


@mcp.tool()
def recent_news(ticker: str) -> list:
    """Up to 5 recent news headlines for the company (last 30 days)."""
    return client.recent_news(ticker)


def main():
    parser = argparse.ArgumentParser(description="Finnhub MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--port", type=int, default=8002)
    args = parser.parse_args()

    if args.transport == "http":
        mcp.run(transport="streamable-http", host="127.0.0.1", port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
