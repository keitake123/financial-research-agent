"""MCP server exposing SEC EDGAR tools.

Two ways to run it:
    python -m mcp_servers.sec_edgar.server                          # stdio (default)
    python -m mcp_servers.sec_edgar.server --transport http --port 8003

Set SEC_USER_AGENT to your contact - SEC requires an identifying User-Agent header.
The docstrings below are the tool descriptions a client (or router model) sees.
"""
import argparse

from mcp.server.mcpserver import MCPServer

from .client import SECEdgarClient

mcp = MCPServer("sec_edgar")
client = SECEdgarClient()


@mcp.tool()
def recent_filings(ticker: str, form_type: str = "10-K", limit: int = 5) -> list:
    """List a company's recent SEC filings of a form type (10-K, 10-Q, 8-K) with links."""
    return client.recent_filings(ticker, form_type, limit)


@mcp.tool()
def company_facts(ticker: str) -> dict:
    """Latest key financials from SEC XBRL data: revenue, net income, assets, liabilities, equity."""
    return client.company_facts(ticker)


@mcp.tool()
def filing_text(ticker: str, query: str, form_type: str = "10-K") -> dict:
    """Search the latest filing of a type for a keyword and return the surrounding text snippet."""
    return client.filing_text(ticker, form_type, query=query)


def main():
    parser = argparse.ArgumentParser(description="SEC EDGAR MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--port", type=int, default=8003)
    args = parser.parse_args()

    if args.transport == "http":
        mcp.run(transport="streamable-http", host="127.0.0.1", port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
