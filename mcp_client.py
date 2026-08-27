"""Synchronous client for talking to an MCP server over HTTP.

The agent's LangGraph nodes are sync, but the MCP client API is async, so each helper
wraps a short-lived session in asyncio.run(). One connection per call for now - fine at
this scale; connection reuse is a later optimization.
"""
import os
import json
import asyncio

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

MCP_FINNHUB_URL = os.getenv("MCP_FINNHUB_URL", "http://127.0.0.1:8002/mcp")


async def _with_session(url, coro_fn):
    async with streamable_http_client(url) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            return await coro_fn(session)


def _tools_to_schemas(tools) -> list:
    """Convert MCP Tool objects into OpenAI-style function schemas."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            },
        }
        for t in tools
    ]


def _parse_result(content) -> object:
    """Parse a tool's content blocks. MCP emits one block per list item, so a single
    block is the value itself and multiple blocks reassemble the list."""
    texts = [c.text for c in content if getattr(c, "type", None) == "text"]
    if not texts:
        return None
    parsed = [json.loads(t) for t in texts]
    return parsed[0] if len(parsed) == 1 else parsed


def list_tool_schemas(url: str = MCP_FINNHUB_URL) -> list:
    """Fetch the server's tools as OpenAI-style function schemas (single source of truth)."""
    async def _fn(session):
        resp = await session.list_tools()
        return _tools_to_schemas(resp.tools)

    return asyncio.run(_with_session(url, _fn))


def call_tool(name: str, arguments: dict, url: str = MCP_FINNHUB_URL):
    """Call a tool over MCP and return its parsed result (a dict or list)."""
    async def _fn(session):
        res = await session.call_tool(name, arguments)
        return _parse_result(res.content)

    return asyncio.run(_with_session(url, _fn))
