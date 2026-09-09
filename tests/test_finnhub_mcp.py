"""Tests for the Finnhub MCP server and its HTTP client.

Network is mocked throughout, so this runs in CI with no API key. Most tests exercise
the plain client; the last two cover the MCP server wrapper.
"""
import asyncio

from mcp_servers.finnhub import client as client_module
from mcp_servers.finnhub import server
from mcp_servers.finnhub.client import FinnhubClient


class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def fake_get(payload):
    """A stand-in for requests.get that always returns `payload`."""
    return lambda *a, **k: FakeResp(payload)


# --- client: company_profile ---

def test_company_profile_maps_fields(monkeypatch):
    monkeypatch.setattr(client_module.requests, "get", fake_get({
        "name": "Apple Inc", "finnhubIndustry": "Technology",
        "marketCapitalization": 4600000, "exchange": "NASDAQ",
        "country": "US", "ipo": "1980-12-12", "shareOutstanding": 14690,
    }))
    out = FinnhubClient(api_key="x").company_profile("AAPL")
    assert out["name"] == "Apple Inc"
    assert out["industry"] == "Technology"
    assert "error" not in out


def test_company_profile_empty_returns_error(monkeypatch):
    monkeypatch.setattr(client_module.requests, "get", fake_get({}))
    assert "error" in FinnhubClient(api_key="x").company_profile("ZZZZ")


# --- client: key_metrics ---

def test_key_metrics_maps_fields(monkeypatch):
    monkeypatch.setattr(client_module.requests, "get", fake_get({
        "metric": {"peBasicExclExtraTTM": 37.6, "52WeekHigh": 317.4, "52WeekLow": 201.5}
    }))
    out = FinnhubClient(api_key="x").key_metrics("AAPL")
    assert out["pe_ratio"] == 37.6
    assert out["52_week_high"] == 317.4


def test_key_metrics_missing_returns_error(monkeypatch):
    monkeypatch.setattr(client_module.requests, "get", fake_get({"metric": {}}))
    assert "error" in FinnhubClient(api_key="x").key_metrics("AAPL")


# --- client: recent_news ---

def test_recent_news_maps_and_limits(monkeypatch):
    items = [{"headline": f"h{i}", "source": f"s{i}"} for i in range(10)]
    monkeypatch.setattr(client_module.requests, "get", fake_get(items))
    out = FinnhubClient(api_key="x").recent_news("TSLA")
    assert len(out) == 5                                  # default limit
    assert out[0] == {"headline": "h0", "source": "s0"}


def test_recent_news_empty_returns_error(monkeypatch):
    monkeypatch.setattr(client_module.requests, "get", fake_get([]))
    out = FinnhubClient(api_key="x").recent_news("TSLA")
    assert isinstance(out, list) and "error" in out[0]


# --- server wrapper ---

def test_server_lists_three_tools():
    tools = asyncio.run(server.mcp.list_tools())
    assert {t.name for t in tools} == {"company_profile", "key_metrics", "recent_news"}


def test_server_tool_delegates_to_client(monkeypatch):
    monkeypatch.setattr(server.client, "company_profile",
                        lambda ticker: {"name": "Fake Co", "ticker": ticker})
    assert server.company_profile("AAPL") == {"name": "Fake Co", "ticker": "AAPL"}
