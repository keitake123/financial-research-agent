"""Tests for the SEC EDGAR MCP server and its HTTP client. Network mocked, no keys needed."""
import asyncio

from mcp_servers.sec_edgar import client as client_module
from mcp_servers.sec_edgar import server
from mcp_servers.sec_edgar.client import SECEdgarClient


class FakeResp:
    def __init__(self, json_data=None, text=""):
        self._json = json_data
        self.text = text

    def raise_for_status(self):
        pass

    def json(self):
        return self._json


def route(monkeypatch, mapping):
    """Patch requests.get to dispatch by URL substring -> FakeResp."""
    def _get(url, *a, **k):
        for sub, resp in mapping.items():
            if sub in url:
                return resp
        raise AssertionError(f"unexpected URL: {url}")

    monkeypatch.setattr(client_module.requests, "get", _get)


TICKERS = FakeResp({"0": {"ticker": "AAPL", "cik_str": 320193, "title": "Apple Inc."}})


def test_cik_lookup_pads_to_10_digits(monkeypatch):
    route(monkeypatch, {"company_tickers": TICKERS})
    assert SECEdgarClient()._cik("aapl") == "0000320193"


def test_cik_unknown_ticker(monkeypatch):
    route(monkeypatch, {"company_tickers": TICKERS})
    assert SECEdgarClient()._cik("ZZZZ") is None


def test_recent_filings_filters_by_form(monkeypatch):
    submissions = FakeResp({"filings": {"recent": {
        "form": ["4", "10-K", "10-Q", "10-K"],
        "filingDate": ["2025-11-01", "2025-10-31", "2025-08-01", "2024-11-01"],
        "accessionNumber": ["0-1", "0000320193-25-000079", "0-3", "0000320193-24-000123"],
        "primaryDocument": ["f4.xml", "aapl-20250927.htm", "q.htm", "aapl-20240928.htm"],
    }}})
    route(monkeypatch, {"company_tickers": TICKERS, "submissions": submissions})
    out = SECEdgarClient().recent_filings("AAPL", "10-K", limit=5)
    assert len(out) == 2
    assert out[0]["form"] == "10-K"
    assert out[0]["url"].endswith("/000032019325000079/aapl-20250927.htm")


def test_recent_filings_none_of_form(monkeypatch):
    submissions = FakeResp({"filings": {"recent": {
        "form": ["4"], "filingDate": ["2025-11-01"],
        "accessionNumber": ["0-1"], "primaryDocument": ["f4.xml"]}}})
    route(monkeypatch, {"company_tickers": TICKERS, "submissions": submissions})
    assert "error" in SECEdgarClient().recent_filings("AAPL", "10-K")[0]


def test_company_facts_picks_latest_and_falls_back(monkeypatch):
    facts = FakeResp({"entityName": "Apple Inc.", "facts": {"us-gaap": {
        "Assets": {"units": {"USD": [
            {"end": "2023-09-30", "val": 350, "form": "10-K"},
            {"end": "2024-09-28", "val": 365, "form": "10-K"}]}},
        "Revenues": {"units": {"USD": [{"end": "2024-09-28", "val": 390, "form": "10-K"}]}},
    }}})
    route(monkeypatch, {"company_tickers": TICKERS, "companyfacts": facts})
    out = SECEdgarClient().company_facts("AAPL")
    assert out["total_assets"]["value"] == 365   # latest by end date
    assert out["revenue"]["value"] == 390        # concept fallback (Revenues) worked


def test_filing_text_returns_snippet(monkeypatch):
    submissions = FakeResp({"filings": {"recent": {
        "form": ["10-K"], "filingDate": ["2025-10-31"],
        "accessionNumber": ["0000320193-25-000079"], "primaryDocument": ["aapl.htm"]}}})
    doc = FakeResp(text="<html><body><p>Risks from artificial intelligence and competition.</p></body></html>")
    route(monkeypatch, {"company_tickers": TICKERS, "submissions": submissions,
                        "Archives/edgar/data": doc})
    out = SECEdgarClient().filing_text("AAPL", "10-K", query="artificial intelligence")
    assert "artificial intelligence" in out["snippet"].lower()


def test_filing_text_query_not_found(monkeypatch):
    submissions = FakeResp({"filings": {"recent": {
        "form": ["10-K"], "filingDate": ["2025-10-31"],
        "accessionNumber": ["0000320193-25-000079"], "primaryDocument": ["aapl.htm"]}}})
    doc = FakeResp(text="<html><body>Nothing relevant here.</body></html>")
    route(monkeypatch, {"company_tickers": TICKERS, "submissions": submissions,
                        "Archives/edgar/data": doc})
    out = SECEdgarClient().filing_text("AAPL", "10-K", query="quantum computing")
    assert "note" in out and "snippet" not in out


def test_server_lists_three_tools():
    tools = asyncio.run(server.mcp.list_tools())
    assert {t.name for t in tools} == {"recent_filings", "company_facts", "filing_text"}
