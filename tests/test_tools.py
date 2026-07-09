"""Unit tests for the Finnhub tool functions (network mocked)."""
import tools


class FakeResp:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        return self._payload


def test_company_profile_ok(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResp({
        "name": "Apple Inc", "finnhubIndustry": "Technology",
        "marketCapitalization": 4600000, "exchange": "NASDAQ",
        "country": "US", "ipo": "1980-12-12", "shareOutstanding": 14690,
    }))
    out = tools.company_profile("AAPL")
    assert out["name"] == "Apple Inc"
    assert out["industry"] == "Technology"
    assert "error" not in out


def test_company_profile_empty_is_error(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResp({}))
    out = tools.company_profile("ZZZZ")
    assert "error" in out


def test_key_metrics_maps_fields(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResp({
        "metric": {"peBasicExclExtraTTM": 37.6, "52WeekHigh": 317.4,
                   "52WeekLow": 201.5, "grossMarginTTM": 47.8}
    }))
    out = tools.key_metrics("AAPL")
    assert out["pe_ratio"] == 37.6
    assert out["52_week_high"] == 317.4


def test_key_metrics_missing_is_error(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResp({"metric": {}}))
    assert "error" in tools.key_metrics("AAPL")


def test_recent_news_truncates_to_five(monkeypatch):
    items = [{"headline": f"h{i}", "source": f"s{i}"} for i in range(10)]
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResp(items))
    out = tools.recent_news("TSLA")
    assert len(out) == 5
    assert out[0] == {"headline": "h0", "source": "s0"}


def test_recent_news_empty_is_error(monkeypatch):
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: FakeResp([]))
    out = tools.recent_news("TSLA")
    assert isinstance(out, list) and "error" in out[0]
