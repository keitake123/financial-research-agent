"""HTTP client for the Finnhub API.

No MCP in here on purpose - just the API calls, so this can be tested on its own
and reused by the MCP server. Each method returns plain data, or an {"error": ...}
dict when Finnhub has nothing for that ticker.
"""
import os
from datetime import datetime, timedelta, timezone

import requests

BASE_URL = "https://finnhub.io/api/v1"


class FinnhubClient:
    def __init__(self, api_key: str | None = None, base_url: str = BASE_URL):
        self.api_key = api_key or os.getenv("FINNHUB_API_KEY")
        self.base_url = base_url

    def _get(self, path: str, **params) -> object:
        params["token"] = self.api_key
        resp = requests.get(f"{self.base_url}/{path}", params=params, timeout=10)
        resp.raise_for_status()
        return resp.json()

    def company_profile(self, ticker: str) -> dict:
        data = self._get("stock/profile2", symbol=ticker)
        if not data:
            return {"error": f"No profile found for {ticker}"}
        return {
            "name": data.get("name"),
            "industry": data.get("finnhubIndustry"),
            "market_cap": data.get("marketCapitalization"),
            "exchange": data.get("exchange"),
            "country": data.get("country"),
            "ipo": data.get("ipo"),
            "shares_outstanding": data.get("shareOutstanding"),
        }

    def key_metrics(self, ticker: str) -> dict:
        metric = self._get("stock/metric", symbol=ticker, metric="all").get("metric", {})
        if not metric:
            return {"error": f"No metrics found for {ticker}"}
        return {
            "pe_ratio": metric.get("peBasicExclExtraTTM"),
            "52_week_high": metric.get("52WeekHigh"),
            "52_week_low": metric.get("52WeekLow"),
            "gross_margin_ttm": metric.get("grossMarginTTM"),
            "net_margin_ttm": metric.get("netProfitMarginTTM"),
            "roe_ttm": metric.get("roeTTM"),
            "revenue_growth_ttm": metric.get("revenueGrowthTTMYoy"),
        }

    def recent_news(self, ticker: str, days: int = 30, limit: int = 5) -> list:
        today = datetime.now(timezone.utc).date()
        start = today - timedelta(days=days)
        data = self._get(
            "company-news", symbol=ticker,
            **{"from": start.isoformat(), "to": today.isoformat()},
        )
        if not isinstance(data, list) or not data:
            return [{"error": f"No news found for {ticker}"}]
        return [{"headline": n.get("headline"), "source": n.get("source")} for n in data[:limit]]
