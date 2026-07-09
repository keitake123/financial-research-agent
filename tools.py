import os
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()
KEY = os.getenv("FINNHUB_API_KEY")
BASE = "https://finnhub.io/api/v1"


def company_profile(ticker: str) -> dict:
    """Get company profile: name, industry, market cap, exchange, country, IPO date."""
    r = requests.get(f"{BASE}/stock/profile2?symbol={ticker}&token={KEY}", timeout=10)
    p = r.json()
    if not p:
        return {"error": f"No profile found for {ticker}"}
    return {
        "name": p.get("name"),
        "industry": p.get("finnhubIndustry"),
        "market_cap": p.get("marketCapitalization"),
        "exchange": p.get("exchange"),
        "country": p.get("country"),
        "ipo": p.get("ipo"),
        "shares_outstanding": p.get("shareOutstanding"),
    }


def key_metrics(ticker: str) -> dict:
    """Get key financial metrics: P/E, margins, 52-week range, returns, ROE."""
    r = requests.get(f"{BASE}/stock/metric?symbol={ticker}&metric=all&token={KEY}", timeout=10)
    m = r.json().get("metric", {})
    if not m:
        return {"error": f"No metrics found for {ticker}"}
    return {
        "pe_ratio": m.get("peBasicExclExtraTTM"),
        "52_week_high": m.get("52WeekHigh"),
        "52_week_low": m.get("52WeekLow"),
        "gross_margin_ttm": m.get("grossMarginTTM"),
        "net_margin_ttm": m.get("netProfitMarginTTM"),
        "roe_ttm": m.get("roeTTM"),
        "revenue_growth_ttm": m.get("revenueGrowthTTMYoy"),
    }


def recent_news(ticker: str) -> list:
    """Get up to 5 recent news headlines for a company (last 30 days)."""
    to_date = datetime.now().strftime("%Y-%m-%d")
    from_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    r = requests.get(f"{BASE}/company-news?symbol={ticker}&from={from_date}&to={to_date}&token={KEY}", timeout=10)
    data = r.json()
    if not data or not isinstance(data, list):
        return [{"error": f"No news found for {ticker}"}]
    return [{"headline": n.get("headline"), "source": n.get("source")} for n in data[:5]]


TOOL_REGISTRY = {
    "company_profile": company_profile,
    "key_metrics": key_metrics,
    "recent_news": recent_news,
}

# Tool schemas in the format your function-calling model expects (for the executor)
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "company_profile",
        "description": "Get a company's profile: name, industry, market cap, exchange, country, IPO date.",
        "parameters": {"type": "object", "properties": {"ticker": {"type": "string", "description": "Stock ticker symbol, e.g. AAPL"}}, "required": ["ticker"]}}},
    {"type": "function", "function": {
        "name": "key_metrics",
        "description": "Get key financial metrics: P/E ratio, profit margins, 52-week range, ROE, revenue growth.",
        "parameters": {"type": "object", "properties": {"ticker": {"type": "string", "description": "Stock ticker symbol, e.g. AAPL"}}, "required": ["ticker"]}}},
    {"type": "function", "function": {
        "name": "recent_news",
        "description": "Get recent news headlines for a company from the last 30 days.",
        "parameters": {"type": "object", "properties": {"ticker": {"type": "string", "description": "Stock ticker symbol, e.g. AAPL"}}, "required": ["ticker"]}}},
]


if __name__ == "__main__":
    print("Profile:", company_profile("AAPL"))
    print("\nMetrics:", key_metrics("AAPL"))
    print("\nNews:", recent_news("AAPL")[:2])