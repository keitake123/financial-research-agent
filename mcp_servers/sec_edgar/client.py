"""HTTP client for the SEC EDGAR APIs.

No MCP here - just the calls, so it can be tested on its own and reused by the MCP
server. SEC requires a User-Agent that identifies the caller (set SEC_USER_AGENT);
requests without one are rejected with a 403. SEC also keys everything by CIK, not
ticker, so we fetch and cache the ticker->CIK map.
"""
import os
import re
import html

import requests

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"

# XBRL concept names drift between filers and years, so try a few candidates per metric.
FACT_CONCEPTS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": ["StockholdersEquity"],
}


class SECEdgarClient:
    def __init__(self, user_agent: str | None = None):
        self.user_agent = user_agent or os.getenv(
            "SEC_USER_AGENT", "financial-research-agent (set SEC_USER_AGENT to your contact)"
        )
        self._tickers = None  # cached ticker -> CIK map

    def _get(self, url: str) -> requests.Response:
        resp = requests.get(url, headers={"User-Agent": self.user_agent}, timeout=30)
        resp.raise_for_status()
        return resp

    def _cik(self, ticker: str) -> str | None:
        if self._tickers is None:
            data = self._get(TICKERS_URL).json()
            self._tickers = {
                row["ticker"].upper(): str(row["cik_str"]).zfill(10) for row in data.values()
            }
        return self._tickers.get(ticker.upper())

    def recent_filings(self, ticker: str, form_type: str = "10-K", limit: int = 5) -> list:
        """List a company's recent filings of a given form type (10-K, 10-Q, 8-K, ...)."""
        cik = self._cik(ticker)
        if not cik:
            return [{"error": f"No CIK found for {ticker}"}]
        recent = self._get(SUBMISSIONS_URL.format(cik=cik)).json()["filings"]["recent"]
        out = []
        for i, form in enumerate(recent["form"]):
            if form.upper() != form_type.upper():
                continue
            acc = recent["accessionNumber"][i]
            out.append({
                "form": form,
                "filing_date": recent["filingDate"][i],
                "accession_number": acc,
                "url": ARCHIVE_URL.format(
                    cik=int(cik), acc=acc.replace("-", ""), doc=recent["primaryDocument"][i]
                ),
            })
            if len(out) >= limit:
                break
        return out or [{"error": f"No {form_type} filings found for {ticker}"}]

    def company_facts(self, ticker: str) -> dict:
        """Key XBRL financial facts (latest reported value per metric)."""
        cik = self._cik(ticker)
        if not cik:
            return {"error": f"No CIK found for {ticker}"}
        us_gaap = self._get(FACTS_URL.format(cik=cik)).json().get("facts", {}).get("us-gaap", {})
        out = {}
        for label, concepts in FACT_CONCEPTS.items():
            for concept in concepts:
                latest = self._latest_usd(us_gaap.get(concept))
                if latest:
                    out[label] = latest
                    break
        if not out:
            return {"error": f"No financial facts found for {ticker}"}
        return out

    def filing_text(self, ticker: str, form_type: str = "10-K",
                    query: str | None = None, max_chars: int = 1200) -> dict:
        """Fetch the latest filing of a type and return a keyword snippet (or an excerpt)."""
        filing = self.recent_filings(ticker, form_type, limit=1)[0]
        if "error" in filing:
            return filing
        text = self._strip_html(self._get(filing["url"]).text)
        result = {"form": filing["form"], "filing_date": filing["filing_date"], "url": filing["url"]}
        if query:
            snippet = self._snippet(text, query, max_chars)
            result["query"] = query
            if snippet is None:
                result["note"] = f"'{query}' not found in the latest {form_type}."
            else:
                result["snippet"] = snippet
        else:
            result["excerpt"] = text[:max_chars]
        return result

    @staticmethod
    def _latest_usd(concept: dict | None):
        units = (concept or {}).get("units", {}).get("USD", [])
        if not units:
            return None
        latest = max(units, key=lambda u: u.get("end", ""))
        return {"value": latest.get("val"), "end": latest.get("end"), "form": latest.get("form")}

    @staticmethod
    def _strip_html(raw: str) -> str:
        raw = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
        raw = re.sub(r"(?s)<[^>]+>", " ", raw)
        return re.sub(r"\s+", " ", html.unescape(raw)).strip()

    @staticmethod
    def _snippet(text: str, query: str, width: int) -> str | None:
        i = text.lower().find(query.lower())
        if i < 0:
            return None
        start = max(0, i - width // 2)
        return text[start:start + width]
