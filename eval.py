"""Evaluate the fine-tuned 1B relevance gate against a gpt-4o-mini baseline.

Matches the deployed architecture: the gate gets the FULL tool set in one call and routes
the request to the relevant tool(s) — the model's BFCL-style function-calling task. We score
top-1 routing accuracy (did it call a genuinely relevant tool?) against a gpt-4o-mini baseline
doing the same selection, plus latency and OpenAI cost.

Usage:
    python eval.py            # full labeled set
    python eval.py --n 4      # quick subset (fewer network calls)

Requires the model server running (server.py / MODEL_SERVER_URL) and OPENAI/FINNHUB keys.
"""
import re
import time
import argparse

import requests

from agent import MODEL_SERVER, planner_llm
from tools import TOOL_SCHEMAS, TOOL_REGISTRY

# Hand-labeled: which tools are genuinely relevant to each request.
LABELED = [
    ("What's the latest news on Tesla?",                  {"recent_news"}),
    ("Key financial metrics for Microsoft",               {"key_metrics"}),
    ("What does Salesforce do as a company?",             {"company_profile"}),
    ("Any recent headlines on Meta?",                     {"recent_news"}),
    ("Netflix market cap, industry and exchange",         {"company_profile"}),
    ("52-week high and low for Intel",                    {"key_metrics"}),
    ("Latest news and headlines about Nvidia",            {"recent_news"}),
    ("What industry is Boeing in and when did it IPO?",   {"company_profile"}),
    ("What is Amazon's P/E ratio and margins?",           {"key_metrics"}),
    ("Give me a full research brief on Apple",            {"company_profile", "key_metrics", "recent_news"}),
    ("Profile and financials for Google",                 {"company_profile", "key_metrics"}),
    ("Give me everything on AMD",                         {"company_profile", "key_metrics", "recent_news"}),
]


def _ordered_tools(output: str) -> list:
    """Tool names the model called, in order, deduped — first is the primary route."""
    seen, ordered = set(), []
    for m in re.finditer(r'"name"\s*:\s*"([a-zA-Z_]+)"', output):
        name = m.group(1)
        if name in TOOL_REGISTRY and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def gate_route(request: str) -> list:
    """Fine-tuned model, full tool set, one call → ordered tool choices."""
    r = requests.post(MODEL_SERVER, json={"query": request, "tools": TOOL_SCHEMAS}, timeout=120)
    return _ordered_tools(r.json().get("output", ""))


def baseline_route(request: str) -> list:
    """gpt-4o-mini asked the same top-1 routing question (pick the single best tool)."""
    names = [s["function"]["name"] for s in TOOL_SCHEMAS]
    lines = "\n".join(f"- {s['function']['name']}: {s['function']['description']}" for s in TOOL_SCHEMAS)
    prompt = (
        f"User request: \"{request}\"\n\nTools:\n{lines}\n\n"
        f"Which SINGLE tool is the most relevant to call first? "
        f"Reply with exactly one tool name, or 'none'."
    )
    out = planner_llm.invoke(prompt).content.strip().lower()
    return [n for n in names if n in out][:1]  # the one tool it named


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=len(LABELED))
    args = ap.parse_args()
    dataset = LABELED[: args.n]

    g_top1 = g_valid = g_abstain = 0
    b_top1 = b_valid = 0
    g_time = b_time = 0.0

    print(f"Evaluating routing on {len(dataset)} requests (full tool set, one call each)...\n")
    for request, relevant in dataset:
        t0 = time.time(); g = gate_route(request); g_time += time.time() - t0
        t0 = time.time(); b = baseline_route(request); b_time += time.time() - t0

        g_primary = g[0] if g else None
        b_primary = b[0] if b else None
        g_ok = g_primary in relevant                       # top-1: primary route is relevant
        b_ok = b_primary in relevant
        g_top1 += int(g_ok); b_top1 += int(b_ok)
        g_valid += int(bool(g) and set(g) <= relevant)     # every tool it picked is relevant
        b_valid += int(bool(b) and set(b) <= relevant)
        g_abstain += int(not g)

        mark = "ok" if g_ok else "XX"
        print(f"  [{mark}] truth={sorted(relevant)} | gate={g or 'abstain'} | base={b} | {request[:40]}")

    n = len(dataset)
    IN_TOK, OUT_TOK = 260, 8  # baseline gpt-4o-mini per request
    base_cost = n * (IN_TOK * 0.15 + OUT_TOK * 0.60) / 1_000_000

    print("\n" + "=" * 60)
    print(f"{'metric':<26}{'fine-tuned 1B':>16}{'gpt-4o-mini':>16}"[:60])
    print("-" * 60)
    print(f"{'top-1 routing accuracy':<26}{g_top1/n*100:>15.1f}%{b_top1/n*100:>15.1f}%")
    print(f"{'all-picks-relevant rate':<26}{g_valid/n*100:>15.1f}%{b_valid/n*100:>15.1f}%")
    print(f"{'abstention rate':<26}{g_abstain/n*100:>15.1f}%{'-':>16}")
    print(f"{'avg latency / request':<26}{g_time/n:>14.2f}s{b_time/n:>15.2f}s")
    print(f"{'OpenAI cost (gate step)':<26}{'$0.00':>16}{'$'+format(base_cost,'.4f'):>16}")
    print("=" * 60)
    print(f"\nHeadline: the fine-tuned 1B model routes {g_top1}/{n} requests to a relevant tool "
          f"({g_top1/n*100:.0f}% top-1),\nvs {b_top1/n*100:.0f}% for gpt-4o-mini — at $0 OpenAI cost for the routing step.")


if __name__ == "__main__":
    main()
