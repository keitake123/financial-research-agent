import os
import json
from typing import TypedDict, List
from dotenv import load_dotenv
import requests
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

from tools import TOOL_REGISTRY, TOOL_SCHEMAS

load_dotenv()

MODEL_SERVER = "http://localhost:8001/generate"
planner_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=30, max_retries=1)


class AgentState(TypedDict):
    request: str
    ticker: str
    candidate_tools: List[str]
    approved_tools: List[str]
    gathered: dict
    failures: List[str]
    retries: int
    brief: str
    critique: str
    revisions: int               # reflection-loop counter
    log: List[str]


def planner_node(state: AgentState) -> AgentState:
    tools_desc = "\n".join(f"- {s['function']['name']}: {s['function']['description']}" for s in TOOL_SCHEMAS)
    prompt = (
        f"User request: \"{state['request']}\"\n\n"
        f"Available tools:\n{tools_desc}\n\n"
        f"1. Identify the stock TICKER symbol the user is asking about.\n"
        f"2. Propose which tools COULD help answer this specific request.\n\n"
        f"Respond as JSON: {{\"ticker\": \"XXXX\", \"candidate_tools\": [\"tool1\", \"tool2\"]}}"
    )
    resp = planner_llm.invoke(prompt).content.strip()
    try:
        start, end = resp.index("{"), resp.rindex("}") + 1
        parsed = json.loads(resp[start:end])
        state["ticker"] = parsed["ticker"].upper()
        state["candidate_tools"] = parsed["candidate_tools"]
    except Exception:
        state["ticker"] = "UNKNOWN"
        state["candidate_tools"] = [s["function"]["name"] for s in TOOL_SCHEMAS]
    state["retries"] = state.get("retries", 0)
    state["revisions"] = state.get("revisions", 0)
    state["log"] = state.get("log", []) + [f"Planner: ticker={state['ticker']}, candidates={state['candidate_tools']}"]
    return state


def relevance_gate_node(state: AgentState) -> AgentState:
    approved = []
    for tool_name in state["candidate_tools"]:
        schema = next((s for s in TOOL_SCHEMAS if s["function"]["name"] == tool_name), None)
        if schema is None:
            continue
        query = f"{state['request']} (regarding ticker {state['ticker']})"
        try:
            r = requests.post(MODEL_SERVER, json={"query": query, "tools": [schema]}, timeout=60)
            made_call = r.json().get("made_call", False)
        except Exception:
            made_call = True
        if made_call:
            approved.append(tool_name)
            state["log"].append(f"Gate: APPROVED {tool_name}")
        else:
            state["log"].append(f"Gate: SKIPPED {tool_name} (not relevant)")
    state["approved_tools"] = approved if approved else state["candidate_tools"]
    return state


def executor_node(state: AgentState) -> AgentState:
    gathered = state.get("gathered", {})
    failures = []
    to_run = [t for t in state["approved_tools"] if t not in gathered]
    for tool_name in to_run:
        fn = TOOL_REGISTRY.get(tool_name)
        if not fn:
            continue
        result = fn(state["ticker"])
        is_error = (isinstance(result, dict) and "error" in result) or \
                   (isinstance(result, list) and result and isinstance(result[0], dict) and "error" in result[0])
        if is_error:
            failures.append(tool_name)
            state["log"].append(f"Executor: {tool_name} FAILED")
        else:
            gathered[tool_name] = result
            state["log"].append(f"Executor: ran {tool_name}({state['ticker']}) OK")
    state["gathered"] = gathered
    state["failures"] = failures
    return state


def after_executor(state: AgentState) -> str:
    if state["failures"] and state["retries"] < 2:
        return "handle_failure"
    return "synthesize"


def handle_failure_node(state: AgentState) -> AgentState:
    state["retries"] += 1
    failed = state["failures"]
    if "company_profile" in failed or state["ticker"] == "UNKNOWN":
        prompt = (
            f"The ticker '{state['ticker']}' returned no data for request: \"{state['request']}\". "
            f"What is the correct stock ticker symbol? Respond with ONLY the ticker, uppercase."
        )
        new_ticker = planner_llm.invoke(prompt).content.strip().upper().split()[0]
        state["log"].append(f"Self-correct (retry {state['retries']}): {state['ticker']} → {new_ticker}")
        state["ticker"] = new_ticker
        state["gathered"] = {}
    else:
        state["log"].append(f"Self-correct (retry {state['retries']}): retrying {failed}")
    return state


def synthesize_node(state: AgentState) -> AgentState:
    if not state["gathered"]:
        state["brief"] = (
            f"I couldn't retrieve data for '{state['ticker']}'. "
            f"Please check the company name or ticker symbol and try again."
        )
        state["log"].append("Synthesized: graceful failure message")
        return state
    revision_note = ""
    if state.get("critique"):
        revision_note = f"\n\nA reviewer gave this feedback on your previous draft — address it:\n{state['critique']}"
    prompt = (
        f"User asked: \"{state['request']}\"\n\n"
        f"Data gathered for {state['ticker']}:\n{json.dumps(state['gathered'], indent=2)}\n\n"
        f"Write a concise, professional response that directly answers the request using only this data.{revision_note}"
    )
    state["brief"] = planner_llm.invoke(prompt).content.strip()
    tag = "Revised response" if state.get("critique") else "Synthesized response"
    state["log"].append(tag)
    return state


# ---- NEW: Critic node — evaluate the brief ----
def critic_node(state: AgentState) -> AgentState:
    if not state["gathered"]:
        state["critique"] = "PASS"  # nothing to critique on a failure message
        return state
    prompt = (
        f"User request: \"{state['request']}\"\n"
        f"Data available: {json.dumps(state['gathered'], indent=2)}\n\n"
        f"Draft response:\n{state['brief']}\n\n"
        f"Critique this response. Does it directly answer the request? Is it accurate to the data? "
        f"Is anything important missing or any number wrong?\n"
        f"If it's good, respond with exactly: PASS\n"
        f"If it needs improvement, respond with specific, actionable feedback (1-3 sentences)."
    )
    critique = planner_llm.invoke(prompt).content.strip()
    state["critique"] = critique
    if critique.upper().startswith("PASS"):
        state["log"].append("Critic: PASS")
    else:
        state["log"].append(f"Critic: needs revision — {critique[:80]}")
        if state["revisions"] < 2:
            state["revisions"] += 1
            state["log"].append(f"Reflection loop: revision {state['revisions']}")
    return state


# ---- NEW: router after critic — revise or finish ----
def after_critic(state: AgentState) -> str:
    if state["critique"].upper().startswith("PASS") or state["revisions"] >= 2:
        return "END"
    return "revise"


def build_agent():
    g = StateGraph(AgentState)
    g.add_node("planner", planner_node)
    g.add_node("gate", relevance_gate_node)
    g.add_node("executor", executor_node)
    g.add_node("handle_failure", handle_failure_node)
    g.add_node("synthesize", synthesize_node)
    g.add_node("critic", critic_node)
    g.set_entry_point("planner")
    g.add_edge("planner", "gate")
    g.add_edge("gate", "executor")
    g.add_conditional_edges("executor", after_executor, {
        "handle_failure": "handle_failure",
        "synthesize": "synthesize",
    })
    g.add_edge("handle_failure", "executor")
    g.add_edge("synthesize", "critic")
    g.add_conditional_edges("critic", after_critic, {
        "revise": "synthesize",   # reflection loop back to synthesize
        "END": END,
    })
    return g.compile()


if __name__ == "__main__":
    agent = build_agent()
    tests = [
        "Give me a full research brief on Apple",
        "What's the latest news on Tesla?",
    ]
    for req in tests:
        print(f"\n{'='*60}\nREQUEST: {req}\n{'='*60}")
        result = agent.invoke({
            "request": req, "ticker": "", "candidate_tools": [], "approved_tools": [],
            "gathered": {}, "failures": [], "retries": 0, "brief": "", "critique": "",
            "revisions": 0, "log": []
        })
        print("\n--- TRACE ---")
        for line in result["log"]:
            print(" •", line)
        print("\n--- FINAL RESPONSE ---")
        print(result["brief"][:500])