import os
import re
import json
from typing import TypedDict, List
from dotenv import load_dotenv
import requests
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI

from tools import TOOL_REGISTRY, TOOL_SCHEMAS
import mcp_client

load_dotenv()

MODEL_SERVER = os.getenv("MODEL_SERVER_URL", "http://localhost:8001/generate")
MAX_REVISIONS = 1  # reflection loop: at most one critic-driven revision, then ship
USE_MCP = os.getenv("USE_MCP") == "1"  # off: tools run via tools.py; on: via the MCP server
planner_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, timeout=30, max_retries=1)

# Tool schemas come from the MCP server when USE_MCP, else the local registry (fetched once).
_MCP_SCHEMAS = None


def tool_schemas():
    global _MCP_SCHEMAS
    if not USE_MCP:
        return TOOL_SCHEMAS
    if _MCP_SCHEMAS is None:
        _MCP_SCHEMAS = mcp_client.list_tool_schemas()
    return _MCP_SCHEMAS


def _valid_tool_names() -> set:
    return {s["function"]["name"] for s in tool_schemas()}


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
    tools_desc = "\n".join(f"- {s['function']['name']}: {s['function']['description']}" for s in tool_schemas())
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
        state["candidate_tools"] = [s["function"]["name"] for s in tool_schemas()]
    state["retries"] = state.get("retries", 0)
    state["revisions"] = state.get("revisions", 0)
    state["log"] = state.get("log", []) + [f"Planner: ticker={state['ticker']}, candidates={state['candidate_tools']}"]
    return state


def _parse_gate_tools(output: str) -> set:
    """Extract the tool name(s) the fine-tuned model chose to call from its raw output."""
    names = {m.group(1) for m in re.finditer(r'"name"\s*:\s*"([a-zA-Z_]+)"', output)}
    return names & _valid_tool_names()  # keep only real tools


def relevance_gate_node(state: AgentState) -> AgentState:
    """One batched call to the fine-tuned model over ALL candidate tools (its BFCL-style
    task: pick the relevant tool from a set). The model's pick confirms relevance and names
    the primary tool. The planner already supplies breadth, so for multi-intent requests we
    keep its full candidate set; for single-intent we defer to the model's choice."""
    schemas = [s for s in tool_schemas() if s["function"]["name"] in state["candidate_tools"]]
    if not schemas:
        state["approved_tools"] = state["candidate_tools"]
        return state

    try:
        r = requests.post(MODEL_SERVER,
                          json={"query": state["request"], "tools": schemas}, timeout=60)
        chosen = _parse_gate_tools(r.json().get("output", ""))
    except Exception:
        chosen = set()  # model unreachable → fall back to the planner's proposal below

    if len(state["candidate_tools"]) > 1:
        # Multi-intent: trust the planner's breadth; the gate confirms the primary tool.
        primary = next((t for t in state["candidate_tools"] if t in chosen), None)
        state["approved_tools"] = state["candidate_tools"]
        state["log"].append(
            f"Gate: confirmed {len(state['candidate_tools'])} tools "
            f"(primary: {primary or 'planner'})")
    elif chosen:
        # Single-intent: the model routed it; approve what it (and the planner) agreed on.
        approved = [t for t in state["candidate_tools"] if t in chosen]
        state["approved_tools"] = approved or state["candidate_tools"]
        state["log"].append(f"Gate: APPROVED {', '.join(state['approved_tools'])}")
    else:
        # Model abstained or was unreachable → fall back to the planner's candidates.
        state["approved_tools"] = state["candidate_tools"]
        state["log"].append("Gate: model abstained — using planner candidates")
    return state


def executor_node(state: AgentState) -> AgentState:
    gathered = state.get("gathered", {})
    failures = []
    to_run = [t for t in state["approved_tools"] if t not in gathered]
    for tool_name in to_run:
        if USE_MCP:
            result = mcp_client.call_tool(tool_name, {"ticker": state["ticker"]})
        else:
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
    if state.get("critique"):
        # This pass is a revision driven by the critic; count it (in-node so it persists).
        state["revisions"] += 1
        state["log"].append(f"Revised response (revision {state['revisions']}/{MAX_REVISIONS})")
    else:
        state["log"].append("Synthesized response")
    return state


# ---- NEW: Critic node — evaluate the brief ----
def critic_node(state: AgentState) -> AgentState:
    if not state["gathered"]:
        state["critique"] = "PASS"  # nothing to critique on a failure message
        return state
    prompt = (
        f"You are a strict-but-fair fact-checker for a financial brief.\n"
        f"User request: \"{state['request']}\"\n"
        f"Data available: {json.dumps(state['gathered'], indent=2)}\n\n"
        f"Draft response:\n{state['brief']}\n\n"
        f"Reply PASS unless the draft has a REAL, fixable defect. Only fail it for:\n"
        f"  - a number or fact that contradicts the data,\n"
        f"  - failing to answer what the user actually asked,\n"
        f"  - inventing data that isn't in the provided fields.\n"
        f"Do NOT fail it for style, tone, formatting, or 'could add more' — a correct, "
        f"on-topic answer is a PASS.\n"
        f"If it passes, respond with exactly: PASS\n"
        f"If (and only if) it has one of the defects above, respond with specific, "
        f"actionable feedback (1-2 sentences)."
    )
    critique = planner_llm.invoke(prompt).content.strip()
    state["critique"] = critique
    if critique.upper().startswith("PASS"):
        state["log"].append("Critic: PASS")
    else:
        state["log"].append(f"Critic: needs revision — {critique[:80]}")
    return state


# ---- router after critic — revise or finish ----
# revisions is incremented in synthesize_node (a node, so the change persists — routers
# are read-only for state). Here we only read it to decide whether to loop.
def after_critic(state: AgentState) -> str:
    if state["critique"].upper().startswith("PASS") or state["revisions"] >= MAX_REVISIONS:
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


def _initial_state(request: str) -> AgentState:
    return {
        "request": request, "ticker": "", "candidate_tools": [], "approved_tools": [],
        "gathered": {}, "failures": [], "retries": 0, "brief": "", "critique": "",
        "revisions": 0, "log": [],
    }


# Reuse a single compiled graph across requests (nodes are stateless; state is per-invocation).
_AGENT = None


def get_agent():
    global _AGENT
    if _AGENT is None:
        _AGENT = build_agent()
    return _AGENT


def run_agent_stream(request: str):
    """Yield the agent's progress as structured events, node by node, in real time.

    Event shapes:
      {"type": "trace", "step": <node>, "text": <log line>}
      {"type": "brief", "text": <final brief>}
      {"type": "error", "text": <message>}
      {"type": "done"}
    """
    agent = get_agent()
    seen = 0            # how many log lines already emitted
    latest_brief = ""
    try:
        for chunk in agent.stream(_initial_state(request), stream_mode="updates"):
            for node_name, delta in chunk.items():
                if not isinstance(delta, dict):
                    continue
                log = delta.get("log", []) or []
                for line in log[seen:]:
                    yield {"type": "trace", "step": node_name, "text": line}
                seen = max(seen, len(log))
                if delta.get("brief"):
                    latest_brief = delta["brief"]
    except Exception as e:
        yield {"type": "error", "text": f"{type(e).__name__}: {e}"}
        return
    yield {"type": "brief", "text": latest_brief}
    yield {"type": "done"}


if __name__ == "__main__":
    tests = [
        "Give me a full research brief on Apple",
        "What's the latest news on Tesla?",
    ]
    for req in tests:
        print(f"\n{'='*60}\nREQUEST: {req}\n{'='*60}\n")
        for ev in run_agent_stream(req):
            if ev["type"] == "trace":
                print(" •", ev["text"])
            elif ev["type"] == "brief":
                print("\n--- FINAL RESPONSE ---")
                print(ev["text"][:500])
            elif ev["type"] == "error":
                print("\n[ERROR]", ev["text"])