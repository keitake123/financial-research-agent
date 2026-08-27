"""Graph-level smoke tests for the LangGraph agent, with all network mocked.

The critical regression guard is test_reflection_loop_terminates: an earlier bug mutated
the revision counter inside a conditional-edge router (routers are read-only for state),
so the counter never persisted and the synthesize->critic loop ran forever. These tests
assert the loop is bounded by MAX_REVISIONS.
"""
import agent


class FakeMsg:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    """Stands in for planner_llm.invoke; branches on the prompt to return canned output."""
    def __init__(self, critic_reply="PASS"):
        self.critic_reply = critic_reply
        self.calls = 0

    def invoke(self, prompt):
        self.calls += 1
        if "Respond as JSON" in prompt:                       # planner
            return FakeMsg('{"ticker": "TSLA", "candidate_tools": ["recent_news"]}')
        if "fact-checker" in prompt:                          # critic
            return FakeMsg(self.critic_reply)
        if "correct stock ticker" in prompt:                  # handle_failure
            return FakeMsg("TSLA")
        return FakeMsg("Here is a concise brief based on the data.")  # synthesize


class FakeGateResp:
    """Mimics the model server's batched response: a function call naming the chosen tool."""
    def json(self):
        return {"output": '{"name": "recent_news", "parameters": {"ticker": "TSLA"}}',
                "made_call": True}


def _wire(monkeypatch, llm):
    monkeypatch.setattr(agent, "planner_llm", llm)
    monkeypatch.setattr(agent.requests, "post", lambda *a, **k: FakeGateResp())
    monkeypatch.setitem(
        agent.TOOL_REGISTRY, "recent_news",
        lambda ticker: [{"headline": "Tesla up 3%", "source": "Reuters"}],
    )


def _collect(request, cap=50):
    """Drain run_agent_stream with a hard cap so a hung loop fails loudly instead of hanging."""
    events = []
    for i, ev in enumerate(agent.run_agent_stream(request)):
        events.append(ev)
        if i >= cap:
            raise AssertionError("stream did not terminate within cap — possible infinite loop")
    return events


def test_happy_path_streams_trace_and_brief(monkeypatch):
    _wire(monkeypatch, FakeLLM(critic_reply="PASS"))
    events = _collect("What's the latest news on Tesla?")

    types = [e["type"] for e in events]
    assert "brief" in types and "done" in types
    assert "error" not in types

    steps = {e.get("step") for e in events if e["type"] == "trace"}
    assert {"planner", "gate", "executor", "synthesize", "critic"} <= steps

    brief = next(e for e in events if e["type"] == "brief")
    assert brief["text"].strip()


def test_reflection_loop_terminates(monkeypatch):
    # Critic NEVER passes — the loop must still stop at MAX_REVISIONS (regression guard).
    _wire(monkeypatch, FakeLLM(critic_reply="Fix: the number is wrong."))
    events = _collect("What's the latest news on Tesla?")

    assert events[-1]["type"] == "done"
    trace_texts = [e["text"] for e in events if e["type"] == "trace"]
    revisions = [t for t in trace_texts if t.startswith("Revised response")]
    assert len(revisions) == agent.MAX_REVISIONS  # exactly the cap, never more
    assert not any("revision 2" in t.lower() for t in trace_texts)


def test_error_is_emitted_as_event(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(agent, "planner_llm", llm)
    # Make the gate blow up in a way the node's try/except doesn't swallow: raise inside
    # executor by having the tool raise.
    monkeypatch.setattr(agent.requests, "post", lambda *a, **k: FakeGateResp())

    def boom(ticker):
        raise RuntimeError("finnhub exploded")

    monkeypatch.setitem(agent.TOOL_REGISTRY, "recent_news", boom)
    events = _collect("What's the latest news on Tesla?")
    assert any(e["type"] == "error" for e in events)


def test_executor_uses_mcp_when_enabled(monkeypatch):
    # Flip the agent into MCP mode with the MCP client fully mocked (no network).
    monkeypatch.setattr(agent, "USE_MCP", True)
    monkeypatch.setattr(agent, "_MCP_SCHEMAS", None)
    schemas = [{"type": "function", "function": {
        "name": "recent_news", "description": "news",
        "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}},
                       "required": ["ticker"]}}}]
    monkeypatch.setattr(agent.mcp_client, "list_tool_schemas", lambda *a, **k: schemas)

    calls = []

    def fake_call_tool(name, arguments, *a, **k):
        calls.append((name, arguments))
        return [{"headline": "Tesla up 3%", "source": "Reuters"}]

    monkeypatch.setattr(agent.mcp_client, "call_tool", fake_call_tool)
    monkeypatch.setattr(agent, "planner_llm", FakeLLM(critic_reply="PASS"))
    monkeypatch.setattr(agent.requests, "post", lambda *a, **k: FakeGateResp())

    events = _collect("What's the latest news on Tesla?")
    assert "brief" in [e["type"] for e in events]
    assert "error" not in [e["type"] for e in events]
    # Executor went through MCP (not tools.py), with the ticker the planner resolved.
    assert calls == [("recent_news", {"ticker": "TSLA"})]
