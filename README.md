# Financial Research Agent

A hybrid multi-agent system that generates financial research briefs and **streams its own
reasoning to the browser in real time**. An OpenAI planner decides what to look up, a
self-hosted **fine-tuned 1B function-calling model** validates tool relevance, live market-data
tools fetch the data, and the system self-critiques and revises its answer. Built with
LangGraph, served over FastAPI + Server-Sent Events, with a React frontend.

> The fine-tuned model at the core (`Keitsuna123/llama-3.2-1b-fc-pathb`) was post-trained by
> the author in a separate study (SFT / GRPO / DPO for function calling, evaluated on BFCL).
> This project is the applied showcase of that model. → **[companion study](https://github.com/keitake123/llama-function-calling-study)**

### ▶︎ [Live demo](https://financial-research-agent-keitake123s-projects.vercel.app)

Type a request (or tap an example) and watch the agent reason step-by-step in real time.
Fully self-hosted on serverless GPU — it scales to zero when idle, so the first request after
a lull pays a short cold start.

![The agent streaming its trace and rendering a research brief](docs/demo.png)

## What it looks like

The UI streams each agent step as it happens — every node tagged with the engine that runs it,
so the hybrid architecture (frontier planner + specialist 1B gate) is legible at a glance —
then renders the final brief as Markdown.

## Architecture

```
Browser (React, SSE)
   │  GET /research/stream?q=…
   ▼
FastAPI  (api.py)  ──►  LangGraph agent  (agent.py, streamed node-by-node)
                              │
   ┌──────────────────────────┼───────────────────────────────────────────┐
   ▼            ▼              ▼               ▼            ▼                ▼
 planner  →   gate      →  executor   →  synthesize  →  critic   →  (revise?)
 gpt-4o-mini  fine-tuned    Finnhub       gpt-4o-mini    gpt-4o-mini
 (ticker +    1B model      tools         (write brief)  (PASS / fix)
  candidates) (relevance)                                     │
                                                    reflection loop (≤1 revision)
```

Three agentic patterns, all implemented:

1. **Relevance gate** — the self-hosted fine-tuned model validates which tools are relevant
   (its trained specialty: function-calling, call-vs-refuse).
2. **Self-correction** — a failed tool call (e.g. an unresolved ticker) triggers a bounded
   retry with ticker re-resolution (max 2), then graceful degradation.
3. **Reflection loop** — a critic reviews the draft and can send it back for one revision
   before it ships.

## Repository layout

| File | Role |
|------|------|
| `agent.py` | LangGraph agent + `run_agent_stream()` (yields trace/brief/error events) |
| `api.py` | FastAPI app; `GET /research/stream` (SSE), `GET /health`, CORS |
| `server.py` | Model server: loads the fine-tuned 1B, `POST /generate` → `{output, made_call}` |
| `tools.py` | Finnhub tools (`company_profile`, `key_metrics`, `recent_news`) + registry/schemas |
| `eval.py` | Gate-vs-gpt-4o-mini evaluation harness on a labeled tool-relevance set |
| `tests/` | pytest: tool unit tests + graph smoke tests (incl. reflection-loop termination guard) |
| `frontend/` | Vite + React + TypeScript UI (streaming trace + Markdown brief) |
| `modal_app.py` | Serverless-GPU deployment of the model server on Modal |
| `render.yaml` · `Procfile` | Agent API deployment (Render) |
| `DEPLOY.md` | Step-by-step deploy guide for all three tiers |

## Running it locally

Prerequisites: Python 3.11+, Node 20.19+, an OpenAI key, a free
[Finnhub](https://finnhub.io/register) key.

```bash
# 1. Backend deps + env
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # agent + API
pip install -r requirements-model.txt    # model server (torch/transformers — heavy)
cp .env.example .env                      # then fill in OPENAI_API_KEY + FINNHUB_API_KEY

# 2. Model server (loads the fine-tuned 1B; first run downloads it)
uvicorn server:app --port 8001

# 3. Agent API (new terminal)
uvicorn api:app --port 8000

# 4. Frontend (new terminal)
cd frontend && npm install
cp .env.example .env.local                # VITE_API_URL defaults to http://localhost:8000
npm run dev                               # http://localhost:5173
```

You can also run the agent straight from the terminal without the web tiers:

```bash
python agent.py    # runs two sample requests, prints the streamed trace + brief
```

## Testing & evaluation

```bash
pytest -q          # tool unit tests + graph smoke tests (network fully mocked)
python eval.py     # evaluate the fine-tuned gate vs a gpt-4o-mini baseline (needs model server up)
```

`eval.py` measures the gate's tool routing against a hand-labeled set and a gpt-4o-mini
baseline on the same top-1 task. On this (small, illustrative) set the self-hosted 1B model
routes **92% of requests to the correct tool vs 100% for gpt-4o-mini — at $0 API cost** and
fully self-hosted. The rigorous evaluation of the model itself is the BFCL benchmark in the
[companion study](https://github.com/keitake123/llama-function-calling-study).

| metric | fine-tuned 1B | gpt-4o-mini |
|---|---|---|
| top-1 routing accuracy | **91.7%** | 100.0% |
| OpenAI cost (routing step) | **$0.00** | ~$0.0005 |

The gate sends the **full tool set in one call** (its BFCL-style task) — far better than testing
one tool at a time, which biases a function-calling model toward always calling.

## Deployment

Three independently deployable tiers — full walkthrough in **[DEPLOY.md](DEPLOY.md)**:

- **Model server** → [Modal](https://modal.com) serverless GPU ([modal_app.py](modal_app.py)):
  scales to zero when idle, **~0.7s/call warm** on a T4 GPU vs ~15s on CPU.
- **Agent API** → Modal ASGI app ([modal_api.py](modal_api.py)), streaming SSE; keys held in
  Modal's encrypted secret store. (A Render/Railway path is also included —
  [render.yaml](render.yaml), [Procfile](Procfile) — if you prefer a separate API host.)
- **Frontend** → Vercel ([frontend/vercel.json](frontend/vercel.json)); the API URL is baked
  in via `frontend/.env.production`.

Both backend tiers are self-hosted on Modal and scale to zero, so the demo costs nothing while
idle.

## Tech stack

LangGraph · LangChain · FastAPI + uvicorn (SSE) · Transformers / PyTorch (fine-tuned
Llama-3.2-1B) · Finnhub · React + Vite + TypeScript.
