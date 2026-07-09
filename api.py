"""FastAPI backend that streams the agent's reasoning to the browser over SSE.

Run locally:
    uvicorn api:app --port 8000 --reload

The model server (server.py, :8001) must be reachable — set MODEL_SERVER_URL if it
lives elsewhere (e.g. a Modal endpoint). See agent.run_agent_stream for event shapes.
"""
import os
import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from agent import run_agent_stream

app = FastAPI(title="Financial Research Agent API")

# Comma-separated allowlist; default "*" is fine for a public read-only demo (no cookies).
_origins = os.getenv("FRONTEND_ORIGIN", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _sse(event: dict) -> str:
    """Format one dict as a Server-Sent Events frame."""
    return f"data: {json.dumps(event)}\n\n"


@app.get("/research/stream")
def research_stream(q: str):
    """Stream the agent's trace + final brief for request `q` as SSE."""
    def gen():
        if not q or not q.strip():
            yield _sse({"type": "error", "text": "Empty request."})
            yield _sse({"type": "done"})
            return
        for event in run_agent_stream(q.strip()):
            yield _sse(event)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable proxy buffering (nginx/Render) so events flush live
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "model_server": os.getenv("MODEL_SERVER_URL", "http://localhost:8001/generate")}
