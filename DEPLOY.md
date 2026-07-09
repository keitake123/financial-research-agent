# Deployment guide

This project is deployed as three tiers. The backend (model + API) runs on **Modal**
(serverless, scales to zero); the frontend runs on **Vercel**.

```
Model server (Modal, GPU)  ──►  Agent API (Modal, ASGI)  ──►  Frontend (Vercel)
     modal_app.py                 modal_api.py  (api.py)        frontend/
```

You'll need free accounts on **Modal** and **Vercel**, plus your OpenAI and Finnhub keys in
a local `.env` (see [.env.example](.env.example)).

---

## 1. Model server → Modal (serverless GPU, scales to zero)

```bash
pip install modal
modal token new                 # opens a browser to authenticate (one-time)
modal deploy modal_app.py
```

Modal prints a public URL like `https://<workspace>--fin-agent-model-model-generate.modal.run`.
Test it:

```bash
curl -X POST <that-url> -H "Content-Type: application/json" \
  -d '{"query":"latest news on Tesla","tools":[{"type":"function","function":{"name":"recent_news","description":"Get recent news headlines.","parameters":{"type":"object","properties":{"ticker":{"type":"string"}},"required":["ticker"]}}}]}'
# -> {"output":"{\"name\": \"recent_news\", ...}","made_call":true}
```

Warm calls are ~0.7s on a T4 GPU; the first call after idle pays a cold start (model load +
GPU spin-up — weights are baked into the image, so it's not a re-download).

> If you redeploy the model to a different workspace, update `MODEL_SERVER_URL` in
> [modal_api.py](modal_api.py) to match.

## 2. Agent API → Modal (ASGI app, streams SSE)

```bash
modal deploy modal_api.py       # reads OPENAI/FINNHUB keys from your local .env
```

- Keys are read from `.env` at deploy time and stored in Modal's **encrypted secret store** —
  never written to the image or the repo.
- Prints a public URL like `https://<workspace>--fin-agent-api-fastapi-app.modal.run`.
- Verify: `curl <that-url>/health`, then hit `/research/stream?q=...` to see the SSE trace.

> Alternative: a Render/Railway path is also provided ([render.yaml](render.yaml),
> [Procfile](Procfile)) if you prefer a dedicated API host. Set `OPENAI_API_KEY`,
> `FINNHUB_API_KEY`, and `MODEL_SERVER_URL` there.

## 3. Frontend → Vercel

The API URL is baked into [frontend/.env.production](frontend/.env.production), so there are
**no env vars to set** — but two settings matter:

1. **Add New → Project**, import the repo.
2. **Root Directory = `frontend`** (click Edit → pick the folder). This is critical: if it
   stays at the repo root, Vercel auto-detects **FastAPI** and tries `pip install`. Once the
   root is `frontend`, the Application Preset flips to **Vite** — that's the signal you're set.
3. Deploy. You'll get a URL like `financial-research-agent-<team>.vercel.app`.
4. **Turn off the login wall.** Vercel enables *Deployment Protection → Vercel Authentication*
   by default, which puts a Vercel login in front of the site. For a public demo:
   **Project → Settings → Deployment Protection → Vercel Authentication → Off → Save.**

If `MODEL_SERVER_URL` changes, update `frontend/.env.production` and redeploy so the new URL
is rebuilt into the bundle.

## Pushing to GitHub

```bash
gh repo create financial-research-agent --public --source=. --push
```

`.env` is gitignored — your keys are never committed.

## Live URLs (this deployment)

| Tier | URL |
|------|-----|
| Frontend | https://financial-research-agent-keitake123s-projects.vercel.app |
| Agent API | https://keitake123--fin-agent-api-fastapi-app.modal.run |
| Model server | https://keitake123--fin-agent-model-model-generate.modal.run |
