# Deployment guide

Three independent tiers. Deploy them in this order — each later tier needs the URL of the one
before it.

```
Model server (Modal, GPU)  ──►  Agent API (Render)  ──►  Frontend (Vercel)
     modal_app.py                api.py               frontend/
```

You'll need free accounts on **Modal**, **Render**, and **Vercel**, plus your existing
OpenAI and Finnhub keys.

---

## 1. Model server → Modal (serverless GPU, scales to zero)

```bash
pip install modal
modal token new                 # opens a browser to authenticate (one-time)
modal deploy modal_app.py
```

Modal prints a public URL like:

```
https://<workspace>--fin-agent-model-model-generate.modal.run
```

Test it:

```bash
curl -X POST <that-url> \
  -H "Content-Type: application/json" \
  -d '{"query":"latest news on Tesla","tools":[{"type":"function","function":{"name":"recent_news","description":"Get recent news headlines.","parameters":{"type":"object","properties":{"ticker":{"type":"string"}},"required":["ticker"]}}}]}'
# -> {"output":"{\"name\": \"recent_news\", ...}","made_call":true}
```

Keep that URL — it's your `MODEL_SERVER_URL`.

> First call after idle pays a cold start (weights are baked into the image, so it's model
> load + GPU spin-up, not a re-download). `scaledown_window=120` keeps it warm for 2 min.

## 2. Agent API → Render

1. Push this repo to GitHub (see below).
2. In Render: **New → Blueprint**, point it at the repo. It reads [render.yaml](render.yaml).
3. Set the secret env vars in the dashboard:
   - `OPENAI_API_KEY`
   - `FINNHUB_API_KEY`
   - `MODEL_SERVER_URL` = the Modal URL from step 1
   - `FRONTEND_ORIGIN` = your Vercel URL (fill in after step 3; until then CORS defaults to `*`)
4. Deploy. Verify: `curl https://<your-api>.onrender.com/health`.

> Render's free web service sleeps after inactivity; the first request wakes it (~30s). Fine
> for a portfolio demo.

## 3. Frontend → Vercel

1. In Vercel: **Add New → Project**, import the repo, set **Root Directory = `frontend`**.
   It auto-detects Vite ([frontend/vercel.json](frontend/vercel.json)).
2. Add an env var: `VITE_API_URL` = your Render API URL from step 2.
3. Deploy. Open the Vercel URL and run a query end-to-end.
4. Go back to Render and set `FRONTEND_ORIGIN` to this Vercel URL to lock down CORS.

## Pushing to GitHub

```bash
git add -A && git commit -m "Streaming web app + deploy configs"
gh repo create financial-research-agent --public --source=. --push
```

`.env` is gitignored — your keys are never committed.

## Final wiring recap

| Tier | Env var it needs | Value |
|------|------------------|-------|
| Render API | `MODEL_SERVER_URL` | Modal URL |
| Render API | `OPENAI_API_KEY`, `FINNHUB_API_KEY` | your keys |
| Render API | `FRONTEND_ORIGIN` | Vercel URL |
| Vercel frontend | `VITE_API_URL` | Render URL |

Once all three are up, add the live Vercel URL + a screen-recording GIF to the top of the
[README](README.md).
