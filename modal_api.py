"""Deploy the agent API (api.py / agent.py / tools.py) as a Modal ASGI app.

Keeps everything on one platform: this streams SSE from the LangGraph agent and calls the
fine-tuned model server (also on Modal, see modal_app.py). Lightweight — no torch here.

Deploy:
    modal deploy modal_api.py     # prints the public https URL for the API

Secrets (OPENAI_API_KEY, FINNHUB_API_KEY) are read from your local .env at deploy time and
stored in Modal's encrypted secret store — never written to the image or the repo.
"""
import os

import modal
from dotenv import load_dotenv

load_dotenv()

# The fine-tuned model server deployed by modal_app.py.
MODEL_SERVER_URL = "https://keitake123--fin-agent-model-model-generate.modal.run"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .env({"MODEL_SERVER_URL": MODEL_SERVER_URL})
    .add_local_python_source("agent", "api", "tools")
)

secret = modal.Secret.from_dict({
    "OPENAI_API_KEY": os.environ["OPENAI_API_KEY"],
    "FINNHUB_API_KEY": os.environ["FINNHUB_API_KEY"],
})

app = modal.App("fin-agent-api")


@app.function(image=image, secrets=[secret], scaledown_window=300, timeout=180)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def fastapi_app():
    from api import app as web_app
    return web_app
