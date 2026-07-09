"""Serverless-GPU deployment of the fine-tuned function-calling model server on Modal.

Mirrors server.py's contract: POST /generate {query, tools} -> {output, made_call}.
Runs on a T4 GPU, scales to zero when idle (free while nobody is using it), and drops
per-call latency from ~15s (CPU) to ~1s.

Deploy:
    pip install modal
    modal token new                 # one-time auth
    modal deploy modal_app.py       # prints a public https URL

Then point the agent at it:
    MODEL_SERVER_URL=https://<your-workspace>--fin-agent-model-generate.modal.run
"""
import modal

MODEL_ID = "Keitsuna123/llama-3.2-1b-fc-pathb"


def _bake_weights():
    """Download the model at image-build time so cold starts don't re-fetch it."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    AutoTokenizer.from_pretrained(MODEL_ID)
    AutoModelForCausalLM.from_pretrained(MODEL_ID)


image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("transformers==5.13.0", "torch==2.13.0", "fastapi==0.139.0", "pydantic==2.13.4")
    .run_function(_bake_weights)
)

app = modal.App("fin-agent-model")


@app.cls(image=image, gpu="T4", scaledown_window=120)
class Model:
    @modal.enter()
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, torch_dtype=torch.float16
        ).to("cuda")
        self.model.eval()

    @modal.fastapi_endpoint(method="POST")
    def generate(self, req: dict):
        import torch
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": req["query"]}],
            tools=req["tools"], tokenize=False, add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=200, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        resp = self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip()
        made_call = resp.startswith("{") and '"name"' in resp
        return {"output": resp, "made_call": made_call}
