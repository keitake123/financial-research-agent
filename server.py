from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

app = FastAPI(title="Function-Calling Model Server")

MODEL_ID = "Keitsuna123/llama-3.2-1b-fc-pathb"
print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
model.eval()
print("Model loaded.")


class GenerateRequest(BaseModel):
    query: str
    tools: list


class GenerateResponse(BaseModel):
    output: str
    made_call: bool


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": req.query}],
        tools=req.tools, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=200, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    made_call = resp.startswith("{") and '"name"' in resp
    return GenerateResponse(output=resp, made_call=made_call)


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}