"""FastAPI backend: serves the REAL fine-tuned models saved by the notebooks in models/.
Run from the project root:   uvicorn api.app:app --reload
Then open http://127.0.0.1:8000/docs (Swagger UI) or frontend/index.html
"""
import os, time
from contextlib import asynccontextmanager
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models")
KEYS = ["distilbert", "bert_base", "roberta_base", "albert_base", "electra_small", "deberta_v3_small"]
LABELS = {0: "Human", 1: "AI"}
registry = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    # models are loaded ONCE at startup, not per request
    for k in KEYS:
        path = os.path.join(MODELS_DIR, k)
        if os.path.isdir(path):
            tok = AutoTokenizer.from_pretrained(path)
            mdl = AutoModelForSequenceClassification.from_pretrained(path).eval()
            registry[k] = (tok, mdl)
    print("Loaded models:", list(registry))
    yield

app = FastAPI(title="AI vs Human Text Detection API",
              description="DSC 311 - fine-tuned Transformer detectors. Choose a model with the `model` field.",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class PredictIn(BaseModel):
    text: str = Field(..., min_length=10, max_length=20000, description="Text to classify")
    model: str = Field("deberta_v3_small", description="One of GET /models")

class PredictOut(BaseModel):
    model: str
    label: str
    confidence: float
    probabilities: dict
    inference_time_ms: float

@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(registry)}

@app.get("/models")
def models():
    return {"available": list(registry)}

@app.post("/predict", response_model=PredictOut)
def predict(body: PredictIn):
    if not registry:
        raise HTTPException(503, "No models found in models/. Run the notebooks first.")
    if body.model not in registry:
        raise HTTPException(400, f"Unknown model '{body.model}'. Available: {list(registry)}")
    if not body.text.strip():
        raise HTTPException(422, "Text must not be blank")
    tok, mdl = registry[body.model]
    t0 = time.perf_counter()
    enc = tok(body.text, truncation=True, max_length=256, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(mdl(**enc).logits, -1)[0]
    ms = (time.perf_counter() - t0) * 1000
    idx = int(probs.argmax())
    return PredictOut(model=body.model, label=LABELS[idx], confidence=round(float(probs[idx]), 4),
                      probabilities={"Human": round(float(probs[0]), 4), "AI": round(float(probs[1]), 4)},
                      inference_time_ms=round(ms, 2))
