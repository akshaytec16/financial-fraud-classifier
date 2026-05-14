"""
api.py — FastAPI inference server for the financial fraud text classifier.

The model is loaded once at server startup and kept in memory.
All three endpoints share the same singleton model and tokenizer.

Endpoints:
  GET  /health          — liveness check; confirms model is loaded
  POST /predict         — classify a single text string
  POST /predict/batch   — classify up to 64 texts in one call

Usage:
    uvicorn src.api:app --host 0.0.0.0 --port 8000

Example request:
    curl -X POST http://localhost:8000/predict \
         -H "Content-Type: application/json" \
         -d '{"text": "Unauthorized wire transfer to overseas account"}'
"""

import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

MODEL_DIR  = Path("models/best_model")   # written by train.py
MAX_LENGTH = 128                          # must match the value used during training
MAX_BATCH  = 64                           # hard cap on /predict/batch payload size
LABELS     = {0: "LEGITIMATE", 1: "FRAUD"}


# ─────────────────────────────────────────────────────────────────────────────
# Global model state (populated at startup, read-only during requests)
# ─────────────────────────────────────────────────────────────────────────────

_model:     DistilBertForSequenceClassification | None = None
_tokenizer: DistilBertTokenizerFast | None             = None
_device:    torch.device | None                        = None


# ─────────────────────────────────────────────────────────────────────────────
# Startup / shutdown lifecycle
# ─────────────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan handler — runs before the server accepts requests.
    Loads the model and tokenizer from disk once and holds them in memory.
    A startup failure (missing model dir) is raised immediately so the
    process crashes with a clear message rather than serving bad responses.
    """
    global _model, _tokenizer, _device

    if not MODEL_DIR.exists():
        raise RuntimeError(
            f"Model directory '{MODEL_DIR}' not found. "
            "Run src/train.py first to generate a checkpoint."
        )

    _device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
    _model     = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR).to(_device)
    _model.eval()  # disable dropout for deterministic inference

    print(f"[api] Model loaded on {_device}  ({MODEL_DIR})")
    if _device.type == "cuda":
        print(f"[api] GPU: {torch.cuda.get_device_name(0)}")

    yield  # server is live; requests are served from here

    # Teardown: nothing to release explicitly — Python GC handles tensors
    print("[api] Shutting down.")


# ─────────────────────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Financial Fraud Text Classifier",
    description=(
        "DistilBERT-based binary classifier that labels financial text as "
        "FRAUD or LEGITIMATE. Built with PyTorch + HuggingFace Transformers."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────────────────────────────────────
# Request / response schemas
# ─────────────────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=512,
        examples=["Unauthorized wire transfer to offshore account at 3am"],
    )

class PredictResponse(BaseModel):
    label:      str    # "FRAUD" or "LEGITIMATE"
    confidence: float  # probability of the predicted class, 0–1
    latency_ms: float  # wall-clock inference time in milliseconds

class BatchRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH,
        examples=[["Suspicious ATM withdrawal", "Monthly salary deposit"]],
    )

class BatchResponse(BaseModel):
    predictions:   list[PredictResponse]
    total_latency_ms: float  # wall-clock time for the entire batch


# ─────────────────────────────────────────────────────────────────────────────
# Core inference function (shared by both endpoints)
# ─────────────────────────────────────────────────────────────────────────────

def _infer(texts: list[str]) -> list[dict]:
    """
    Tokenize a list of strings and return {label, confidence} for each.
    Runs under torch.no_grad() to skip the autograd graph — saves memory
    and speeds up inference.
    """
    # Pad/truncate to the same length used during training
    encodings = _tokenizer(
        texts,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids      = encodings["input_ids"].to(_device)
    attention_mask = encodings["attention_mask"].to(_device)

    with torch.no_grad():
        outputs = _model(input_ids=input_ids, attention_mask=attention_mask)

    # Softmax over the two logits → [P(LEGITIMATE), P(FRAUD)]
    probs       = torch.softmax(outputs.logits, dim=-1).cpu()
    pred_indices = torch.argmax(probs, dim=-1).tolist()

    return [
        {
            "label":      LABELS[idx],
            "confidence": round(float(probs[i, idx]), 4),
        }
        for i, idx in enumerate(pred_indices)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", summary="Liveness check")
def health() -> dict:
    """
    Returns 200 with model status. A load balancer or k8s readiness probe
    can poll this to confirm the server is ready before routing traffic.
    """
    return {
        "status":       "ok",
        "model_loaded": _model is not None,
        "device":       str(_device),
        "model_dir":    str(MODEL_DIR),
    }


@app.post(
    "/predict",
    response_model=PredictResponse,
    summary="Classify a single text string",
)
def predict(request: PredictRequest) -> PredictResponse:
    """
    Classify one piece of financial text.
    Returns label (FRAUD / LEGITIMATE), confidence score, and latency.
    """
    t0 = time.perf_counter()
    results = _infer([request.text])
    latency_ms = (time.perf_counter() - t0) * 1000

    return PredictResponse(
        label=results[0]["label"],
        confidence=results[0]["confidence"],
        latency_ms=round(latency_ms, 2),
    )


@app.post(
    "/predict/batch",
    response_model=BatchResponse,
    summary="Classify up to 64 texts in a single request",
)
def predict_batch(request: BatchRequest) -> BatchResponse:
    """
    Classify a list of financial texts.
    Batching is more efficient than N sequential /predict calls because the
    GPU processes all sequences in a single forward pass.
    """
    if len(request.texts) > MAX_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(request.texts)} exceeds maximum of {MAX_BATCH}.",
        )

    t0 = time.perf_counter()
    results = _infer(request.texts)
    total_ms = (time.perf_counter() - t0) * 1000
    # Report per-item latency so callers can estimate throughput
    per_item_ms = round(total_ms / len(results), 2)

    return BatchResponse(
        predictions=[
            PredictResponse(
                label=r["label"],
                confidence=r["confidence"],
                latency_ms=per_item_ms,
            )
            for r in results
        ],
        total_latency_ms=round(total_ms, 2),
    )
