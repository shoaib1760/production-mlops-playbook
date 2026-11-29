# =============================================================================
# app.py
# PURPOSE: Production ML serving microservice with FastAPI.
#
# 70% STARTER CODE:
#   ✅ Startup lifespan with model loading & ThreadPoolExecutor
#   ✅ GET / (root metadata)
#   ✅ GET /health (liveness & readiness probe)
#   ✅ POST /predict (single sample inference)
#
# 30% STUDENT TASK:
#   📝 Implement POST /predict/batch for high-throughput batch inference!
# =============================================================================

import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# =============================================================================
# SECTION 1 – CONFIGURATION & GLOBAL RESOURCES (Provided - 100% Done)
# =============================================================================

THREAD_POOL_SIZE = os.cpu_count() or 4
MODEL_PATH = "model.joblib"

model = None
thread_pool = None


# =============================================================================
# SECTION 2 – APPLICATION LIFESPAN (Provided - 100% Done)
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manages resource initialization and teardown.
    Loads the trained model into memory ONCE at startup.
    """
    global model, thread_pool

    # Auto-train fallback: if model.joblib doesn't exist, generate it automatically
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️ '{MODEL_PATH}' not found. Auto-generating model artifact...")
        from train_model import train_and_save_model
        train_and_save_model(MODEL_PATH)

    print(f"🚀 Loading ML model from '{MODEL_PATH}'...")
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded successfully: {type(model).__name__}")

    # Initialize bounded thread pool for offloading CPU-bound .predict() calls
    thread_pool = ThreadPoolExecutor(max_workers=THREAD_POOL_SIZE)
    print(f"✅ Thread pool initialized with {THREAD_POOL_SIZE} worker threads.")

    yield  # Server handles incoming requests

    # Shutdown logic
    print("🛑 Shutting down thread pool gracefully...")
    thread_pool.shutdown(wait=True)
    print("✅ Thread pool shutdown complete.")


# =============================================================================
# SECTION 3 – FASTAPI APP INSTANCE (Provided - 100% Done)
# =============================================================================

app = FastAPI(
    title="Production Tabular Inference API",
    description="Serves a Scikit-Learn model with automated CI quality gates.",
    version="1.0.0",
    lifespan=lifespan
)


# =============================================================================
# SECTION 4 – REQUEST & RESPONSE SCHEMAS (Pydantic)
# =============================================================================

class PredictRequest(BaseModel):
    """Validates single-sample inference request (Exactly 5 numeric floats)."""
    features: list[float] = Field(
        ...,
        min_length=5,
        max_length=5,
        description="List of exactly 5 numeric feature values.",
        examples=[[1.2, -0.5, 3.1, 0.0, 2.7]]
    )


class PredictResponse(BaseModel):
    """Standardized single-sample prediction response."""
    predicted_class: int = Field(..., description="Binary classification label (0 or 1)")
    probability: float = Field(..., description="Model confidence score for the predicted class")


# -----------------------------------------------------------------------------
# 📝 STUDENT TASK 1.1: DEFINE BATCH SCHEMAS
# -----------------------------------------------------------------------------
# Instructions for Students:
# In real MLOps, clients send batches of rows (e.g. 10 or 50 records) at once.
# Complete the Pydantic schemas below:
# 1. 'BatchPredictRequest' should accept 'instances': list[list[float]]
#    with min_length=1 and max_length=100.
# 2. 'BatchPredictResponse' should return 'predictions': list[PredictResponse]
#    and 'total_samples': int.
# -----------------------------------------------------------------------------

class BatchPredictRequest(BaseModel):
    """
    TODO [STUDENT TASK 1.1]:
    Define 'instances' as a list of lists of floats.
    Example: [[1.0, 2.0, 3.0, 4.0, 5.0], [0.5, -1.0, 2.2, 1.1, 0.0]]
    Ensure min_length=1 so empty lists are rejected.
    """
    instances: list[list[float]] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Batch of samples, where each sample contains exactly 5 features.",
        examples=[[[1.2, -0.5, 3.1, 0.0, 2.7], [0.0, 1.5, -2.1, 0.4, 1.0]]]
    )


class BatchPredictResponse(BaseModel):
    """
    TODO [STUDENT TASK 1.1]:
    Define 'predictions' as a list of PredictResponse and 'total_samples' as an integer.
    """
    predictions: list[PredictResponse] = Field(..., description="List of predictions for each sample")
    total_samples: int = Field(..., description="Total number of processed samples")


# =============================================================================
# SECTION 5 – INFERENCE WORKERS (CPU Execution)
# =============================================================================

def run_single_prediction(features: list[float]) -> dict:
    """Synchronous CPU-bound inference for a single sample."""
    if model is None:
        raise RuntimeError("Model is not loaded into memory.")
    X = np.array(features).reshape(1, -1)
    probabilities = model.predict_proba(X)[0]
    predicted_class = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_class])
    return {"predicted_class": predicted_class, "probability": confidence}


def run_batch_prediction(instances: list[list[float]]) -> list[dict]:
    """
    TODO [STUDENT TASK 1.2]:
    Implement vectorized batch inference.
    Steps:
      1. Check each sample has exactly 5 features. If any sample has != 5,
         raise ValueError("Each sample must have exactly 5 features.").
      2. Convert instances to 2D numpy array: X = np.array(instances).
      3. Compute probabilities with model.predict_proba(X).
      4. For each row, find predicted_class and confidence.
      5. Return a list of dicts: [{"predicted_class": ..., "probability": ...}, ...]
    """
    if model is None:
        raise RuntimeError("Model is not loaded into memory.")

    # Validation: Ensure every sample in the batch has exactly 5 features
    for idx, sample in enumerate(instances):
        if len(sample) != 5:
            raise ValueError(f"Sample at index {idx} has {len(sample)} features; expected 5.")

    X = np.array(instances)
    probabilities = model.predict_proba(X)

    results = []
    for probas in probabilities:
        pred_class = int(np.argmax(probas))
        confidence = float(probas[pred_class])
        results.append({
            "predicted_class": pred_class,
            "probability": confidence
        })
    return results


# =============================================================================
# SECTION 6 – ENDPOINTS: /, /health, /predict, /predict/batch
# =============================================================================

@app.get("/")
def root():
    """Welcome endpoint providing service metadata."""
    return {
        "message": "Production ML Inference API is running.",
        "version": "1.0.0",
        "docs_url": "/docs"
    }


@app.get("/health")
def health():
    """Health & readiness check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "thread_pool_size": THREAD_POOL_SIZE
    }


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    """Single sample ML Prediction Endpoint."""
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(
        thread_pool,
        run_single_prediction,
        request.features
    )
    return result


# -----------------------------------------------------------------------------
# 📝 STUDENT TASK 1.3: BATCH PREDICTION ENDPOINT
# -----------------------------------------------------------------------------
@app.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest):
    """
    TODO [STUDENT TASK 1.3]:
    1. Offload 'run_batch_prediction' to the 'thread_pool' using loop.run_in_executor().
    2. Catch ValueError and raise HTTPException(status_code=400, detail=str(err)).
    3. Return a BatchPredictResponse with the predictions and total_samples count.
    """
    loop = asyncio.get_running_loop()
    try:
        results = await loop.run_in_executor(
            thread_pool,
            run_batch_prediction,
            request.instances
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    return BatchPredictResponse(
        predictions=results,
        total_samples=len(results)
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)

