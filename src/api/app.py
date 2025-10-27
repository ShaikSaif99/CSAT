# src/api/app.py
"""
FastAPI inference service for DeepCSAT baseline model.

Run:
    uvicorn src.api.app:app --reload --port 8000

Example request:
    POST http://127.0.0.1:8000/predict
    {
      "customer_remarks": "Delivery delayed but product ok.",
      "channel_name": "Inbound",
      "category": "Delivery",
      "sub_category": "Late Delivery",
      "agent_shift": "Morning",
      "tenure_bucket": "1-6 months",
      "item_price": 1299.0,
      "connected_handling_time": 420
    }

Response:
    {
      "prediction": 5,
      "proba": {"1": 0.01, "2": 0.03, "3": 0.10, "4": 0.20, "5": 0.66}
    }
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
from pathlib import Path
import joblib
import numpy as np

MODEL_PATH = Path("D:/DeepCSAT/models/baseline_csat_model_stable.joblib")

app = FastAPI(title="DeepCSAT Inference API", version="1.0")

# ---------------------------
# Pydantic request schema
# ---------------------------
class PredictRequest(BaseModel):
    customer_remarks: Optional[str] = Field("", description="Customer remarks / complaint text")
    channel_name: Optional[str] = Field("unknown")
    category: Optional[str] = Field("unknown")
    sub_category: Optional[str] = Field("unknown")
    agent_shift: Optional[str] = Field("unknown")
    tenure_bucket: Optional[str] = Field("unknown")
    item_price: Optional[float] = Field(0.0)
    connected_handling_time: Optional[float] = Field(0.0)

# ---------------------------
# Startup: load model
# ---------------------------
@app.on_event("startup")
def load_model():
    global MODEL, MODEL_CLASSES
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Train model first.")
    artifact = joblib.load(MODEL_PATH)
    # artifact could be the pipeline itself or a dict {"model": pipeline, ...}
    if isinstance(artifact, dict) and "model" in artifact:
        MODEL = artifact["model"]
    else:
        MODEL = artifact
    # Attempt to extract class labels (works for sklearn classifiers)
    try:
        MODEL_CLASSES = getattr(MODEL.named_steps["model"], "classes_", None)
    except Exception:
        MODEL_CLASSES = None

# ---------------------------
# Utility: prepare a single-row DataFrame
# ---------------------------
def make_input_df(payload: PredictRequest):
    """
    Construct dict matching training input columns and order.
    The pipeline expects a DataFrame or array-like with column names:
    categorical_cols + numeric_cols + [text_col], same as training script.
    """
    data = {
        "channel_name": payload.channel_name if payload.channel_name is not None else "unknown",
        "category": payload.category if payload.category is not None else "unknown",
        "sub_category": payload.sub_category if payload.sub_category is not None else "unknown",
        "agent_shift": payload.agent_shift if payload.agent_shift is not None else "unknown",
        "tenure_bucket": payload.tenure_bucket if payload.tenure_bucket is not None else "unknown",
        "item_price": payload.item_price if payload.item_price is not None else 0.0,
        "connected_handling_time": payload.connected_handling_time if payload.connected_handling_time is not None else 0.0,
        "customer_remarks": payload.customer_remarks if payload.customer_remarks is not None else ""
    }
    # Return as 1-row pandas DataFrame (pipeline expects DataFrame with columns)
    try:
        import pandas as pd
        return pd.DataFrame([data])
    except Exception:
        # Fallback to list of dict if pandas missing (unlikely)
        return [data]

# ---------------------------
# Prediction endpoint
# ---------------------------
@app.post("/predict")
def predict(req: PredictRequest):
    try:
        input_df = make_input_df(req)
        # Defensive: ensure text fields are strings
        if hasattr(input_df, "astype"):
            # common case: pandas DataFrame
            for col in input_df.columns:
                if input_df[col].dtype == object or col == "customer_remarks":
                    input_df[col] = input_df[col].astype(str).fillna("")
        # Run prediction
        preds = MODEL.predict(input_df)
        pred = int(np.array(preds).ravel()[0])
        # Try to get class probabilities (if supported)
        proba_dict = None
        if hasattr(MODEL, "predict_proba"):
            try:
                probs = MODEL.predict_proba(input_df)[0]
                # Map class labels to probabilities if possible
                if MODEL_CLASSES is not None:
                    proba_dict = {str(int(cls)): float(p) for cls, p in zip(MODEL_CLASSES, probs)}
                else:
                    # fallback: label indices
                    proba_dict = {str(i): float(p) for i, p in enumerate(probs)}
            except Exception:
                proba_dict = None

        response = {"prediction": pred}
        if proba_dict is not None:
            response["proba"] = proba_dict
        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ---------------------------
# Simple healthcheck
# ---------------------------
@app.get("/health")
def health():
    return {"status": "ok"}
