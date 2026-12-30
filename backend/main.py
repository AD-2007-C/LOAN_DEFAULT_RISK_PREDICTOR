"""
main.py - FastAPI service for the loan default model (lives in backend/).

Run from the REPO ROOT:   uvicorn backend.main:app --reload
or from backend/:         uvicorn main:app --reload
Docs:   http://127.0.0.1:8000/docs

Environment variables (all optional):
    MODEL_PATH   default: loan_defaulter_pipeline.joblib next to this file
    META_PATH    default: model_meta.json next to this file (holds the threshold)
    THRESHOLD    overrides the threshold from META_PATH (falls back to 0.5)
"""
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Union

BASE_DIR = Path(__file__).resolve().parent
# Makes `credit_features` importable (and unpicklable) no matter where uvicorn is started.
sys.path.insert(0, str(BASE_DIR))

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from credit_features import (FEATURE_COLS, RAW_CAT_COLS, RAW_NUM_COLS,
                             CreditFeatureEngineer)

# --- Compatibility shim -------------------------------------------------------
# Lets you load an OLD pickle that was saved while the class was defined inside
# the notebook (`__main__.CreditFeatureEngineer`). Once you re-save the model
# with `from credit_features import CreditFeatureEngineer` (see colab_save_cell.py)
# this line is no longer needed, but it is harmless.
sys.modules["__main__"].CreditFeatureEngineer = CreditFeatureEngineer
# ------------------------------------------------------------------------------

MODEL_PATH = os.environ.get("MODEL_PATH", str(BASE_DIR / "loan_defaulter_pipeline.joblib"))
META_PATH = os.environ.get("META_PATH", str(BASE_DIR / "model_meta.json"))

try:  # explanations are optional: the API still works without shap installed
    import shap
except ImportError:  # pragma: no cover
    shap = None


def _parent_feature(encoded_name: str) -> str:
    """'cat__Neg_ammortization_neg_amm' -> 'Neg_ammortization'; 'num__LTV' -> 'LTV'."""
    name = encoded_name.split("__", 1)[-1]
    for col in RAW_CAT_COLS:
        if name.startswith(col + "_"):
            return col
    return name


@asynccontextmanager
async def lifespan(app: FastAPI):
    pipe = joblib.load(MODEL_PATH)  # also reads plain pickle files
    meta = {}
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            meta = json.load(f)

    columns = pipe.named_steps["preprocess"]
    encoder = columns.named_transformers_["cat"].named_steps["onehot"]

    app.state.meta = meta
    app.state.pipe = pipe
    app.state.prep = pipe[:-1]  # everything except the model
    app.state.threshold = float(os.environ.get("THRESHOLD", meta.get("threshold", 0.5)))
    app.state.version = meta.get("version", "unversioned")
    app.state.allowed = {
        col: [str(v) for v in cats] for col, cats in zip(RAW_CAT_COLS, encoder.categories_)
    }
    app.state.feature_names = list(columns.get_feature_names_out())
    app.state.explainer = (
        shap.TreeExplainer(pipe.named_steps["model"]) if shap is not None else None
    )
    yield


app = FastAPI(title="Loan Default Risk API", version="1.0", lifespan=lifespan)


class Applicant(BaseModel):
    loan_amount: float = Field(gt=0, examples=[250000])
    # SCOPE: the model was trained only on applications with income, LTV and dtir1
    # recorded, so all three are REQUIRED. Anything else belongs in manual review.
    income: float = Field(gt=0, description="MONTHLY income, same unit as training data", examples=[6000])
    term: float = Field(gt=0, description="Loan term in months", examples=[360])
    Credit_Score: float = Field(ge=300, le=900, examples=[720])
    LTV: float = Field(ge=0, description="Loan-to-value, percent", examples=[78.5])
    dtir1: float = Field(ge=0, description="Debt-to-income ratio, percent", examples=[36])
    Neg_ammortization: str = Field(examples=["not_neg"])
    age: str = Field(examples=["35-44"])
    loan_purpose: str = Field(examples=["p1"])
    loan_limit: Optional[str] = Field(default=None, examples=["cf"])
    approv_in_adv: Optional[str] = Field(default=None, examples=["nopre"])
    Credit_Worthiness: Optional[str] = Field(default=None, examples=["l1"])


class Reason(BaseModel):
    feature: str
    value: Optional[Union[float, str]] = None
    shap_log_odds: float
    effect: str


class Prediction(BaseModel):
    default_probability: float
    decision: str
    threshold: float
    model_version: str
    reasons: list[Reason] = []


def to_frame(a: Applicant) -> pd.DataFrame:
    d = a.model_dump()
    # Training data had NaN in these two columns replaced by 'Unknown' BEFORE the
    # pipeline, so the pipeline never learned to impute them. Mirror that here.
    for c in ("loan_limit", "approv_in_adv"):
        if d[c] is None:
            d[c] = "Unknown"
    row = pd.DataFrame([d])[FEATURE_COLS]
    for c in RAW_NUM_COLS:
        row[c] = pd.to_numeric(row[c], errors="coerce")
    for c in RAW_CAT_COLS:
        row[c] = row[c].astype(object).where(row[c].notna(), np.nan)
    return row


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    return float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.version, "threshold": app.state.threshold,
            "explanations": app.state.explainer is not None}


@app.get("/schema")
def schema():
    """Valid values for each categorical field, read from the fitted encoder."""
    return app.state.allowed


@app.get("/model-info")
def model_info():
    """Version, threshold, scope and held-out test metrics (single source of truth for the UI)."""
    meta = app.state.meta
    return {"model_version": app.state.version, "threshold": app.state.threshold,
            **{k: meta[k] for k in ("scope", "test_metrics", "cost_fn", "cost_fp") if k in meta}}


@app.post("/predict", response_model=Prediction)
def predict(applicant: Applicant, explain: bool = True, top_k: int = 5):
    state = app.state
    for col in RAW_CAT_COLS:
        v = getattr(applicant, col)
        if v is not None and v not in state.allowed[col]:
            raise HTTPException(422, detail=f"{col}={v!r} is not valid. Allowed: {state.allowed[col]}")

    row = to_frame(applicant)
    prob = float(state.pipe.predict_proba(row)[0, 1])

    reasons = []
    if explain and state.explainer is not None:
        xt = state.prep.transform(row)
        sv = np.asarray(state.explainer.shap_values(xt))[0]
        grouped = {}
        for name, val in zip(state.feature_names, sv):
            p = _parent_feature(name)
            grouped[p] = grouped.get(p, 0.0) + float(val)
        engineered = state.pipe.named_steps["feature_engineering"].transform(row)
        for feat, val in sorted(grouped.items(), key=lambda kv: -abs(kv[1]))[:top_k]:
            raw = engineered.iloc[0][feat] if feat in engineered.columns else None
            reasons.append(Reason(feature=feat, value=_clean(raw), shap_log_odds=round(val, 4),
                                  effect="raises risk" if val > 0 else "lowers risk"))

    return Prediction(
        default_probability=round(prob, 4),
        decision="FLAG_FOR_REVIEW" if prob >= state.threshold else "APPROVE",
        threshold=state.threshold,
        model_version=state.version,
        reasons=reasons,
    )