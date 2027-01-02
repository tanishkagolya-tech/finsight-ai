"""Serving code for the fraud model: load the saved model and score transactions."""
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_model = None
_threshold = None


def _load():
    global _model, _threshold
    if _model is None:
        _model = joblib.load(ROOT / "models" / "xgb_fraud.joblib")
        _threshold = float(json.loads((ROOT / "models" / "threshold.json").read_text())["threshold"])
    return _model, _threshold


def _needed(model):
    names = getattr(model, "feature_names_in_", None)
    return list(names) if names is not None else list(model.get_booster().feature_names)


def threshold() -> float:
    return _load()[1]


def feature_names() -> list:
    return _needed(_load()[0])


def score(df: pd.DataFrame) -> pd.DataFrame:
    """Return fraud probability and an alert flag (probability >= the chosen threshold) per row."""
    model, thr = _load()
    X = df.copy()
    X.columns = [str(c).lower() for c in X.columns]
    need = _needed(model)
    missing = [c for c in need if c not in X.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    X = X[need].astype(float)
    if X.isna().any().any():
        raise ValueError("Input contains missing values")
    prob = model.predict_proba(X)[:, 1]
    return pd.DataFrame({"fraud_probability": prob, "alert": prob >= thr}, index=df.index)