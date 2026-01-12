from __future__ import annotations
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression

FEATURES = [
    "task_count",
    "priority_sum",
    "context_switches",
    "deadlines_missed",
    "minuts_late_total",
    "minuts_overtime"
]

def _get(m: Dict[str, Any], key: str) -> float:
    v = m.get(key, 0)
    try:
        return float(v)
    except Exception:
        return 0.0
    
def metrics_to_vec(metrics: Dict[str, Any]) -> np.ndarray:
    return np.array([_get(metrics, k) for k in FEATURES], dtype=np.float32)

def build_dataset(rows: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Each row contains:
      - metrics_a (dict)
      - metrics_b (dict)
      - choice ('A' or 'B')

    We learn from differences:
      X = vec(B) - vec(A)
      y = 1 if preferred B else 0
    """
    X_list = []
    y_list = []

    for r in rows:
        a = r["metrics_a"]
        b = r["metrics_b"]
        choice = r["choice"]

        xa = metrics_to_vec(a)
        xb = metrics_to_vec(b)

        X_list.append(xb - xa)
        y_list.append(1 if choice == "B" else 0)

    X = np.vstack(X_list) if X_list else np.zeros((0, len(FEATURES)), dtype=np.float32)
    y = np.array(y_list, dtype=np.int64) if y_list else np.zeros((0,), dtype=np.int64)
    return X, y

def train_logreg(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    if len(y) < 5:
        return {"ok": False, "error": "Need at least 5 preferences to train."}

    model = LogisticRegression(solver="liblinear")
    model.fit(X, y)

    acc = float(model.score(X, y))
    weights = model.coef_[0].tolist()
    bias = float(model.intercept_[0])

    return {
        "ok": True,
        "train_accuracy": acc,
        "feature_names": FEATURES,
        "weights": weights,
        "bias": bias,
    }