"""Train baseline incident-risk models (Phase 3).

Why this exists: this is the "predict risk before it happens" core. It trains
two baselines (Random Forest and gradient boosting) on a time-respecting split
and persists the artifacts the API/dashboard load at serve time. XGBoost is used
when installed; otherwise it gracefully falls back to scikit-learn's
HistGradientBoosting so the project still runs end-to-end on a clean machine.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from .. import config
from ..graph.builder import GraphBuilder
from . import features as F

try:  # XGBoost is preferred but optional (heavy wheel on some platforms).
    from xgboost import XGBClassifier

    _HAS_XGB = True
except Exception:  # pragma: no cover - exercised only when xgboost is absent
    _HAS_XGB = False


def build_models(seed: int = config.DEFAULT_SEED) -> dict:
    """Return a name -> unfitted estimator mapping for the benchmark."""
    models: dict = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    }
    if _HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=350,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=seed,
        )
    else:
        models["HistGradientBoosting"] = HistGradientBoostingClassifier(
            max_depth=4,
            learning_rate=0.06,
            max_iter=350,
            random_state=seed,
        )
    return models


def _safe_auc(y_true: np.ndarray, proba: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, proba))


def train_and_save(
    out_dir: Path = config.MODELS_DIR,
    processed_dir: Path = config.PROCESSED_DIR,
    seed: int = config.DEFAULT_SEED,
) -> dict:
    """Build features, train all models, persist artifacts, return metrics."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    out_dir = Path(out_dir)
    processed_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    g = GraphBuilder().build()
    df = F.build_feature_matrix(g)
    df.to_csv(processed_dir / "features.csv", index=False)

    train_df, test_df = F.time_split(df)
    X_train, y_train = F.matrix(train_df, use_graph=True)
    X_test, y_test = F.matrix(test_df, use_graph=True)

    metrics: dict = {"n_train": len(train_df), "n_test": len(test_df), "models": {}}
    for name, model in build_models(seed).items():
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)
        metrics["models"][name] = {
            "auc": round(_safe_auc(y_test, proba), 4),
            "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
            "precision": round(
                float(precision_score(y_test, preds, zero_division=0)), 4
            ),
            "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
        }
        joblib.dump(model, out_dir / f"{name}.joblib")

    # Pick the best model by AUC as the "primary" one the API serves.
    best = max(
        metrics["models"],
        key=lambda m: (metrics["models"][m]["auc"] or 0),
    )
    metrics["primary_model"] = best
    metrics["feature_columns"] = F.feature_columns(use_graph=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    config.ensure_dirs()
    metrics = train_and_save()
    print("Trained models (time-respecting split):")
    for name, m in metrics["models"].items():
        print(
            f"  {name:22s} AUC={m['auc']}  F1={m['f1']}  "
            f"P={m['precision']}  R={m['recall']}"
        )
    print(f"Primary model: {metrics['primary_model']}")
    print(f"Artifacts in: {config.MODELS_DIR}")


if __name__ == "__main__":
    main()
