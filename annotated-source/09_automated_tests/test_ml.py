"""Tests for feature engineering and training (Phase 3)."""

from __future__ import annotations

import json

import numpy as np

from opencybergraph.ml import features as F
from opencybergraph.ml import train as T


def test_feature_matrix_shape_and_target(small_graph):
    df = F.build_feature_matrix(small_graph)
    assert len(df) > 0
    for col in F.ALL_FEATURES + [F.TARGET]:
        assert col in df.columns
    assert not df[F.ALL_FEATURES].isna().any().any()
    assert set(df[F.TARGET].unique()).issubset({0, 1})


def test_time_split_is_chronological(small_graph):
    df = F.build_feature_matrix(small_graph)
    train, test = F.time_split(df, test_frac=0.25)
    assert len(train) + len(test) == len(df)
    if len(train) and len(test):
        assert train["release_date"].max() <= test["release_date"].min()


def test_matrix_feature_groups(small_graph):
    df = F.build_feature_matrix(small_graph)
    X_all, y = F.matrix(df, use_graph=True)
    X_tab, _ = F.matrix(df, use_graph=False)
    assert X_all.shape[1] == len(F.ALL_FEATURES)
    assert X_tab.shape[1] == len(F.TABULAR_FEATURES)
    assert X_all.shape[1] > X_tab.shape[1]
    assert set(np.unique(y)).issubset({0, 1})


def test_train_and_save_writes_artifacts(synthetic_dataset, tmp_path):
    out = tmp_path / "models"
    proc = tmp_path / "processed"
    metrics = T.train_and_save(out_dir=out, processed_dir=proc, seed=42)

    assert (proc / "features.csv").exists()
    assert (out / "metrics.json").exists()
    assert metrics["primary_model"] in metrics["models"]
    assert (out / f"{metrics['primary_model']}.joblib").exists()

    saved = json.loads((out / "metrics.json").read_text())
    for m in saved["models"].values():
        for k in ("auc", "f1", "precision", "recall"):
            v = m[k]
            assert v != v or 0.0 <= v <= 1.0  # NaN or within [0, 1]
