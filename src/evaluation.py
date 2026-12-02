"""Metrics and the three model-selection strategies (holdout, repeated holdout, 3-fold CV)."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

from .preprocessing import RANDOM_STATE

HOLDOUT_VAL_SIZE = 0.20                    # 80/20 train/validation split of the training data
HOLDOUT_SEED = RANDOM_STATE                # the single fixed holdout split
REPEATED_HOLDOUT_SEEDS = [42, 43, 44]      # 3 repetitions; the first equals the single holdout
CV_FOLDS = 3


def f1(y_true, y_pred) -> float:
    """F1 of the positive class (>50K), the selection metric throughout."""
    return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))


def full_metrics(y_true, y_pred, y_score) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
    }


def strategy_splits(X, y):
    """Yield (strategy, split_no, train_idx, val_idx) for all three strategies.

    All splits are stratified on income and only ever use the training data.
    """
    idx = np.arange(len(y))
    tr, va = train_test_split(idx, test_size=HOLDOUT_VAL_SIZE, stratify=y, random_state=HOLDOUT_SEED)
    yield "holdout", 0, tr, va
    for i, seed in enumerate(REPEATED_HOLDOUT_SEEDS):
        tr, va = train_test_split(idx, test_size=HOLDOUT_VAL_SIZE, stratify=y, random_state=seed)
        yield "repeated_holdout", i, tr, va
    skf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    for i, (tr, va) in enumerate(skf.split(idx, y)):
        yield "cv3", i, tr, va


def collect_results_csv() -> None:
    """Write results/results.csv: one long table with every score reported (RQ1, RQ2, RQ3)."""
    import json
    import pandas as pd
    from .preprocessing import RESULTS_DIR, TABLES_DIR

    frames = []
    rq2 = pd.read_csv(TABLES_DIR / "RQ2_performance.csv")
    for model in ("DT", "k-NN"):
        for kind in ("train", "test", "cv"):
            frames.append(pd.DataFrame({"experiment": "RQ2", "model": model, "data_version": rq2["version"],
                                        "config": "default", "strategy": "full-train" if kind != "cv" else "cv3",
                                        "metric": f"{kind}_f1", "value": rq2[f"{model}_{kind}_f1"]}))
    version = json.loads((TABLES_DIR / "RQ2_selection.json").read_text())["version"]
    for prefix, model in (("DT", "DT"), ("KNN", "k-NN"), ("RF", "RF")):
        long = pd.read_csv(TABLES_DIR / f"RQ1_{prefix}_per_split.csv")
        agg = long.groupby(["combo_id", "strategy"])[["train_f1", "val_f1", "test_f1"]].mean().reset_index()
        agg = agg.melt(id_vars=["combo_id", "strategy"], var_name="metric", value_name="value")
        frames.append(agg.rename(columns={"combo_id": "config"}).assign(experiment="RQ1", model=model,
                                                                       data_version=version))
    rq3 = pd.read_csv(TABLES_DIR / "RQ3_comparison.csv")
    num = [c for c in rq3.columns if c not in ("model", "params", "complexity")]
    rq3 = rq3.melt(id_vars=["model", "params"], value_vars=num, var_name="metric", value_name="value")
    frames.append(rq3.rename(columns={"params": "config"}).assign(experiment="RQ3", strategy="cv3-selected",
                                                                  data_version=version))
    cols = ["experiment", "model", "data_version", "strategy", "config", "metric", "value"]
    pd.concat(frames, ignore_index=True)[cols].to_csv(RESULTS_DIR / "results.csv", index=False)


def evaluate_split(pipeline, X, y, X_test, y_test, tr, va) -> dict:
    """Fit on the train part of one split; F1 on that train part, its validation part and the test set."""
    model = clone(pipeline).fit(X.iloc[tr], y.iloc[tr])
    return {
        "train_f1": f1(y.iloc[tr], model.predict(X.iloc[tr])),
        "val_f1": f1(y.iloc[va], model.predict(X.iloc[va])),
        "test_f1": f1(y_test, model.predict(X_test)),
    }
