"""RQ3 - Model performance (owner: Julian Fennema).

Uses the configurations chosen by 3-fold CV in RQ1, retrains DT, k-NN and RF on all the training
data, and compares them with the majority-class and random-prediction baselines on the test set:
accuracy, precision, recall, F1, ROC-AUC, fit / predict runtime and model size / complexity.

Requires results/tables/RQ1_selection.json and RQ2_selection.json.
Run from the project root:  python experiments/RQ3.py
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

from src.evaluation import collect_results_csv, full_metrics
from src.models import make_pipeline
from src.preprocessing import FIGURES_DIR, TABLES_DIR, ensure_dirs, load_splits

CHOSEN_STRATEGY = "cv3"
N_TIMING_REPEATS = 3  # fit/predict are repeated and the median time is reported


def _clean_params(p: dict) -> dict:
    """Restore Python types for hyperparameters read back from JSON ('None' -> None, '16' -> 16)."""
    out = {}
    for k, v in p.items():
        if isinstance(v, str) and v not in ("None", "sqrt", "log2") and v.replace(".", "", 1).isdigit():
            v = float(v)
        if v == "None" or v is None:
            out[k] = None
        elif isinstance(v, float) and v.is_integer() and k != "max_features":
            out[k] = int(v)
        else:
            out[k] = v
    return out


def complexity(model_name: str, pipe) -> str:
    clf = pipe.named_steps["clf"]
    if model_name == "DT":
        return f"{clf.tree_.node_count} nodes, {clf.get_n_leaves()} leaves, depth {clf.get_depth()}"
    if model_name == "RF":
        nodes = sum(t.tree_.node_count for t in clf.estimators_)
        return f"{len(clf.estimators_)} trees, {nodes:,} nodes total"
    if model_name == "k-NN":
        return f"stores {clf.n_samples_fit_:,} training rows x {clf.n_features_in_} features"
    return "no learned structure"


def main():
    ensure_dirs()
    rq1 = json.loads((TABLES_DIR / "RQ1_selection.json").read_text())
    rq2 = json.loads((TABLES_DIR / "RQ2_selection.json").read_text())
    method, n_bins = rq2["method"], rq2["n_bins"]
    X_train, X_test, y_train, y_test = load_splits()

    models = {"Majority": {}, "Random": {}}
    for m in ("DT", "k-NN", "RF"):
        models[m] = _clean_params(rq1["models"][m][CHOSEN_STRATEGY]["params"])

    rows, cms = [], {}
    for name, params in models.items():
        fit_times, pred_times = [], []
        for _ in range(N_TIMING_REPEATS):
            pipe = make_pipeline(name, params, method, n_bins)
            t0 = time.perf_counter(); pipe.fit(X_train, y_train); fit_times.append(time.perf_counter() - t0)
            t0 = time.perf_counter(); y_pred = pipe.predict(X_test); pred_times.append(time.perf_counter() - t0)
        y_score = pipe.predict_proba(X_test)[:, 1]
        m = full_metrics(y_test, y_pred, y_score)
        rows.append({"model": name, "params": json.dumps(params) if params else "-",
                     "train_accuracy": accuracy_score(y_train, pipe.predict(X_train)),
                     "test_accuracy": m["accuracy"], "test_precision": m["precision"],
                     "test_recall": m["recall"], "test_f1": m["f1"], "test_roc_auc": m["roc_auc"],
                     "fit_time_s": float(np.median(fit_times)),
                     "predict_time_s": float(np.median(pred_times)),
                     "model_size_kb": len(pickle.dumps(pipe)) / 1024,
                     "complexity": complexity(name, pipe)})
        cms[name] = confusion_matrix(y_test, y_pred).tolist()
        print(f"{name:9s} acc={m['accuracy']:.4f} f1={m['f1']:.4f} auc={m['roc_auc']:.4f}")

    res = pd.DataFrame(rows)
    res.to_csv(TABLES_DIR / "RQ3_comparison.csv", index=False)
    (TABLES_DIR / "RQ3_confusion_matrices.json").write_text(json.dumps(
        {"labels": ["<=50K", ">50K"], "rows_true_cols_pred": cms}, indent=2))

    names = res["model"].tolist()
    x = np.arange(len(names))

    # Figure: train vs test accuracy.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - 0.2, res["train_accuracy"], 0.4, label="Training data")
    b2 = ax.bar(x + 0.2, res["test_accuracy"], 0.4, label="Test data")
    ax.bar_label(b1, fmt="%.3f", fontsize=7); ax.bar_label(b2, fmt="%.3f", fontsize=7)
    ax.set_xticks(x, names); ax.set_ylim(0, 1.08)
    ax.set_xlabel("Classifier"); ax.set_ylabel("Accuracy")
    ax.set_title("RQ3: Training vs test accuracy of the 5 methods")
    ax.legend(loc="lower right"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "RQ3_train_vs_test_accuracy.png", dpi=200); plt.close(fig)

    # Figure: all test metrics.
    metrics = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.16
    for i, met in enumerate(metrics):
        ax.bar(x + (i - 2) * w, res[met], w, label=met.replace("test_", "").replace("_", "-").upper()
               if met == "test_roc_auc" else met.replace("test_", "").capitalize())
    ax.set_xticks(x, names); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Classifier"); ax.set_ylabel("Score on test set")
    ax.set_title("RQ3: Test-set metrics of the 5 methods")
    ax.legend(ncol=5, fontsize=8, loc="upper left"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "RQ3_test_metrics.png", dpi=200); plt.close(fig)

    # Figure: runtime (log scale).
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, res["fit_time_s"], 0.4, label="Fit (all training data)")
    ax.bar(x + 0.2, res["predict_time_s"], 0.4, label="Predict (test set)")
    ax.set_yscale("log"); ax.set_xticks(x, names)
    ax.set_xlabel("Classifier"); ax.set_ylabel("Seconds (log scale, median of 3 runs)")
    ax.set_title("RQ3: Runtime of the 5 methods")
    ax.legend(); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "RQ3_runtime.png", dpi=200); plt.close(fig)

    collect_results_csv()  # last step: results/results.csv with every reported score


if __name__ == "__main__":
    main()
