"""RQ2 - Discretization (owner: Chris Lantigua).

Builds the 10 versions of the training data (d0 original; d1 equal width, d2 equal depth,
d3 k-means, each with 3/5/8 bins), trains default Decision Tree and k-NN models on each, and
reports train/test F1. Discretizers are fitted on the training data only.

To pick the version used in RQ1 without looking at the test set, we also compute the
3-fold cross-validated F1 on the training data and choose the version with the best mean CV F1
across the two classifiers.

Also writes the dataset statistics used in report section 3.

Run from the project root:  python experiments/RQ2.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.discretization import Discretizer
from src.evaluation import f1
from src.models import DATA_VERSIONS, make_pipeline
from src.preprocessing import (CONTINUOUS_COLUMNS, DATA_DIR, FIGURES_DIR, RANDOM_STATE,
                               TABLES_DIR, ensure_dirs, load_splits, write_dataset_summary)

METHOD_NAMES = {None: "Original (continuous)", "equal_width": "Equal width",
                "equal_depth": "Equal depth", "kmeans": "k-means (1D)"}


def save_data_versions(X_train, X_test, y_train, y_test):
    """Write each of the 10 data versions to data/data-v<i>/ (bins learned on training data)."""
    imputer = SimpleImputer(strategy="median").fit(X_train[CONTINUOUS_COLUMNS])
    tr_cont = imputer.transform(X_train[CONTINUOUS_COLUMNS])
    te_cont = imputer.transform(X_test[CONTINUOUS_COLUMNS])
    range_rows = []
    for i, (vid, method, k) in enumerate(DATA_VERSIONS):
        out_dir = DATA_DIR / f"data-v{i}"  # v0 = d0, v1-v3 = d1, v4-v6 = d2, v7-v9 = d3 (3/5/8 bins)
        out_dir.mkdir(parents=True, exist_ok=True)
        tr, te = X_train.copy(), X_test.copy()
        if method is not None:
            disc = Discretizer(method, k).fit(tr_cont)
            tr[CONTINUOUS_COLUMNS] = disc.transform(tr_cont).astype(int)
            te[CONTINUOUS_COLUMNS] = disc.transform(te_cont).astype(int)
            for j, col in enumerate(CONTINUOUS_COLUMNS):
                shares = np.bincount(tr[col], minlength=len(disc.cuts_[j]) + 1) / len(tr)
                for b, (rng, share) in enumerate(zip(disc.bin_ranges(j), shares)):
                    range_rows.append({"version": vid, "method": METHOD_NAMES[method], "n_bins": k,
                                       "attribute": col, "bin": b, "range": rng,
                                       "train_share_pct": round(100 * share, 2),
                                       "bins_obtained": len(disc.cuts_[j]) + 1})
        tr.assign(income=y_train.map({1: ">50K", 0: "<=50K"})).to_csv(out_dir / "train.csv", index=False)
        te.assign(income=y_test.map({1: ">50K", 0: "<=50K"})).to_csv(out_dir / "test.csv", index=False)
    pd.DataFrame(range_rows).to_csv(TABLES_DIR / "RQ2_bin_ranges.csv", index=False)


def main():
    ensure_dirs()
    write_dataset_summary()  # report section 3 (dataset statistics)
    X_train, X_test, y_train, y_test = load_splits()
    save_data_versions(X_train, X_test, y_train, y_test)

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for vid, method, k in DATA_VERSIONS:
        row = {"version": vid, "method": METHOD_NAMES[method], "n_bins": k or "-"}
        for model in ("DT", "k-NN"):
            pipe = make_pipeline(model, None, method, k)  # default hyperparameters
            t0 = time.perf_counter()
            pipe.fit(X_train, y_train)
            row[f"{model}_fit_s"] = time.perf_counter() - t0
            row[f"{model}_train_f1"] = f1(y_train, pipe.predict(X_train))
            row[f"{model}_test_f1"] = f1(y_test, pipe.predict(X_test))
            row[f"{model}_cv_f1"] = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean()
        rows.append(row)
        print(f"{vid:7s} DT train/test={row['DT_train_f1']:.4f}/{row['DT_test_f1']:.4f}  "
              f"kNN train/test={row['k-NN_train_f1']:.4f}/{row['k-NN_test_f1']:.4f}  "
              f"CV DT/kNN={row['DT_cv_f1']:.4f}/{row['k-NN_cv_f1']:.4f}")
    res = pd.DataFrame(rows)
    res["mean_cv_f1"] = res[["DT_cv_f1", "k-NN_cv_f1"]].mean(axis=1)
    res.to_csv(TABLES_DIR / "RQ2_performance.csv", index=False)

    best = res.loc[res["mean_cv_f1"].idxmax()]
    best_method, best_k = next((m, k) for v, m, k in DATA_VERSIONS if v == best["version"])
    selection = {"version": best["version"], "method": best_method, "n_bins": best_k,
                 "criterion": "highest mean 3-fold CV F1 (DT and k-NN) on the training data",
                 "best_version_per_classifier_cv": {
                     m: res.loc[res[f"{m}_cv_f1"].idxmax(), "version"] for m in ("DT", "k-NN")},
                 "best_version_per_classifier_test": {
                     m: res.loc[res[f"{m}_test_f1"].idxmax(), "version"] for m in ("DT", "k-NN")}}
    (TABLES_DIR / "RQ2_selection.json").write_text(json.dumps(selection, indent=2))
    print("Selected for RQ1:", selection)

    # Figure: test F1 vs number of bins, one panel per classifier.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, model in zip(axes, ("DT", "k-NN")):
        d0 = res.loc[res["version"] == "d0", f"{model}_test_f1"].iloc[0]
        ax.axhline(d0, color="black", ls="--", label="d0 original (continuous)")
        for method, marker in (("Equal width", "o"), ("Equal depth", "s"), ("k-means (1D)", "^")):
            sub = res[res["method"] == method]
            ax.plot(sub["n_bins"].astype(int), sub[f"{model}_test_f1"], marker=marker, label=method)
        ax.set_title(f"{model} (default settings)")
        ax.set_xlabel("Number of bins")
        ax.set_xticks([3, 5, 8])
        ax.grid(alpha=.3)
    axes[0].set_ylabel("Test F1-score (>50K)")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle("RQ2: Test F1 by discretization method and number of bins")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "RQ2_test_f1_vs_bins.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
