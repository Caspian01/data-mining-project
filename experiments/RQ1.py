"""RQ1 - Model selection (owner: Chris Lantigua).

Compares holdout (one 80/20 split), repeated holdout (3 seeds) and 3-fold CV for DT, k-NN and
RF over the 72 hyperparameter combinations from Deliverable 1, using the data version chosen in
RQ2. For every combination we record training, validation and test F1 (means over the 3 runs for
repeated holdout and CV). Each strategy selects the combination with the best (mean) validation
F1; we also report what would be chosen by the holdout *training* F1.

Requires results/tables/RQ2_selection.json (run experiments/RQ2.py first).
Run from the project root:  python experiments/RQ1.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.evaluation import evaluate_split, strategy_splits
from src.models import PARAM_GRIDS, make_pipeline, param_combinations
from src.preprocessing import TABLES_DIR, ensure_dirs, load_splits

STRATEGIES = ("holdout", "repeated_holdout", "cv3")
PREFIX = {"DT": "DT", "k-NN": "KNN", "RF": "RF"}


def _fmt_param(v):
    """Undo pandas' NaN/float upcasting: NaN -> 'None', 20.0 -> 20; numpy scalars -> Python types."""
    if hasattr(v, "item"):
        v = v.item()
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def main():
    ensure_dirs()
    sel = json.loads((TABLES_DIR / "RQ2_selection.json").read_text())
    method, n_bins = sel["method"], sel["n_bins"]
    print(f"Using data version {sel['version']} (method={method}, bins={n_bins})")
    X_train, X_test, y_train, y_test = load_splits()
    splits = list(strategy_splits(X_train, y_train))

    summary = {"data_version": sel["version"], "models": {}}
    for model in ("DT", "k-NN", "RF"):
        t0 = time.perf_counter()
        long_rows = []
        for cid, params in enumerate(param_combinations(model), start=1):
            pipe = make_pipeline(model, params, method, n_bins)
            for strategy, split_no, tr, va in splits:
                scores = evaluate_split(pipe, X_train, y_train, X_test, y_test, tr, va)
                long_rows.append({"model": model, "combo_id": f"{PREFIX[model]}-{cid:02d}",
                                  **params, "strategy": strategy, "split": split_no, **scores})
        long = pd.DataFrame(long_rows)
        long.to_csv(TABLES_DIR / f"RQ1_{PREFIX[model]}_per_split.csv", index=False)

        # Wide table: one row per combination, mean train/val/test F1 per strategy.
        hp = list(PARAM_GRIDS[model])
        agg = long.groupby(["combo_id", "strategy"])[["train_f1", "val_f1", "test_f1"]].mean().unstack("strategy")
        agg.columns = [f"{s}_{m}" for m, s in agg.columns]
        params_df = long.drop_duplicates("combo_id").set_index("combo_id")[hp]
        wide = params_df.join(agg)[hp + [f"{s}_{m}" for s in STRATEGIES for m in ("train_f1", "val_f1", "test_f1")]]
        wide = wide.reset_index()
        wide[hp] = wide[hp].apply(lambda col: col.map(_fmt_param))
        wide.to_csv(TABLES_DIR / f"RQ1_{PREFIX[model]}_results.csv", index=False)

        chosen = {}
        for s in STRATEGIES:
            r = wide.loc[wide[f"{s}_val_f1"].idxmax()]
            chosen[s] = {"combo_id": r["combo_id"], "params": {h: _fmt_param(r[h]) for h in hp},
                         "val_f1": r[f"{s}_val_f1"], "test_f1": r[f"{s}_test_f1"]}
        r = wide.loc[wide["holdout_train_f1"].idxmax()]
        chosen["holdout_train_score"] = {"combo_id": r["combo_id"], "params": {h: _fmt_param(r[h]) for h in hp},
                                         "train_f1": r["holdout_train_f1"],
                                         "val_f1": r["holdout_val_f1"], "test_f1": r["holdout_test_f1"],
                                         "n_tied_at_max_train_f1": int((wide["holdout_train_f1"] == r["holdout_train_f1"]).sum())}
        summary["models"][model] = chosen
        print(f"{model}: {len(wide)} combos, {len(long)} fits in {time.perf_counter() - t0:.0f}s")
        for s, c in chosen.items():
            print(f"   {s:20s} -> {c['combo_id']} {c['params']}")

    (TABLES_DIR / "RQ1_selection.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
