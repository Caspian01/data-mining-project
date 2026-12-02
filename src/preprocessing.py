"""Loading, cleaning and splitting the class-provided Adult dataset.

Follows the preprocessing documented in Deliverable 1:
  1. drop exact duplicate rows (before splitting, so no person is in both train and test);
  2. hold out a stratified 15% test set (seed 42) that is never used for fitting anything;
  3. missing workclass / occupation / native-country -> their own "Unknown" category;
  4. other scattered missing values -> median (numeric) / mode (categorical), learned on the
     training data only (done inside the model pipelines, see models.py);
  5. drop `education` (1:1 with `education-num`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "adult.data.txt"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.15
TARGET = "income"
POSITIVE_LABEL = ">50K"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income",
]
# Continuous attributes that get discretized. education-num is an ordinal code, so it is left as is.
CONTINUOUS_COLUMNS = ["age", "fnlwgt", "capital-gain", "capital-loss", "hours-per-week"]
ORDINAL_COLUMNS = ["education-num"]
CATEGORICAL_COLUMNS = [
    "workclass", "marital-status", "occupation", "relationship", "race", "sex", "native-country",
]
UNKNOWN_CATEGORY_COLUMNS = ["workclass", "occupation", "native-country"]
FEATURE_COLUMNS = CONTINUOUS_COLUMNS + ORDINAL_COLUMNS + CATEGORICAL_COLUMNS


def ensure_dirs() -> None:
    for d in (TABLES_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_raw(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw file; '?' marks a missing value."""
    df = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True,
                     na_values=["?"], skip_blank_lines=True)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    df["income"] = df["income"].str.replace(r"\.$", "", regex=True)
    return df.dropna(how="all").reset_index(drop=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Steps that need no statistics from the data (safe to run before splitting)."""
    df = df.drop_duplicates().reset_index(drop=True)
    for col in UNKNOWN_CATEGORY_COLUMNS:
        df[col] = df[col].fillna("Unknown")
    return df.drop(columns=["education"])


def load_splits(path: Path = RAW_DATA_PATH):
    """Return (X_train, X_test, y_train, y_test). y is 1 for '>50K', 0 for '<=50K'.

    "Train" here is the 85% development portion ("the rest" in Deliverable 1).
    Remaining NaNs (a handful of scattered cells) are imputed inside each pipeline.
    """
    df = clean(load_raw(path))
    y = (df[TARGET] == POSITIVE_LABEL).astype(int)
    X = df[FEATURE_COLUMNS]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    return (X_train.reset_index(drop=True), X_test.reset_index(drop=True),
            y_train.reset_index(drop=True), y_test.reset_index(drop=True))


def audit_counts(path: Path = RAW_DATA_PATH) -> dict:
    """Counts used to check that we reproduce Deliverable 1's audit."""
    raw = load_raw(path)
    X_train, X_test, y_train, y_test = load_splits(path)
    return {
        "raw_rows": len(raw),
        "raw_columns": raw.shape[1],
        "exact_duplicates": int(raw.duplicated().sum()),
        "rows_with_missing": int(raw.isna().any(axis=1).sum()),
        "rows_after_dedup": len(X_train) + len(X_test),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_positive_rate": float(np.mean(y_train)),
        "test_positive_rate": float(np.mean(y_test)),
    }


def write_dataset_summary() -> None:
    """Report section 3: instance counts, class balance and per-feature stats (train vs test)."""
    ensure_dirs()
    X_train, X_test, y_train, y_test = load_splits()
    audit = audit_counts()

    num_rows = []
    for col in CONTINUOUS_COLUMNS + ORDINAL_COLUMNS:
        for split, X in (("train", X_train), ("test", X_test)):
            s = X[col]
            num_rows.append({"attribute": col, "split": split, "mean": s.mean(), "std": s.std(),
                             "min": s.min(), "median": s.median(), "max": s.max(),
                             "pct_zero": 100 * (s == 0).mean(), "missing": int(s.isna().sum())})
    pd.DataFrame(num_rows).to_csv(TABLES_DIR / "dataset_numeric_stats.csv", index=False)

    cat_rows = []
    for col in CATEGORICAL_COLUMNS:
        for split, X in (("train", X_train), ("test", X_test)):
            s = X[col]
            vc = s.value_counts(normalize=True)
            cat_rows.append({"attribute": col, "split": split, "n_categories": s.nunique(),
                             "top_category": vc.index[0], "top_share_pct": 100 * vc.iloc[0],
                             "unknown_pct": 100 * (s == "Unknown").mean(),
                             "missing": int(s.isna().sum())})
    pd.DataFrame(cat_rows).to_csv(TABLES_DIR / "dataset_categorical_stats.csv", index=False)

    # Categories that exist in only one of the two splits.
    only = {col: {"train_only": sorted(set(X_train[col].dropna()) - set(X_test[col].dropna())),
                  "test_only": sorted(set(X_test[col].dropna()) - set(X_train[col].dropna()))}
            for col in CATEGORICAL_COLUMNS}
    audit.update({
        "train_positive": int(y_train.sum()), "train_negative": int((1 - y_train).sum()),
        "test_positive": int(y_test.sum()), "test_negative": int((1 - y_test).sum()),
        "n_features_model_input": len(CONTINUOUS_COLUMNS + ORDINAL_COLUMNS + CATEGORICAL_COLUMNS),
        "categories_in_one_split_only": only,
    })
    (TABLES_DIR / "dataset_summary.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
