"""Pipelines, classifiers, baselines and hyperparameter grids.

Every pipeline does all preprocessing (imputation, discretization, scaling, one-hot encoding)
inside sklearn, so it is re-fitted on the training part of every split/fold and never sees
validation or test rows (no leakage).
"""
from __future__ import annotations

from itertools import product

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .discretization import Discretizer
from .preprocessing import (CATEGORICAL_COLUMNS, CONTINUOUS_COLUMNS, ORDINAL_COLUMNS,
                            RANDOM_STATE)

# The 10 data versions for RQ2: d0 = original continuous, d1-d3 x bins {3, 5, 8}.
BIN_COUNTS = [3, 5, 8]
DISCRETIZATION_LABELS = {"equal_width": "d1", "equal_depth": "d2", "kmeans": "d3"}
DATA_VERSIONS = [("d0", None, None)] + [
    (f"{DISCRETIZATION_LABELS[m]}-{k}", m, k)
    for m in ("equal_width", "equal_depth", "kmeans") for k in BIN_COUNTS
]

# Hyperparameter grids from Deliverable 1 (27 + 18 + 27 = 72 combinations).
PARAM_GRIDS = {
    "DT": {
        "max_depth": [4, 8, 16],
        "min_samples_leaf": [1, 20, 100],
        "max_features": [None, "sqrt", 0.5],
    },
    "k-NN": {
        "n_neighbors": [5, 15, 45],
        "metric": ["euclidean", "manhattan", "cosine"],
        "weights": ["uniform", "distance"],
    },
    "RF": {
        "n_estimators": [50, 100, 200],
        "max_depth": [10, 20, None],
        "max_features": ["sqrt", "log2", 0.3],
    },
}


def param_combinations(model: str) -> list[dict]:
    grid = PARAM_GRIDS[model]
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]


def make_preprocessor(method: str | None = None, n_bins: int | None = None) -> ColumnTransformer:
    """Continuous columns: impute -> (optional) discretize to ordinal bin index -> standardize.

    Standardizing matters only for k-NN (trees are scale-invariant) but is applied to every model
    so all classifiers see the same feature matrix.
    """
    cont_steps = [("impute", SimpleImputer(strategy="median"))]
    if method is not None:
        cont_steps.append(("discretize", Discretizer(method=method, n_bins=n_bins)))
    cont_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("cont", Pipeline(cont_steps), CONTINUOUS_COLUMNS),
        ("ord", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), ORDINAL_COLUMNS),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         CATEGORICAL_COLUMNS),
    ])


def make_classifier(model: str, params: dict | None = None):
    params = dict(params or {})
    if model == "DT":
        return DecisionTreeClassifier(random_state=RANDOM_STATE, **params)
    if model == "k-NN":
        return KNeighborsClassifier(n_jobs=-1, **params)
    if model == "RF":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)
    if model == "Majority":
        return DummyClassifier(strategy="most_frequent")
    if model == "Random":
        return DummyClassifier(strategy="uniform", random_state=RANDOM_STATE)
    raise ValueError(model)


def make_pipeline(model: str, params: dict | None = None,
                  method: str | None = None, n_bins: int | None = None) -> Pipeline:
    return Pipeline([("prep", make_preprocessor(method, n_bins)),
                     ("clf", make_classifier(model, params))])
