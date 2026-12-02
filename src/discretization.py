"""Our own implementations of the three discretization methods (no KBinsDiscretizer).

All methods learn cut points from the data passed to `fit` (training data only) and map a value
to a bin index 0..k-1 with `np.searchsorted(cuts, x, side="left")`, so a value exactly on a cut
point goes to the lower bin (bins are right-closed: (c_{i-1}, c_i]).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

METHODS = ("equal_width", "equal_depth", "kmeans")


def equal_width_cuts(x: np.ndarray, k: int) -> np.ndarray:
    """Split [min, max] into k intervals of equal length."""
    lo, hi = float(np.min(x)), float(np.max(x))
    return np.array([lo + i * (hi - lo) / k for i in range(1, k)])


def equal_depth_cuts(x: np.ndarray, k: int) -> np.ndarray:
    """Cuts at the i/k quantiles so each bin holds ~1/k of the rows.

    Repeated cut points (heavily tied columns such as capital-gain) are merged, so such columns
    can end up with fewer than k bins. A cut equal to the max would create an empty top bin, so
    it is dropped as well.
    """
    cuts = np.quantile(x, [i / k for i in range(1, k)])
    cuts = np.unique(cuts)
    return cuts[cuts < np.max(x)]


def kmeans_1d_cuts(x: np.ndarray, k: int, max_iter: int = 300, tol: float = 1e-9) -> np.ndarray:
    """1-D k-means (Lloyd's algorithm); cuts are midpoints between neighbouring centers.

    Centers start at evenly spaced quantiles of the *distinct* values, so the result is
    deterministic (no random seed). Works on (value, count) pairs for speed.
    """
    values, counts = np.unique(x, return_counts=True)
    k_eff = min(k, len(values))
    centers = np.quantile(values, (np.arange(k_eff) + 0.5) / k_eff)
    for _ in range(max_iter):
        mids = (centers[:-1] + centers[1:]) / 2
        labels = np.searchsorted(mids, values, side="left")
        new_centers = centers.copy()
        for j in range(k_eff):
            m = labels == j
            if m.any():  # an empty cluster keeps its previous center
                new_centers[j] = np.average(values[m], weights=counts[m])
        new_centers = np.sort(new_centers)
        if np.max(np.abs(new_centers - centers)) <= tol:
            centers = new_centers
            break
        centers = new_centers
    return np.unique((centers[:-1] + centers[1:]) / 2)


CUT_FUNCTIONS = {
    "equal_width": equal_width_cuts,
    "equal_depth": equal_depth_cuts,
    "kmeans": kmeans_1d_cuts,
}


def apply_cuts(x: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    return np.searchsorted(cuts, x, side="left")


class Discretizer(BaseEstimator, TransformerMixin):
    """sklearn-compatible transformer so discretization is fitted inside each training fold.

    Output is the ordinal bin index (0..k-1) of each column.
    """

    def __init__(self, method: str = "equal_width", n_bins: int = 3):
        self.method = method
        self.n_bins = n_bins

    def fit(self, X, y=None):
        if self.method not in CUT_FUNCTIONS:
            raise ValueError(f"Unknown method {self.method!r}; choose from {METHODS}")
        X = np.asarray(X, dtype=float)
        self.cuts_ = [CUT_FUNCTIONS[self.method](X[:, j], self.n_bins) for j in range(X.shape[1])]
        self.mins_ = X.min(axis=0)
        self.maxs_ = X.max(axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([apply_cuts(X[:, j], c) for j, c in enumerate(self.cuts_)]).astype(float)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)

    def bin_ranges(self, j: int) -> list[str]:
        """Human-readable intervals for column j (learned min/max as outer edges)."""
        edges = [self.mins_[j], *self.cuts_[j], self.maxs_[j]]
        out = []
        for i in range(len(edges) - 1):
            left = "[" if i == 0 else "("
            out.append(f"{left}{_fmt(edges[i])}, {_fmt(edges[i + 1])}]")
        return out


def _fmt(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    return f"{v:.1f}".rstrip("0").rstrip(".") if v != int(v) else f"{int(v)}"
