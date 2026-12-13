"""Rust imputers for dense numeric inputs where NaN denotes a missing value."""
import numpy as np

from . import _native
from ._base import _array, _integer, _Transformer


class MissingIndicator(_Transformer):
    """Boolean flags for all columns or just those missing values at fit time."""
    _params = ("features", "error_on_new")

    def __init__(self, *, features="missing-only", error_on_new=True):
        self.features = features
        self.error_on_new = error_on_new

    def fit(self, X, y=None):
        if self.features not in ("all", "missing-only"):
            raise ValueError("features must be 'all' or 'missing-only'")
        x = _array(X)
        model = _native.Indicator(x, self.features == "all", self.error_on_new)
        self.features_ = np.asarray(model.features(), dtype=np.intp)
        return self._store(model, x)


class SimpleImputer(_Transformer):
    """Fill numeric NaNs with training means or medians."""
    _params = ("strategy", "keep_empty_features")

    def __init__(self, *, strategy="mean", keep_empty_features=False):
        self.strategy = strategy
        self.keep_empty_features = keep_empty_features

    def fit(self, X, y=None):
        x = _array(X)
        model = _native.Impute(x, self.strategy, self.keep_empty_features)
        self.statistics_ = np.asarray(model.statistics())
        return self._store(model, x)


class KNNImputer(_Transformer):
    """Impute each feature from neighbors with a known value for that feature."""
    _params = ("n_neighbors", "weights", "keep_empty_features", "add_indicator")

    def __init__(self, *, n_neighbors=5, weights="uniform", keep_empty_features=False,
                 add_indicator=False):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.keep_empty_features = keep_empty_features
        self.add_indicator = add_indicator

    def fit(self, X, y=None):
        x = _array(X)
        k = _integer(self.n_neighbors, "n_neighbors", 1)
        model = _native.NeighborFill(x, k, self.weights, self.keep_empty_features, self.add_indicator)
        self.indicator_ = MissingIndicator(error_on_new=False).fit(x) if self.add_indicator else None
        return self._store(model, x)
