"""Orthogonal projections fitted by the Rust SVD solvers."""
import numpy as np

from . import _native
from ._base import _array, _features, _Transformer


class _Projection(_Transformer):
    def _projection(self, model, x):
        self.components_ = model.components()
        self.singular_values_ = np.asarray(model.singular_values())
        self.explained_variance_ = np.asarray(model.variance())
        self.explained_variance_ratio_ = np.asarray(model.ratio())
        self.n_components_ = len(self.singular_values_)
        return self._store(model, x)

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def inverse_transform(self, X):
        return self._fitted().inverse(_array(X))


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class PCA(_Projection):
    """Centered dense SVD. Select all axes, an integer count, or a variance fraction."""
    _params = ("n_components", "whiten")

    def __init__(self, n_components=None, *, whiten=False):
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, X, y=None):
        if hasattr(X, "tocsr"):
            raise ValueError("PCA fitting requires dense data; use TruncatedSVD for sparse data")
        x = _array(X)
        k = self.n_components
        count = fraction = None
        if isinstance(k, (float, np.floating)):
            fraction = float(k)
        elif k is not None:
            count = _integer(k, "n_components", 1)
        model = _native.Axes.pca(x, count, fraction, self.whiten)
        self.mean_ = np.asarray(model.mean())
        self.noise_variance_ = model.noise()
        self.n_samples_ = len(x)
        return self._projection(model, x)


class TruncatedSVD(_Projection):
    """Uncentered SVD. Dense fitting is exact; n_iter and random_state control CSR fitting."""
    _params = ("n_components", "n_iter", "random_state")

    def __init__(self, n_components=2, *, n_iter=5, random_state=0):
        self.n_components = n_components
        self.n_iter = n_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        x = _features(X)
        model = _native.Axes.svd(x, _integer(self.n_components, "n_components", 1),
                                 _integer(self.n_iter, "n_iter", 0),
                                 _integer(self.random_state, "random_state", 0))
        return self._projection(model, x)
