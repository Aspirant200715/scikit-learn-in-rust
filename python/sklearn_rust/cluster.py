"""Euclidean clustering with dense feature matrices."""
import numpy as np

from . import _native
from ._base import _array, _Estimator, _integer


class KMeans(_Estimator):
    """A single seeded k-means++ initialization with Euclidean distances."""
    _params = ("n_clusters", "max_iter", "random_state")

    def __init__(self, n_clusters=8, max_iter=300, random_state=0):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        x = _array(X)
        model = _native.Centroids(x, self.n_clusters, self.max_iter, self.random_state)
        self.labels_ = model.labels()
        self.cluster_centers_ = model.centers()
        self.inertia_ = model.inertia()
        self.n_iter_ = model.iterations()
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_array(X))

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class DBSCAN(_Estimator):
    """Cluster dense rows within eps, including the point itself. Noise has label -1."""
    _params = ("eps", "min_samples")

    def __init__(self, eps=0.5, *, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X, y=None, sample_weight=None):
        x = _array(X)
        weights = None if sample_weight is None else _array(sample_weight)
        minimum = _integer(self.min_samples, "min_samples", 1)
        labels, core, centers, count = _native.dbscan(x, self.eps, minimum, weights)
        self.labels_, self.components_, self.n_clusters_ = labels, centers, count
        self.core_sample_indices_ = core.astype(np.intp, copy=False)
        self.n_features_in_ = x.shape[1]
        return self

    def fit_predict(self, X, y=None, sample_weight=None):
        return self.fit(X, sample_weight=sample_weight).labels_
