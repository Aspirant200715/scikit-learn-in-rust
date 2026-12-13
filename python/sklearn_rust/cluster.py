"""Euclidean clustering, including weighted dense and CSR centroid updates."""
import numpy as np

from . import _native
from ._base import _array, _Estimator, _features, _integer, _seed, _unpack


class _Centroids(_Estimator):
    _params = ("n_clusters", "init", "max_iter", "random_state", "n_init", "tol")

    def _train(self, X, sample_weight, online):
        x = _features(X)
        weights = None if sample_weight is None else _array(sample_weight)
        if online and hasattr(self, "_model"):
            model = self._model
            model.update(x, weights)
        else:
            runs = None if self.n_init == "auto" else _integer(self.n_init, "n_init", 1)
            initial = (self.init, None) if isinstance(self.init, str) else ("centers", _array(self.init))
            settings = (_integer(self.n_clusters, "n_clusters", 1),
                        _integer(self.max_iter, "max_iter", 1), _seed(self.random_state), runs, self.tol)
            model = _native.Centroids(x, settings, initial, weights, *self._options(online))
        self.cluster_centers_ = model.centers()
        inertia, iterations, steps = model.diagnostics()
        labels = model.labels()
        if labels is not None:
            labels = labels.view(np.intp)
        for name, value in (("inertia_", inertia), ("n_iter_", iterations), ("n_steps_", steps),
                            ("labels_", labels), ("_counts", model.counts())):
            if value is None:
                self.__dict__.pop(name, None)
            else:
                setattr(self, name, value)
        return self._store(model, x)

    def fit(self, X, y=None, sample_weight=None):
        return self._train(X, sample_weight, False)

    def predict(self, X):
        # Keep mixed lists of labels and NumPy argmin results usable as indices.
        return self._fitted().predict(_features(X)).view(np.intp)

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def score(self, X, y=None, sample_weight=None):
        """Negative weighted sum of squared distances to the closest center."""
        w = None if sample_weight is None else _array(sample_weight)
        return self._fitted().score(_features(X), w)

    def fit_predict(self, X, y=None, sample_weight=None):
        self.fit(X, sample_weight=sample_weight)
        return self.labels_ if hasattr(self, "labels_") else self.predict(X)

    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, sample_weight=sample_weight).transform(X)

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        if input_features is not None and len(input_features) != self.n_features_in_:
            raise ValueError("Expected one name per feature")
        prefix = type(self).__name__.lower()
        return np.asarray([f"{prefix}{i}" for i in range(len(self.cluster_centers_))], dtype=object)


class KMeans(_Centroids):
    """Weighted Lloyd iterations with greedy k-means++, random or explicit centers."""
    _params = _Centroids._params + ("algorithm",)

    def __init__(self, n_clusters=8, max_iter=300, random_state=0, *, init="k-means++",
                 n_init="auto", tol=1e-4, algorithm="lloyd"):
        self.n_clusters, self.init, self.max_iter = n_clusters, init, max_iter
        self.random_state, self.n_init, self.tol = random_state, n_init, tol
        self.algorithm = algorithm

    def _options(self, online):
        if self.algorithm != "lloyd":
            raise ValueError("Expected algorithm='lloyd'")
        return None, None


class BisectingKMeans(KMeans):
    """Split one group at a time. Predict along the fitted binary tree."""
    _params = KMeans._params + ("bisecting_strategy",)

    def __init__(self, n_clusters=8, *, init="random", n_init=1, random_state=None,
                 max_iter=300, tol=1e-4, algorithm="lloyd", bisecting_strategy="biggest_inertia"):
        super().__init__(n_clusters, max_iter, random_state, init=init, n_init=n_init,
                         tol=tol, algorithm=algorithm)
        self.bisecting_strategy = bisecting_strategy

    def _options(self, online):
        super()._options(online)
        if self.bisecting_strategy not in ("biggest_inertia", "largest_cluster"):
            raise ValueError("Expected 'biggest_inertia' or 'largest_cluster'")
        return None, self.bisecting_strategy


class MiniBatchKMeans(_Centroids):
    """Draw weighted batches in fit, or process one supplied batch per partial_fit."""
    _params = _Centroids._params + ("batch_size", "compute_labels", "max_no_improvement",
                                    "init_size", "reassignment_ratio")

    def __init__(self, n_clusters=8, *, init="k-means++", max_iter=100, batch_size=1024,
                 compute_labels=True, random_state=None, tol=0., max_no_improvement=10,
                 init_size=None, n_init="auto", reassignment_ratio=.01):
        self.n_clusters, self.init, self.max_iter = n_clusters, init, max_iter
        self.random_state, self.n_init, self.tol = random_state, n_init, tol
        self.batch_size, self.compute_labels = batch_size, compute_labels
        self.init_size, self.max_no_improvement = init_size, max_no_improvement
        self.reassignment_ratio = reassignment_ratio

    def _options(self, online):
        size = None if self.init_size is None else _integer(self.init_size, "init_size", 1)
        limit = self.max_no_improvement
        if limit is not None:
            limit = _integer(limit, "max_no_improvement", 0)
        return (_integer(self.batch_size, "batch_size", 1), size, limit,
                self.reassignment_ratio, self.compute_labels, online), None

    def partial_fit(self, X, y=None, sample_weight=None):
        return self._train(X, sample_weight, True)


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


def estimate_bandwidth(X, *, quantile=.3, n_samples=None, random_state=0):
    """Mean distance to the selected neighbor, including each row itself."""
    n = None if n_samples is None else _integer(n_samples, "n_samples", 1)
    return _native.estimate_bandwidth(_array(X), quantile, n, _seed(random_state))


def get_bin_seeds(X, bin_size, min_bin_freq=1):
    return _native.bin_seeds(_array(X), bin_size, _integer(min_bin_freq, "min_bin_freq", 1))


class MeanShift(_Estimator):
    """Find density peaks by repeatedly averaging points in a ball."""
    _params = ("bandwidth", "seeds", "bin_seeding", "min_bin_freq", "cluster_all", "max_iter")

    def __init__(self, *, bandwidth=None, seeds=None, bin_seeding=False,
                 min_bin_freq=1, cluster_all=True, max_iter=300):
        self.bandwidth, self.seeds = bandwidth, seeds
        self.bin_seeding, self.min_bin_freq = bin_seeding, min_bin_freq
        self.cluster_all, self.max_iter = cluster_all, max_iter

    def fit(self, X, y=None):
        x = _array(X)
        seeds = None if self.seeds is None else _array(self.seeds)
        settings = (self.bandwidth, self.bin_seeding, _integer(self.min_bin_freq, "min_bin_freq", 1),
                    self.cluster_all, _integer(self.max_iter, "max_iter", 0))
        model = _native.Modes(x, seeds, settings)
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def predict(self, X):
        return self._fitted().predict(_array(X)).view(np.intp)


class AffinityPropagation(_Estimator):
    """Exchange damped messages over the full graph to choose exemplar rows."""
    _params = ("damping", "max_iter", "convergence_iter", "preference", "affinity", "random_state")

    def __init__(self, *, damping=.5, max_iter=200, convergence_iter=15, preference=None,
                 affinity="euclidean", random_state=None):
        self.damping, self.max_iter, self.convergence_iter = damping, max_iter, convergence_iter
        self.preference, self.affinity, self.random_state = preference, affinity, random_state

    def fit(self, X, y=None):
        if self.affinity not in ("euclidean", "precomputed"):
            raise ValueError("Expected 'euclidean' or 'precomputed' affinity")
        x = _features(X)
        settings = (self.damping, _integer(self.max_iter, "max_iter", 1),
                    _integer(self.convergence_iter, "convergence_iter", 1),
                    _seed(self.random_state), self.affinity == "precomputed")
        common = values = None
        if self.preference is not None:
            p = _array(self.preference)
            if p.ndim == 0:
                common = p.item()
            else:
                values = p
        model, attrs = _native.Exemplars.fit(x, settings, common, values)
        attrs["cluster_centers_indices_"] = attrs["cluster_centers_indices_"].view(np.intp)
        if "cluster_centers_" in attrs:
            attrs["cluster_centers_"] = _unpack(attrs["cluster_centers_"])
        elif self.affinity == "euclidean":
            attrs["cluster_centers_"] = X.tocsr()[:0] if hasattr(X, "tocsr") else _array(X)[:0].copy()
        else:
            self.__dict__.pop("cluster_centers_", None)
        self.__dict__.update(attrs)
        return self._store(model, x)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def predict(self, X):
        return self._fitted().predict(_features(X))
