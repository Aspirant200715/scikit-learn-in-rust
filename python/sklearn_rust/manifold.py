"""Graph embeddings and distance-based maps fitted in Rust."""
from importlib.util import find_spec

from . import _native
from ._base import _Estimator, _array, _features, _integer, _seed, _unpack


def _metric(name, params, p=2):
    if not params:
        return name, p
    if name != "minkowski" or set(params) != {"p"}:
        raise ValueError("Supported metric_params: p for minkowski")
    return name, params["p"]


class ClassicalMDS(_Estimator):
    """Principal coordinates from a double-centered dissimilarity matrix."""
    _params = ("n_components", "metric", "metric_params")

    def __init__(self, n_components=2, *, metric="euclidean", metric_params=None):
        self.n_components, self.metric, self.metric_params = n_components, metric, metric_params

    def _fit(self, X, settings, start):
        x = _features(X)
        k = _integer(self.n_components, "n_components", 1)
        attrs = _native.scale_distances(x, k, _metric(self.metric, self.metric_params), settings, start)
        self.__dict__.update(attrs)
        self.n_features_in_ = x.shape[1]
        return self

    def fit(self, X, y=None):
        return self._fit(X, None, ("classical_mds", None))

    def fit_transform(self, X, y=None):
        return self.fit(X).embedding_


class MDS(ClassicalMDS):
    """Metric or ordinal stress majorization, with optional seeded restarts."""
    _params = ClassicalMDS._params + ("metric_mds", "n_init", "init", "max_iter", "eps",
                                      "random_state", "normalized_stress")

    def __init__(self, n_components=2, *, metric_mds=True, n_init=1, init="classical_mds",
                 max_iter=300, eps=1e-6, random_state=0, metric="euclidean", metric_params=None,
                 normalized_stress="auto"):
        super().__init__(n_components, metric=metric, metric_params=metric_params)
        self.metric_mds, self.n_init, self.init = metric_mds, n_init, init
        self.max_iter, self.eps, self.random_state = max_iter, eps, random_state
        self.normalized_stress = normalized_stress

    def fit(self, X, y=None, init=None):
        normalized = self.normalized_stress
        if normalized != "auto" and not isinstance(normalized, bool):
            raise ValueError("normalized_stress must be 'auto', True or False")
        settings = (self.metric_mds, _integer(self.n_init, "n_init", 1),
                    _integer(self.max_iter, "max_iter", 1), self.eps, _seed(self.random_state),
                    None if normalized == "auto" else normalized)
        return self._fit(X, settings, (self.init, None if init is None else _array(init)))

    def fit_transform(self, X, y=None, init=None):
        return self.fit(X, init=init).embedding_


def smacof(dissimilarities, *, metric=True, n_components=2, init=None, n_init=1,
           max_iter=300, eps=1e-6, random_state=0, return_n_iter=False, normalized_stress="auto"):
    """Optimize a supplied dissimilarity matrix, optionally starting at given coordinates."""
    if init is not None:
        init = _array(init)
        if init.ndim != 2:
            raise ValueError("init must be a two-dimensional coordinate matrix")
        n_components = init.shape[1]
    fit = MDS(n_components, metric_mds=metric, n_init=n_init, init="random",
              max_iter=max_iter, eps=eps, random_state=random_state, metric="precomputed",
              normalized_stress=normalized_stress).fit(dissimilarities, init=init)
    result = (fit.embedding_, fit.stress_)
    return (*result, fit.n_iter_) if return_n_iter else result


class _NeighborhoodMap(_Estimator):
    def fit(self, X, y=None):
        x = _features(X)
        model = self._train(x, _integer(self.n_components, "n_components", 1))
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def fit_transform(self, X, y=None):
        return self.fit(X).embedding_

    def transform(self, X):
        return self._fitted().transform(_features(X))


class Isomap(_NeighborhoodMap):
    """Principal coordinates of shortest paths on a neighbor graph."""
    _params = ("n_neighbors", "radius", "n_components", "metric", "p", "metric_params")

    def __init__(self, *, n_neighbors=5, radius=None, n_components=2, metric="minkowski",
                 p=2, metric_params=None):
        self.n_neighbors, self.radius, self.n_components = n_neighbors, radius, n_components
        self.metric, self.p, self.metric_params = metric, p, metric_params

    def _train(self, x, k):
        neighbors = None if self.n_neighbors is None else _integer(self.n_neighbors, "n_neighbors", 1)
        return _native.NeighborhoodMap.isomap(x, k, _metric(self.metric, self.metric_params, self.p),
                                               (neighbors, self.radius))

    def reconstruction_error(self):
        self._fitted()
        return self._error


class LocallyLinearEmbedding(_NeighborhoodMap):
    """Local affine reconstructions with a dense alignment eigensolver."""
    _params = ("n_neighbors", "n_components", "reg", "method", "hessian_tol", "modified_tol")

    def __init__(self, *, n_neighbors=5, n_components=2, reg=1e-3, method="standard",
                 hessian_tol=1e-4, modified_tol=1e-12):
        self.n_neighbors, self.n_components, self.reg = n_neighbors, n_components, reg
        self.method, self.hessian_tol, self.modified_tol = method, hessian_tol, modified_tol

    def _train(self, x, k):
        return _native.NeighborhoodMap.lle(x, k, _integer(self.n_neighbors, "n_neighbors", 1),
                                            self.method, (self.reg, self.hessian_tol, self.modified_tol))


def _spectral(x, options, neighbors, dimensions, seed, cluster=None):
    if neighbors is not None:
        neighbors = _integer(neighbors, "n_neighbors", 1)
    settings = (_integer(dimensions, "n_components", 1), _seed(seed), find_spec("scipy") is not None)
    attrs = _native.spectral_fit(x, options, neighbors, settings, cluster)
    attrs["affinity_matrix_"] = _unpack(attrs["affinity_matrix_"])
    return attrs


class SpectralEmbedding(_Estimator):
    """Laplacian eigenmaps, omitting the graph's first eigenvector."""
    _params = ("n_components", "affinity", "gamma", "random_state", "n_neighbors")

    def __init__(self, n_components=2, *, affinity="nearest_neighbors", gamma=None,
                 random_state=0, n_neighbors=None):
        self.n_components, self.affinity, self.gamma = n_components, affinity, gamma
        self.random_state, self.n_neighbors = random_state, n_neighbors

    def fit(self, X, y=None):
        x = _features(X)
        options = (self.affinity, self.gamma, 3, 1.)
        attrs = _spectral(x, options, self.n_neighbors, self.n_components, self.random_state)
        self.__dict__.pop("gamma_", None)
        self.__dict__.pop("n_neighbors_", None)
        if self.affinity == "rbf":
            self.gamma_ = self.gamma if self.gamma is not None else 1 / x.shape[1]
        elif self.affinity == "nearest_neighbors":
            self.n_neighbors_ = self.n_neighbors or max(1, x.shape[0] // 10)
        self.__dict__.update(attrs)
        self.n_features_in_ = x.shape[1]
        return self

    def fit_transform(self, X, y=None):
        return self.fit(X).embedding_
