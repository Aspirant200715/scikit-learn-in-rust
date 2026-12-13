"""Graph embeddings using the native Rust eigensolvers."""
from importlib.util import find_spec

from . import _native
from ._base import _Estimator, _features, _integer, _seed, _unpack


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
