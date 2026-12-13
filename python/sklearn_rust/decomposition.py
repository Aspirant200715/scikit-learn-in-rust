"""Linear and kernel projections fitted with Rust spectral solvers."""
import numpy as np

from . import _native
from ._base import _array, _features, _integer, _Transformer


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


class KernelPCA(_Transformer):
    """Centered kernel PCA using a dense eigensolver and optional ridge reconstruction."""
    _params = ("n_components", "kernel", "gamma", "degree", "coef0", "alpha",
               "fit_inverse_transform", "eigen_solver", "remove_zero_eig")

    def __init__(self, n_components=None, *, kernel="linear", gamma=None, degree=3, coef0=1.,
                 alpha=1., fit_inverse_transform=False, eigen_solver="auto", remove_zero_eig=False):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.alpha = alpha
        self.fit_inverse_transform = fit_inverse_transform
        self.eigen_solver = eigen_solver
        self.remove_zero_eig = remove_zero_eig

    def fit(self, X, y=None):
        if self.eigen_solver not in ("auto", "dense"):
            raise ValueError("Supported eigen_solver values: 'auto' and 'dense'")
        x = X.tocsr() if hasattr(X, "tocsr") else _array(X)
        if x.ndim != 2 or min(x.shape) == 0:
            raise ValueError("Expected a nonempty matrix")
        if self.fit_inverse_transform and hasattr(x, "tocsr"):
            raise NotImplementedError("Kernel PCA reconstruction needs dense observations")
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 1)
        gamma = 1. / x.shape[1] if self.gamma is None else self.gamma
        opts = (self.kernel, gamma, _integer(self.degree, "degree", 0), self.coef0)
        model = _native.KernelAxes(_features(x), k, opts, self.remove_zero_eig,
                                   float(self.alpha) if self.fit_inverse_transform else None)
        for name in ("dual_coef_", "X_transformed_fit_"):
            self.__dict__.pop(name, None)
        self.__dict__.update(model.attributes())
        self.gamma_ = gamma
        self.X_fit_ = x.copy()
        return self._store(model, x)

    def fit_transform(self, X, y=None):
        return self.fit(X, y)._model.coordinates()

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def inverse_transform(self, X):
        return self._fitted().inverse(_array(X))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        return np.asarray([f"kernelpca{i}" for i in range(len(self.eigenvalues_))], dtype=object)


class IncrementalPCA(_Projection):
    """Retain a truncated basis across batches. Sparse fit densifies one batch at a time."""
    _params = ("n_components", "whiten", "batch_size")

    def __init__(self, n_components=None, *, whiten=False, batch_size=None):
        self.n_components = n_components
        self.whiten = whiten
        self.batch_size = batch_size

    def _batch(self, X):
        x = np.asarray(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty dense matrix")
        return x

    def _finish(self, model, x):
        self.n_samples_seen_, variance = model.moments()
        self.var_ = np.asarray(variance)
        self.mean_ = np.asarray(model.mean())
        self.noise_variance_ = model.noise()
        self._fit_whiten = self.whiten
        return self._projection(model, x)

    def _start(self, x):
        k = min(x.shape) if self.n_components is None else _integer(self.n_components, "n_components", 1)
        return _native.Axes.incremental(_array(x), k, self.whiten)

    def partial_fit(self, X, y=None):
        x = self._batch(X)
        if not hasattr(self, "_model"):
            model = self._start(x)
        else:
            if self.whiten != self._fit_whiten or (
                self.n_components is not None and self.n_components != self.n_components_
            ):
                raise ValueError("Cannot change whitening or component count between batches")
            model = self._model
            model.update(_array(x))
        return self._finish(model, x)

    def fit(self, X, y=None):
        compressed = hasattr(X, "tocsr")
        x = X.tocsr() if compressed else self._batch(X)
        if x.ndim != 2 or min(x.shape) == 0:
            raise ValueError("Expected a nonempty matrix")
        n, p = x.shape
        size = 5 * p if self.batch_size is None else _integer(self.batch_size, "batch_size", 2)
        minimum = 0 if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if compressed and self.batch_size is None:
            # Target 16 MiB of dense input unless the requested rank requires more.
            size = max(2, minimum, min(size, (2**21) // p))
        if size < minimum:
            raise ValueError("batch_size must be at least n_components")
        start, model = 0, None
        while start < n:
            end = min(start + size, n)
            if n - end < minimum:
                end = n
            batch = x[start:end]
            if compressed:
                batch = batch.toarray()
            if model is None:
                model = self._start(batch)
            else:
                model.update(_array(batch))
            start = end
        self.batch_size_ = size
        return self._finish(model, x)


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
