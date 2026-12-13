"""Linear and kernel projections fitted with Rust spectral solvers."""
import warnings

import numpy as np

from . import _native
from ._base import _array, _features, _integer, _seed, _Transformer


class _Latent(_Transformer):
    def _training_data(self, X):
        if hasattr(X, "tocsr"):
            raise ValueError("Latent model fitting requires dense observations")
        x = _array(X)
        if x.ndim != 2 or not x.size:
            raise ValueError("Expected a nonempty matrix")
        return x

    def _finish(self, model, x):
        attrs = model.attributes()
        if not attrs["converged_"]:
            warnings.warn(f"{type(self).__name__} did not converge", RuntimeWarning)
        for name in ("mean_", "whitening_"):
            self.__dict__.pop(name, None)
        self.__dict__.update(attrs)
        return self._store(model, x)

    def transform(self, X):
        return self._fitted().transform(_features(X))

    def inverse_transform(self, X):
        return self._fitted().inverse(_array(X))

    def get_feature_names_out(self, input_features=None):
        self._fitted()
        prefix = type(self).__name__.lower()
        return np.array([f"{prefix}{i}" for i in range(len(self.components_))], dtype=object)


class FastICA(_Latent):
    """Separate independent sources by symmetric or deflationary fixed-point updates."""
    _params = ("n_components", "algorithm", "whiten", "fun", "fun_args", "max_iter",
               "tol", "w_init", "whiten_solver", "random_state")

    def __init__(self, n_components=None, *, algorithm="parallel", whiten="unit-variance",
                 fun="logcosh", fun_args=None, max_iter=200, tol=1e-4, w_init=None,
                 whiten_solver="svd", random_state=None):
        self.n_components, self.algorithm, self.whiten = n_components, algorithm, whiten
        self.fun, self.fun_args = fun, fun_args
        self.max_iter, self.tol, self.w_init = max_iter, tol, w_init
        self.whiten_solver, self.random_state = whiten_solver, random_state

    def fit(self, X, y=None):
        x = self._training_data(X)
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 1)
        if self.whiten is False:
            k = None
        elif self.whiten not in ("unit-variance", "arbitrary-variance"):
            raise ValueError("Expected whiten='unit-variance', 'arbitrary-variance' or False")
        args = {} if self.fun_args is None else self.fun_args
        if not isinstance(args, dict) or set(args) - {"alpha"} or not 1 <= args.get("alpha", 1.) <= 2:
            raise ValueError("Expected fun_args with alpha in [1, 2]")
        if self.fun not in ("logcosh", "exp", "cube"):
            raise ValueError("Expected logcosh, exp or cube")
        init = None if self.w_init is None else _array(self.w_init)
        settings = (k, _integer(self.max_iter, "max_iter", 1), self.tol, _seed(self.random_state))
        opts = (self.algorithm, self.whiten or None, self.fun, args.get("alpha", 1.), self.whiten_solver)
        return self._finish(_native.Latent.ica(x, settings, opts, init), x)


class FactorAnalysis(_Latent):
    """Gaussian latent variables, feature-specific noise and optional orthogonal rotation."""
    _params = ("n_components", "tol", "max_iter", "noise_variance_init", "svd_method",
               "iterated_power", "rotation", "random_state")

    def __init__(self, n_components=None, *, tol=1e-2, max_iter=1000, noise_variance_init=None,
                 svd_method="randomized", iterated_power=3, rotation=None, random_state=0):
        self.n_components, self.tol, self.max_iter = n_components, tol, max_iter
        self.noise_variance_init, self.svd_method = noise_variance_init, svd_method
        self.iterated_power, self.rotation, self.random_state = iterated_power, rotation, random_state

    def fit(self, X, y=None):
        x = self._training_data(X)
        k = None if self.n_components is None else _integer(self.n_components, "n_components", 0)
        noise = None if self.noise_variance_init is None else _array(self.noise_variance_init)
        settings = (k, _integer(self.max_iter, "max_iter", 1), self.tol, _seed(self.random_state))
        opts = (self.svd_method, _integer(self.iterated_power, "iterated_power", 0), self.rotation)
        return self._finish(_native.Latent.factor(x, settings, opts, noise), x)

    def get_covariance(self):
        return self._fitted().covariance(False)

    def get_precision(self):
        return self._fitted().covariance(True)

    def score_samples(self, X):
        return self._fitted().score_samples(_array(X))

    def score(self, X, y=None):
        return float(self.score_samples(X).mean())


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
