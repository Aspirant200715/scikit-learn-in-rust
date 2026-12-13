"""Covariance, precision and Gaussian likelihoods. Distances are squared."""
from . import _native
from ._base import _Estimator, _array, _integer


class _Covariance(_Estimator):
    store_precision = True

    def _store(self, model, x):
        self.location_ = model.location()
        self.covariance_ = model.covariance()
        self.precision_ = model.precision() if self.store_precision else None
        return super()._store(model, x)

    def get_precision(self):
        model = self._fitted()
        return model.precision() if self.precision_ is None else self.precision_

    def mahalanobis(self, X):
        """Squared Mahalanobis distances from the training location."""
        return self._fitted().mahalanobis(_array(X))

    def score(self, X, y=None):
        """Mean Gaussian log-likelihood, or -inf for a singular covariance."""
        return self._fitted().score(_array(X))

    def error_norm(self, comp_cov, norm="frobenius", scaling=True, squared=True):
        if norm not in ("frobenius", "spectral"):
            raise NotImplementedError("Expected a Frobenius or spectral norm")
        return self._fitted().error_norm(_array(comp_cov), norm, scaling, squared)


class EmpiricalCovariance(_Covariance):
    """Maximum likelihood covariance. partial_fit merges batch statistics."""
    _params = ("store_precision", "assume_centered")
    _method = "fixed"
    shrinkage = 0.
    block_size = 4096

    def __init__(self, *, store_precision=True, assume_centered=False):
        self.store_precision = store_precision
        self.assume_centered = assume_centered

    def _update(self, X, previous):
        x = _array(X)
        block = _integer(self.block_size, "block_size", 1)
        stats = _native.Moments(x, self.assume_centered, block, previous)
        model = stats.estimate(self._method, self.shrinkage, self.store_precision)
        if self._method != "fixed":
            self.shrinkage_ = model.shrinkage()
        self._stats = stats
        self.n_samples_seen_ = stats.count()
        return self._store(model, x)

    def fit(self, X, y=None):
        return self._update(X, None)

    def partial_fit(self, X, y=None):
        return self._update(X, getattr(self, "_stats", None))


class ShrunkCovariance(EmpiricalCovariance):
    """Move the empirical covariance toward the average variance times I."""
    _params = EmpiricalCovariance._params + ("shrinkage",)

    def __init__(self, *, store_precision=True, assume_centered=False, shrinkage=.1):
        super().__init__(store_precision=store_precision, assume_centered=assume_centered)
        self.shrinkage = shrinkage


class LedoitWolf(EmpiricalCovariance):
    """Estimate shrinkage from centered fourth moments. block_size limits rows."""
    _params = EmpiricalCovariance._params + ("block_size",)
    _method = "lw"

    def __init__(self, *, store_precision=True, assume_centered=False, block_size=1000):
        super().__init__(store_precision=store_precision, assume_centered=assume_centered)
        self.block_size = block_size


class OAS(EmpiricalCovariance):
    """Oracle approximating shrinkage for Gaussian observations."""
    _method = "oas"
