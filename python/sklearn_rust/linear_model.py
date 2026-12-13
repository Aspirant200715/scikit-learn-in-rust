"""Single-output regression with dense or sparse prediction."""
import warnings

import numpy as np

from . import _native
from ._base import _array, _Estimator, _features, _integer, _Regressor


class _Linear(_Regressor, _Estimator):
    def _linear(self, model, x):
        weights, self.intercept_ = model.parameters()
        self.coef_ = np.asarray(weights)
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_features(X))


class LinearRegression(_Linear):
    """Single-output least squares with intercept."""

    def fit(self, X, y):
        x = _array(X)
        return self._linear(_native.Linear(x, _array(y)), x)


class Ridge(LinearRegression):
    """Positive-alpha streaming ridge. Batch alpha=0 uses least squares."""
    _params = ("alpha",)

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        if self.alpha == 0:
            super().fit(X, y)
            self._stats = None
            return self
        x = _array(X)
        stats = _native.NormalEquations(x, _array(y))
        self._linear(stats.solve(self.alpha), x)
        self._stats = stats
        return self

    def partial_fit(self, X, y):
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Streaming ridge requires positive finite alpha")
        if not hasattr(self, "_model"):
            return self.fit(X, y)
        if self._stats is None:
            raise ValueError("Refit with positive alpha before partial_fit")
        x = _array(X)
        self._stats.update(x, _array(y))
        return self._linear(self._stats.solve(self.alpha), x)


class ElasticNet(_Linear):
    """Cyclic coordinate descent for positive alpha and a mix of L1 and L2 penalties."""
    _params = ("alpha", "l1_ratio", "fit_intercept", "max_iter", "tol", "positive")

    def __init__(self, alpha=1.0, *, l1_ratio=0.5, fit_intercept=True, max_iter=1000,
                 tol=1e-4, positive=False):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.positive = positive

    def fit(self, X, y):
        x = _features(X)
        settings = (self.alpha, self.l1_ratio, self.fit_intercept,
                    _integer(self.max_iter, "max_iter", 1), self.tol, self.positive)
        model, steps, gap, converged = _native.Linear.coordinate(x, _array(y), settings)
        if not converged:
            warnings.warn(f"Coordinate descent reached max_iter with dual gap {gap:.3g}",
                          RuntimeWarning, stacklevel=2)
        self.n_iter_, self.dual_gap_, self.converged_ = steps, gap, converged
        return self._linear(model, x)


class Lasso(ElasticNet):
    """Cyclic L1-penalized regression with dense or compressed sparse inputs."""
    _params = ("alpha", "fit_intercept", "max_iter", "tol", "positive")

    def __init__(self, alpha=1.0, *, fit_intercept=True, max_iter=1000, tol=1e-4, positive=False):
        super().__init__(alpha, l1_ratio=1.0, fit_intercept=fit_intercept,
                         max_iter=max_iter, tol=tol, positive=positive)
