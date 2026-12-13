"""Linear regression and classification with dense or sparse prediction."""
import warnings

import numpy as np

from . import _native
from ._base import _array, _Classifier, _Estimator, _features, _integer, _Regressor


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


class LogisticRegression(_Classifier, _Estimator):
    """Binary logistic or multinomial softmax regression with an L2 penalty.

    Uses L-BFGS on dense or sparse features. Specify alpha (scikit-learn 1.10)
    or the older inverse strength C. Class weights support None and 'balanced'.
    """
    _params = ("alpha", "C", "fit_intercept", "max_iter", "tol", "class_weight")

    def __init__(self, *, alpha=1.0, C=None, fit_intercept=True, max_iter=100,
                 tol=1e-4, class_weight=None):
        self.alpha = alpha
        self.C = C
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        if self.class_weight not in (None, "balanced"):
            raise ValueError("class_weight must be None or 'balanced'")
        alpha = self.alpha
        if self.C is not None:
            if alpha != 1.0 or not self.C > 0:
                raise ValueError("Specify either alpha or positive C")
            alpha = 1.0 / self.C
        x = _features(X)
        classes, codes = self._labels(y)
        settings = (alpha, self.fit_intercept, _integer(self.max_iter, "max_iter", 1),
                    self.tol, self.class_weight == "balanced")
        weights = None if sample_weight is None else _array(sample_weight)
        model = _native.Logit(x, codes, settings, weights)
        steps, converged, gradient, loss = model.diagnostics()
        if not converged:
            warnings.warn(f"L-BFGS stopped after {steps} steps with gradient norm {gradient:.3g}",
                          RuntimeWarning, stacklevel=2)
        self.classes_ = classes
        self.coef_, self.intercept_ = model.weights(), np.asarray(model.intercept())
        self.n_iter_, self.converged_ = np.array([steps], dtype=np.int32), converged
        self.gradient_norm_, self.loss_ = gradient, loss
        return self._store(model, x)

    def decision_function(self, X):
        scores = self._fitted().scores(_features(X), "decision")
        return scores[:, 0] if scores.shape[1] == 1 else scores

    def predict(self, X):
        codes = self._fitted().predict(_features(X))
        return self.classes_[codes]

    def predict_log_proba(self, X):
        return self._fitted().scores(_features(X), "log")

    def predict_proba(self, X):
        return self._fitted().scores(_features(X), "probability")
