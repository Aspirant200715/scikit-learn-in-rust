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


class _Bayesian(_Regressor, _Estimator):
    _params = ("max_iter", "tol", "alpha_1", "alpha_2", "lambda_1", "lambda_2",
               "compute_score", "fit_intercept")

    def __init__(self, max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2,
                 compute_score, fit_intercept):
        self.max_iter, self.tol = max_iter, tol
        self.alpha_1, self.alpha_2 = alpha_1, alpha_2
        self.lambda_1, self.lambda_2 = lambda_1, lambda_2
        self.compute_score, self.fit_intercept = compute_score, fit_intercept

    def _fit(self, X, y, init, weights=None):
        x = _array(X)
        settings = (_integer(self.max_iter, "max_iter", 1), self.tol, self.fit_intercept, self.compute_score)
        priors = (self.alpha_1, self.alpha_2, self.lambda_1, self.lambda_2)
        w = None if weights is None else _array(weights)
        model = _native.Posterior(x, _array(y), settings, priors, init, w)
        coef, self.intercept_, offset = model.parameters()
        self.coef_, self.X_offset_ = np.asarray(coef), np.asarray(offset)
        self.X_scale_ = np.ones(x.shape[1])
        self.alpha_, penalty, self.n_iter_, scores = model.diagnostics()
        self.lambda_ = penalty[0] if init[2] is None else np.asarray(penalty)
        self.scores_ = np.asarray(scores)
        return self._store(model, x)

    @property
    def sigma_(self):
        """Materialize the active covariance only when requested."""
        if not hasattr(self, "_model"):
            raise AttributeError("Call fit before reading sigma_")
        return self._model.covariance()

    def predict(self, X, return_std=False):
        mean, std = self._fitted().predict(_array(X), return_std)
        return (mean, std) if return_std else mean


class BayesianRidge(_Bayesian):
    """Learn one regularizer and estimate observation and coefficient uncertainty."""
    _params = _Bayesian._params + ("alpha_init", "lambda_init")

    def __init__(self, *, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6,
                 lambda_1=1e-6, lambda_2=1e-6, alpha_init=None, lambda_init=None,
                 compute_score=False, fit_intercept=True):
        super().__init__(max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, compute_score, fit_intercept)
        self.alpha_init, self.lambda_init = alpha_init, lambda_init

    def fit(self, X, y, sample_weight=None):
        return self._fit(X, y, (self.alpha_init, self.lambda_init, None), sample_weight)


class ARDRegression(_Bayesian):
    """Learn and prune per-feature precisions by automatic relevance determination."""
    _params = _Bayesian._params + ("threshold_lambda",)

    def __init__(self, *, max_iter=300, tol=1e-3, alpha_1=1e-6, alpha_2=1e-6,
                 lambda_1=1e-6, lambda_2=1e-6, threshold_lambda=1e4,
                 compute_score=False, fit_intercept=True):
        super().__init__(max_iter, tol, alpha_1, alpha_2, lambda_1, lambda_2, compute_score, fit_intercept)
        self.threshold_lambda = threshold_lambda

    def fit(self, X, y):
        if self.threshold_lambda is None:
            raise ValueError("threshold_lambda must be nonnegative")
        return self._fit(X, y, (None, None, self.threshold_lambda))


class _Generalized(_Linear):
    _params = ("alpha", "l1_ratio", "fit_intercept", "solver", "max_iter", "tol", "warm_start")
    link = "log"

    def __init__(self, *, alpha=1., l1_ratio=0., fit_intercept=True, solver="auto",
                 max_iter=100, tol=1e-4, warm_start=False):
        self.alpha, self.l1_ratio = alpha, l1_ratio
        self.fit_intercept, self.solver = fit_intercept, solver
        self.max_iter, self.tol, self.warm_start = max_iter, tol, warm_start

    def fit(self, X, y, sample_weight=None):
        if self.solver not in ("auto", "lbfgs") or (self.solver == "lbfgs" and self.l1_ratio):
            raise ValueError("Use solver='auto' for elastic net or 'lbfgs' for L2 only")
        x = _features(X)
        w = None if sample_weight is None else _array(sample_weight)
        previous = getattr(self, "_model", None) if self.warm_start else None
        settings = (self.alpha, self.l1_ratio, self.fit_intercept,
                    _integer(self.max_iter, "max_iter", 1), self.tol)
        model = _native.Glm(x, _array(y), (self.power, self.link), settings, w, previous)
        steps, converged, gradient, loss = model.diagnostics()
        if not converged:
            warnings.warn(f"Stopped after {steps} steps with gradient norm {gradient:.3g}",
                          RuntimeWarning, stacklevel=2)
        self.solver_ = "owl-qn" if self.alpha * self.l1_ratio else "lbfgs"
        self.n_iter_, self.converged_ = steps, converged
        self.gradient_norm_, self.loss_ = gradient, loss
        return self._linear(model, x)

    def score(self, X, y, sample_weight=None):
        """Weighted fraction of deviance explained (D²)."""
        w = None if sample_weight is None else _array(sample_weight)
        return self._fitted().score(_features(X), _array(y), w)


class PoissonRegressor(_Generalized):
    """Log-link regression for counts and rates, with optional exposure weights."""
    power = 1.


class GammaRegressor(_Generalized):
    """Log-link regression for positive, continuous targets."""
    power = 2.


class TweedieRegressor(_Generalized):
    """Elastic-net GLM. Automatic link is log for positive powers, identity otherwise."""
    _params = _Generalized._params + ("power", "link")

    def __init__(self, *, power=0., alpha=1., l1_ratio=0., fit_intercept=True, link="auto",
                 solver="auto", max_iter=100, tol=1e-4, warm_start=False):
        super().__init__(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=fit_intercept, solver=solver,
                         max_iter=max_iter, tol=tol, warm_start=warm_start)
        self.power, self.link = power, link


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
