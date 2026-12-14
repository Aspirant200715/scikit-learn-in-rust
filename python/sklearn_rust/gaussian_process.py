"""Gaussian Process estimators backed by FerroLearn."""
from . import _native
from ._base import _array, _Classifier, _Estimator, _integer, _Regressor, _require_full


class GaussianProcessRegressor(_Regressor, _Estimator):
    """Gaussian process regression (GPR)."""
    _params = ("alpha", "n_restarts_optimizer", "normalize_y")

    def __init__(self, *, alpha=1e-10, n_restarts_optimizer=0, normalize_y=False):
        self.alpha = alpha
        self.n_restarts_optimizer = n_restarts_optimizer
        self.normalize_y = normalize_y

    def fit(self, X, y):
        _require_full("GaussianProcessRegressor")
        x = _array(X)
        model = _native.FerroGpr(
            x, _array(y), float(self.alpha), bool(self.normalize_y),
            _integer(self.n_restarts_optimizer, "n_restarts_optimizer", 0),
        )
        return self._store(model, x)

    def predict(self, X, return_std=False):
        x = _array(X)
        if return_std:
            return self._fitted().predict_with_std(x)
        return self._fitted().predict(x)


class GaussianProcessClassifier(_Classifier, _Estimator):
    """Gaussian process classification (GPC) based on Laplace approximation."""
    _params = ("max_iter_predict", "tol")

    def __init__(self, *, max_iter_predict=100, tol=1e-6):
        self.max_iter_predict = max_iter_predict
        self.tol = tol

    def fit(self, X, y):
        _require_full("GaussianProcessClassifier")
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.FerroGpc(
            x, codes, _integer(self.max_iter_predict, "max_iter_predict", 1), float(self.tol)
        )
        self.classes_ = classes
        return self._store(model, x)

    def predict_proba(self, X):
        return self._fitted().predict_proba(_array(X))
