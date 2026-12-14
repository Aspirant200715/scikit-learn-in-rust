"""Wrap an already-fitted estimator so fit is a no-op."""
from ._base import _Estimator


class FrozenEstimator(_Estimator):
    """Freeze a fitted estimator across subsequent fit calls."""
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y=None, **fit_params):
        return self

    def __getattr__(self, name):
        return getattr(self.estimator, name)
