"""Parallel forests with deterministic prediction order and optional out-of-bag scores."""
import warnings
import numpy as np

from . import _native
from ._base import _integer
from .tree import _TreeClassification, _TreeRegression, _TreeSettings


class _Forest(_TreeSettings):
    _factory = _native.Grove
    _params = ("n_estimators", "bootstrap", "oob_score", "max_samples") + tuple(
        p for p in _TreeSettings._params if p != "splitter"
    )

    def __init__(self, n_estimators=100, *, bootstrap=None, oob_score=False, max_samples=None, **kwargs):
        super().__init__(splitter=self._splitter, **kwargs)
        self.n_estimators = n_estimators
        self.bootstrap = self._splitter == "best" if bootstrap is None else bootstrap
        self.oob_score = oob_score
        self.max_samples = max_samples

    def _settings(self, x, weights):
        base = super()._settings(x, weights)
        draws = self.max_samples
        if isinstance(draws, (float, np.floating)) and 0 < draws <= 1:
            mass = len(x) if weights is None else weights.sum()
            if not np.isfinite(mass):
                raise ValueError("Expected finite total sample weight")
            draws = max(1, int(draws * mass))
        elif draws is not None:
            draws = _integer(draws, "max_samples", 1)
        return (base, _integer(self.n_estimators, "n_estimators", 1), self.bootstrap, draws, self.oob_score)

    def _finish(self, model, x, settings):
        oob = model.oob()
        if oob is not None and not oob[1].all():
            warnings.warn("Some rows have no out-of-bag predictions; increase n_estimators",
                          RuntimeWarning, stacklevel=3)
        for name in ("oob_score_", "oob_counts_", "oob_decision_function_", "oob_prediction_"):
            self.__dict__.pop(name, None)
        if oob is not None:
            self.oob_score_, self.oob_counts_, values = oob
            if isinstance(self, _TreeClassification):
                self.oob_decision_function_ = values
            else:
                self.oob_prediction_ = values[:, 0]
        self.feature_importances_ = np.asarray(model.importance())
        self.n_outputs_ = 1
        return self._store(model, x)


class RandomForestClassifier(_TreeClassification, _Forest):
    """Average class probabilities across bootstrapped CART trees."""
    _features = "sqrt"
    _params = _Forest._params + ("class_weight",)


class RandomForestRegressor(_TreeRegression, _Forest):
    """Average squared-error regression trees fitted on bootstrap draws."""
    _features = 1.0


class ExtraTreesClassifier(RandomForestClassifier):
    """Average randomized classification trees, by default without bootstrapping."""
    _splitter = "random"


class ExtraTreesRegressor(RandomForestRegressor):
    """Average randomized regression trees, by default without bootstrapping."""
    _splitter = "random"
