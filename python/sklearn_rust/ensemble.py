"""Parallel forests with deterministic prediction order and optional out-of-bag scores."""
import warnings
import numpy as np

from . import _native
from ._base import _array, _Classifier, _integer, _Regressor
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


class _Boosting(_TreeSettings):
    _criterion = "squared_error"
    _params = ("loss", "learning_rate", "n_estimators", "subsample", "init") + tuple(
        p for p in _TreeSettings._params if p not in ("splitter", "criterion")
    )

    def __init__(self, *, loss=None, learning_rate=.1, n_estimators=100, subsample=1.,
                 max_depth=3, init=None, **kwargs):
        super().__init__(max_depth=max_depth, splitter="best", criterion="squared_error", **kwargs)
        self.loss = self._loss if loss is None else loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.init = init

    def fit(self, X, y, sample_weight=None):
        if self.loss != self._loss or self.init not in (None, "zero"):
            raise ValueError(f"Expected loss='{self._loss}' and init=None or 'zero'")
        x = _array(X)
        w = None if sample_weight is None else _array(sample_weight)
        base = self._settings(x, w)
        settings = (base, _integer(self.n_estimators, "n_estimators", 1), self.learning_rate,
                    self.subsample, self.init == "zero")
        if isinstance(self, _Classifier):
            classes, codes = self._labels(y)
            model = _native.Boost.classifier(x, codes, settings, w)
            self.classes_, self.n_classes_ = classes, len(classes)
        else:
            model = _native.Boost.regressor(x, _array(y), settings, w)
        self.n_trees_per_iteration_, importance, train, oob = model.stats()
        self.n_estimators_ = len(train)
        self.max_features_ = base[4]
        self.feature_importances_, self.train_score_ = np.asarray(importance), np.asarray(train)
        if oob is not None:
            self.oob_scores_, self.oob_improvement_ = map(np.asarray, oob)
            self.oob_score_ = self.oob_scores_[-1]
        else:
            for key in ("oob_score_", "oob_scores_", "oob_improvement_"):
                self.__dict__.pop(key, None)
        return self._store(model, x)


class GradientBoostingRegressor(_Regressor, _Boosting):
    """Fit shallow regression trees to successive residuals."""
    _loss = "squared_error"

    def predict(self, X):
        return self._fitted().raw(_array(X))[:, 0]

    def staged_predict(self, X):
        for raw in self._fitted().stages(_array(X), False):
            yield raw[:, 0]


class GradientBoostingClassifier(_Classifier, _Boosting):
    """Learn binary or multiclass log odds with Newton updates in each leaf."""
    _loss = "log_loss"

    def apply(self, X):
        leaves = super().apply(X)
        return leaves.reshape(len(leaves), self.n_estimators_, self.n_trees_per_iteration_)

    def decision_function(self, X):
        scores = self._fitted().raw(_array(X))
        return scores[:, 0] if self.n_classes_ == 2 else scores

    def predict(self, X):
        scores = self._fitted().raw(_array(X))
        return self._decode(scores, self.classes_)

    @staticmethod
    def _decode(scores, classes):
        codes = (scores[:, 0] >= 0).astype(np.intp) if len(classes) == 2 else scores.argmax(1)
        return classes[codes]

    def predict_proba(self, X):
        return self._fitted().probabilities(_array(X), False)

    def predict_log_proba(self, X):
        return self._fitted().probabilities(_array(X), True)

    def staged_decision_function(self, X):
        return self._fitted().stages(_array(X), False)

    def staged_predict_proba(self, X):
        return self._fitted().stages(_array(X), True)

    def staged_predict(self, X):
        stages = self.staged_decision_function(X)
        classes = self.classes_
        for scores in stages:
            yield self._decode(scores, classes)
