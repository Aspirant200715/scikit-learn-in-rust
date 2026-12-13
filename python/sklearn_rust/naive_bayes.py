"""Incremental discrete naive Bayes with positive scalar smoothing."""
import numpy as np

from . import _native
from ._base import _Classifier, _Estimator, _features


class _DiscreteNB(_Classifier, _Estimator):
    def _start(self, X, labels, codes):
        x = _features(X)
        settings = self._settings()
        model = _native.Discrete(x, codes, len(labels), settings)
        self.classes_, self._trained = labels, settings
        return self._store(model, x)

    def fit(self, X, y):
        return self._start(X, *self._labels(y))

    def partial_fit(self, X, y, classes=None):
        if not hasattr(self, "_model"):
            if classes is None:
                raise ValueError("Supply classes for the first batch")
            labels, _ = self._labels(classes)
        else:
            labels = self.classes_
            if classes is not None and not np.array_equal(np.unique(classes), labels):
                raise ValueError("Classes cannot change during partial_fit")
            if self._settings() != self._trained:
                raise ValueError("Refit after changing model parameters")
        y = np.asarray(y)
        if y.ndim != 1 or not np.isin(y, labels).all():
            raise ValueError("Expected a vector of known labels")
        codes = np.searchsorted(labels, y).astype(np.uintp, copy=False)
        if not hasattr(self, "_model"):
            return self._start(X, labels, codes)
        self._model.update(_features(X), codes)
        return self

    @property
    def class_count_(self):
        return np.asarray(self._fitted().class_count())

    @property
    def class_log_prior_(self):
        return np.asarray(self._fitted().class_log_prior())

    @property
    def feature_count_(self):
        return self._fitted().feature_count()

    @property
    def feature_log_prob_(self):
        return self._fitted().feature_log_prob()

    def predict_log_proba(self, X):
        return self._fitted().probabilities(_features(X), True)

    def predict_proba(self, X):
        return self._fitted().probabilities(_features(X), False)

    def predict(self, X):
        codes = self.predict_log_proba(X).argmax(axis=1)
        return self.classes_[codes]


class BernoulliNB(_DiscreteNB):
    """Use presence and absence. Set binarize=None for already binary inputs."""
    _params = ("alpha", "binarize", "fit_prior")

    def __init__(self, *, alpha=1.0, binarize=0.0, fit_prior=True):
        self.alpha = alpha
        self.binarize = binarize
        self.fit_prior = fit_prior

    def _settings(self):
        return "binary", self.alpha, self.fit_prior, self.binarize, False


class MultinomialNB(_DiscreteNB):
    """Train on nonnegative feature counts or fractional weights."""
    _params = ("alpha", "fit_prior")

    def __init__(self, *, alpha=1.0, fit_prior=True):
        self.alpha = alpha
        self.fit_prior = fit_prior

    def _settings(self):
        return "counts", self.alpha, self.fit_prior, None, False


class ComplementNB(_DiscreteNB):
    """Classify by feature counts outside each class, optionally normalizing weights."""
    _params = ("alpha", "norm")

    def __init__(self, *, alpha=1.0, norm=False):
        self.alpha = alpha
        self.norm = norm

    def _settings(self):
        return "complement", self.alpha, True, None, self.norm
