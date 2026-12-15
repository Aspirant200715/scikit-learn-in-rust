"""Multiclass meta-estimators: OneVsRest, OneVsOne, and OutputCode."""
import copy
import itertools
import numpy as np

from ._base import _array, _Classifier, _Estimator, _seed


class OneVsRestClassifier(_Classifier, _Estimator):
    """One-vs-the-rest (OvR) multiclass strategy."""
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x = _array(X)
        y_arr = np.asarray(y)
        self.classes_, codes = self._labels(y_arr)
        self.estimators_ = [
            copy.deepcopy(self.estimator).fit(x, (codes == k).astype(np.intp))
            for k in range(len(self.classes_))
        ]
        self.n_features_in_ = x.shape[1]
        return self

    def predict_proba(self, X):
        x = _array(X)
        probs = np.column_stack([m.predict_proba(x)[:, 1] for m in self.estimators_])
        denom = probs.sum(axis=1, keepdims=True)
        denom[denom == 0] = 1.0
        return probs / denom

    def predict(self, X):
        x = _array(X)
        if hasattr(self.estimators_[0], "predict_proba"):
            scores = np.column_stack([m.predict_proba(x)[:, 1] for m in self.estimators_])
        elif hasattr(self.estimators_[0], "decision_function"):
            scores = np.column_stack([m.decision_function(x) for m in self.estimators_])
        else:
            scores = np.column_stack([m.predict(x) for m in self.estimators_])
        return self.classes_[scores.argmax(axis=1)]


class OneVsOneClassifier(_Classifier, _Estimator):
    """One-vs-one multiclass strategy."""
    _params = ("estimator",)

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        x = _array(X)
        y_arr = np.asarray(y)
        self.classes_, codes = self._labels(y_arr)
        self.estimators_ = []
        self._pairs = list(itertools.combinations(range(len(self.classes_)), 2))
        for i, j in self._pairs:
            mask = (codes == i) | (codes == j)
            yb = (codes[mask] == j).astype(np.intp)
            self.estimators_.append(copy.deepcopy(self.estimator).fit(x[mask], yb))
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        votes = np.zeros((len(x), len(self.classes_)), dtype=np.intp)
        for (i, j), m in zip(self._pairs, self.estimators_):
            pred = m.predict(x)
            votes[pred == 0, i] += 1
            votes[pred == 1, j] += 1
        return self.classes_[votes.argmax(axis=1)]


class OutputCodeClassifier(_Classifier, _Estimator):
    """(Error-Correcting) Output-Code multiclass strategy."""
    _params = ("estimator", "code_size", "random_state")

    def __init__(self, estimator, *, code_size=1.5, random_state=None):
        self.estimator = estimator
        self.code_size = code_size
        self.random_state = random_state

    def fit(self, X, y):
        x = _array(X)
        y_arr = np.asarray(y)
        self.classes_, codes = self._labels(y_arr)
        n_classes = len(self.classes_)
        n_bits = max(1, int(round(n_classes * float(self.code_size))))
        rng = np.random.default_rng(_seed(self.random_state))
        self.code_book_ = rng.choice([-1.0, 1.0], size=(n_classes, n_bits))
        self.estimators_ = []
        for b in range(n_bits):
            yb = (self.code_book_[codes, b] > 0).astype(np.intp)
            if len(np.unique(yb)) < 2:
                self.estimators_.append(None)
            else:
                self.estimators_.append(copy.deepcopy(self.estimator).fit(x, yb))
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, X):
        x = _array(X)
        preds = np.zeros((len(x), len(self.estimators_)), dtype=np.float64)
        for b, m in enumerate(self.estimators_):
            if m is None:
                preds[:, b] = self.code_book_[0, b]
            elif hasattr(m, "predict_proba"):
                preds[:, b] = 2.0 * m.predict_proba(x)[:, 1] - 1.0
            else:
                preds[:, b] = 2.0 * m.predict(x) - 1.0
        dists = ((preds[:, None, :] - self.code_book_[None, :, :]) ** 2).sum(axis=2)
        return self.classes_[dists.argmin(axis=1)]
