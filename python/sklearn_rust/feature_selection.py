"""Dense and sparse univariate scoring and selection."""
import numpy as np

from . import _native
from ._base import _array, _features, _integer, _Classifier, _Transformer


def f_classif(X, y):
    return _native.class_scores(_features(X), _Classifier._labels(y)[1], False)


def chi2(X, y):
    return _native.class_scores(_features(X), _Classifier._labels(y)[1], True)


def f_regression(X, y):
    return _native.regression_scores(_features(X), _array(y), False)


def r_regression(X, y):
    return _native.regression_scores(_features(X), _array(y), True)


def _matrix(X):
    x = X.tocsr() if hasattr(X, "tocsr") else _array(X)
    if x.ndim != 2:
        raise ValueError("Expected a feature matrix")
    return x


class GenericUnivariateSelect(_Transformer):
    """Rank or test columns once, then reuse the learned mask on held-out rows."""
    _params = ("score_func", "mode", "param")
    _parameter = "param"

    def __init__(self, score_func=f_classif, *, mode="percentile", param=1e-5):
        self.score_func = score_func
        self.mode = mode
        self.param = param

    def fit(self, X, y=None):
        x = _matrix(X)
        result = self.score_func(x, y)
        if isinstance(result, tuple):
            scores, p = map(_array, result)
        elif self.mode in ("percentile", "k_best"):
            scores, p = _array(result), None
        else:
            raise ValueError("This rule requires p-values")
        if scores.shape != (x.shape[1],) or (p is not None and p.shape != scores.shape):
            raise ValueError("Expected one score and p-value per feature")
        param = getattr(self, self._parameter)
        if self.mode == "k_best":
            param = len(scores) if param == "all" else _integer(param, "k", 0)
        indices = _native.select_columns(self.mode, param, scores, np.ones_like(scores) if p is None else p)
        self.scores_, self.pvalues_ = scores, p
        return self._store(indices.view(np.intp), x)

    def get_support(self, indices=False):
        columns = self._fitted()
        if indices:
            return columns.copy()
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[columns] = True
        return mask

    def transform(self, X):
        columns = self._fitted()
        x = _matrix(X)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature count changed")
        return x[:, columns]

    def inverse_transform(self, X):
        columns = self._fitted()
        x = _matrix(X)
        if x.shape[1] != len(columns):
            raise ValueError("Expected one column per selected feature")
        shape = x.shape[0], self.n_features_in_
        if hasattr(x, "tocoo"):
            from scipy.sparse import csr_matrix
            z = x.tocoo()
            return csr_matrix((z.data, (z.row, columns[z.col])), shape=shape)
        result = np.zeros(shape)
        result[:, columns] = x
        return result


class SelectKBest(GenericUnivariateSelect):
    _params = ("score_func", "k")
    _parameter, mode = "k", "k_best"

    def __init__(self, score_func=f_classif, *, k=10):
        self.score_func, self.k = score_func, k


class SelectPercentile(GenericUnivariateSelect):
    _params = ("score_func", "percentile")
    _parameter = mode = "percentile"

    def __init__(self, score_func=f_classif, *, percentile=10):
        self.score_func, self.percentile = score_func, percentile


class SelectFpr(GenericUnivariateSelect):
    _params = ("score_func", "alpha")
    _parameter, mode = "alpha", "fpr"

    def __init__(self, score_func=f_classif, *, alpha=.05):
        self.score_func, self.alpha = score_func, alpha


class SelectFwe(SelectFpr):
    mode = "fwe"


class SelectFdr(SelectFpr):
    mode = "fdr"
