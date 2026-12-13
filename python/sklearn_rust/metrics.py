"""Pairwise similarities, distances and unweighted single-output scores."""
import numpy as np
from . import _native


def nan_euclidean_distances(X, Y=None):
    """Rescale squared distances by total columns divided by shared columns."""
    from ._base import _array
    return _native.nan_distances(_array(X), None if Y is None else _array(Y))


def pairwise_kernels(X, Y=None, metric="linear", *, gamma=None, degree=3, coef0=1.):
    """Compute a dense Gram matrix for two dense or CSR feature matrices."""
    from ._base import _features, _integer
    opts = (metric, gamma, _integer(degree, "degree", 0), coef0)
    return _native.pairwise(_features(X), None if Y is None else _features(Y), opts)


def _vectors(y_true, y_pred, dtype=None):
    a, b = np.asarray(y_true, dtype=dtype), np.asarray(y_pred, dtype=dtype)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("Expected two nonempty vectors of equal length")
    return a, b


def _classification(metric, y_true, y_pred, pos_label=None):
    a, b = _vectors(y_true, y_pred)
    if (a.dtype.kind in "US") != (b.dtype.kind in "US"):
        raise ValueError("Incompatible label types")
    labels = np.concatenate([a, b])
    if labels.dtype.kind == "f" and not np.isfinite(labels).all():
        raise ValueError("Labels must be finite")
    if metric == "f1":
        codes = (labels == pos_label).astype(np.uintp)
    else:
        _, codes = np.unique(labels, return_inverse=True)
        codes = codes.astype(np.uintp, copy=False)
    return _native.classification_score(metric, codes[:len(a)], codes[len(a):])


def accuracy_score(y_true, y_pred):
    return _classification("accuracy", y_true, y_pred)


def balanced_accuracy_score(y_true, y_pred):
    return _classification("balanced_accuracy", y_true, y_pred)


def f1_score(y_true, y_pred, *, pos_label=1):
    """F1 for one label versus all remaining labels."""
    return _classification("f1", y_true, y_pred, pos_label)


def mean_absolute_error(y_true, y_pred):
    return _native.regression_score("mae", *_vectors(y_true, y_pred, np.float64))


def mean_squared_error(y_true, y_pred):
    return _native.regression_score("mse", *_vectors(y_true, y_pred, np.float64))


def root_mean_squared_error(y_true, y_pred):
    return _native.regression_score("rmse", *_vectors(y_true, y_pred, np.float64))


def r2_score(y_true, y_pred):
    return _native.regression_score("r2", *_vectors(y_true, y_pred, np.float64))
