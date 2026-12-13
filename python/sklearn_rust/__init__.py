"""Dense NumPy interface to the Rust core. No scikit-learn runtime dependency."""

import numpy as np

from . import _native, metrics

__all__ = [
    "GaussianNB", "KMeans", "KNeighborsClassifier", "KNeighborsRegressor",
    "KernelDensity", "LinearRegression", "NearestCentroid", "Ridge", "StandardScaler",
    "MaxAbsScaler", "MinMaxScaler", "RobustScaler",
    "Binarizer", "Normalizer",
    "SimpleImputer", "VarianceThreshold",
    "DummyClassifier", "DummyRegressor",
]


def _array(x):
    return np.asarray(x, dtype=np.float64)


class _Estimator:
    _params = ()

    def get_params(self, deep=True):
        return {key: getattr(self, key) for key in self._params}

    def set_params(self, **params):
        for key, value in params.items():
            if key not in self._params:
                raise ValueError(f"Unknown parameter: {key}")
            setattr(self, key, value)
        return self

    def _fitted(self):
        if not hasattr(self, "_model"):
            raise ValueError("Call fit first")
        return self._model

    def _store(self, model, x):
        self._model = model
        self.n_features_in_ = x.shape[1]
        return self


class _Transformer(_Estimator):
    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def transform(self, X):
        return self._fitted().transform(_array(X))


class SimpleImputer(_Transformer):
    """Fill numeric NaNs with training means or medians."""
    _params = ("strategy", "keep_empty_features")

    def __init__(self, *, strategy="mean", keep_empty_features=False):
        self.strategy = strategy
        self.keep_empty_features = keep_empty_features

    def fit(self, X, y=None):
        x = _array(X)
        model = _native.Impute(x, self.strategy, self.keep_empty_features)
        self.statistics_ = np.asarray(model.statistics())
        return self._store(model, x)


class VarianceThreshold(_Transformer):
    """Select columns above the training variance threshold."""
    _params = ("threshold",)

    def __init__(self, threshold=0.0):
        self.threshold = threshold

    def fit(self, X, y=None):
        x = _array(X)
        model = _native.Variance(x, self.threshold)
        self.variances_ = np.asarray(model.variances())
        return self._store(model, x)

    def get_support(self, indices=False):
        kept = np.asarray(self._fitted().indices(), dtype=np.intp)
        if indices:
            return kept
        mask = np.zeros(self.n_features_in_, dtype=bool)
        mask[kept] = True
        return mask


class _Stateless(_Transformer):
    def fit(self, X, y=None):
        x = _array(X)
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty finite feature matrix")
        return self._store(True, x)

    def transform(self, X):
        x = _array(X)
        if x.ndim != 2 or x.shape[1] != getattr(self, "n_features_in_", x.shape[1]):
            raise ValueError("Expected a matrix with matching feature count")
        return _native.row_transform(x, *self._settings())


class Binarizer(_Stateless):
    """Return one for values strictly greater than the threshold."""
    _params = ("threshold",)

    def __init__(self, *, threshold=0.0):
        self.threshold = threshold

    def _settings(self):
        return "binary", self.threshold


class Normalizer(_Stateless):
    """Normalize each row independently; leave zero rows unchanged."""
    _params = ("norm",)

    def __init__(self, norm="l2"):
        self.norm = norm

    def _settings(self):
        if self.norm not in ("l1", "l2", "max"):
            raise ValueError("norm must be 'l1', 'l2' or 'max'")
        return self.norm, 0.0


class StandardScaler(_Transformer):
    """Population standard deviation, with mergeable training statistics."""

    def _stats(self):
        self.mean_ = np.asarray(self._model.mean())
        self.scale_ = np.asarray(self._model.scale())
        self.var_ = np.asarray(self._model.variance())
        return self

    def fit(self, X, y=None):
        x = _array(X)
        return self._store(_native.Scale(x), x)._stats()

    def partial_fit(self, X, y=None):
        if not hasattr(self, "_model"):
            return self.fit(X)
        self._model.update(_array(X))
        return self._stats()

    def inverse_transform(self, X):
        self._fitted()
        return _array(X) * self.scale_ + self.mean_


class _ScaleFeatures(_Transformer):
    def fit(self, X, y=None):
        x = _array(X)
        self._store(_native.Scaler(x, self._kind), x)
        self._stats()
        return self

    def transform(self, X):
        return self._fitted().transform(_array(X), False)

    def inverse_transform(self, X):
        return self._fitted().transform(_array(X), True)


class _Extrema(_ScaleFeatures):
    def partial_fit(self, X, y=None):
        if not hasattr(self, "_model"):
            return self.fit(X)
        self._model.update(_array(X))
        self._stats()
        return self


class MinMaxScaler(_Extrema):
    """Scale to [0, 1] without clipping held-out rows."""
    _kind = "range"

    def _stats(self):
        self.data_min_, self.data_max_, self.scale_ = map(np.asarray, self._model.stats())
        self.data_range_ = self.data_max_ - self.data_min_
        self.min_ = -self.data_min_ * self.scale_


class MaxAbsScaler(_Extrema):
    """Scale columns while preserving zero."""
    _kind = "max_abs"

    def _stats(self):
        self.max_abs_, self.scale_ = map(np.asarray, self._model.stats())


class RobustScaler(_ScaleFeatures):
    """Center by the median and scale by the interquartile range."""
    _kind = "robust"

    def _stats(self):
        self.center_, self.scale_ = map(np.asarray, self._model.stats())


class _Regressor:
    def predict(self, X):
        return self._fitted().predict(_array(X))

    def score(self, X, y):
        return metrics.r2_score(y, self.predict(X))


class LinearRegression(_Regressor, _Estimator):
    """Single-output least squares with intercept."""

    def _linear(self, model, x):
        weights, self.intercept_ = model.parameters()
        self.coef_ = np.asarray(weights)
        return self._store(model, x)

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


class _Classifier:
    @staticmethod
    def _labels(y):
        labels = np.asarray(y)
        if labels.ndim != 1:
            raise ValueError("Expected one label per row")
        if labels.dtype.kind == "f" and (
            not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all()
        ):
            raise ValueError("Expected finite, discrete class labels")
        classes, encoded = np.unique(labels, return_inverse=True)
        return classes, encoded.astype(np.uintp, copy=False)

    def predict(self, X):
        codes = self._fitted().predict(_array(X))
        return self.classes_[codes]

    def score(self, X, y):
        return metrics.accuracy_score(y, self.predict(X))


class DummyClassifier(_Classifier, _Estimator):
    """Predict the most frequent training label, reporting training priors."""

    def fit(self, X, y):
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.Prior(x, codes)
        self.classes_, self.class_prior_ = classes, np.asarray(model.priors())
        return self._store(model, x)

    def predict_proba(self, X):
        return self._fitted().probabilities(_array(X))


class DummyRegressor(_Regressor, _Estimator):
    """Constant prediction learned from the training targets."""
    _params = ("strategy",)

    def __init__(self, *, strategy="mean"):
        self.strategy = strategy

    def fit(self, X, y):
        x = _array(X)
        model = _native.Constant(x, _array(y), self.strategy)
        self.constant_ = np.array([[model.constant()]])
        return self._store(model, x)


class GaussianNB(_Classifier, _Estimator):
    """Gaussian naive Bayes. Supply all classes on the first partial_fit."""

    def fit(self, X, y):
        return self._start(X, y, np.unique(y))

    @staticmethod
    def _encode(y, classes):
        y = np.asarray(y)
        if y.ndim != 1 or not np.isin(y, classes).all():
            raise ValueError("Expected a vector of known labels")
        return np.searchsorted(classes, y).astype(np.uintp)

    def _start(self, X, y, classes):
        x = _array(X)
        model = _native.Bayes(x, self._encode(y, classes))
        self.classes_ = classes
        return self._store(model, x)

    def partial_fit(self, X, y, classes=None):
        if not hasattr(self, "_model"):
            if classes is None:
                raise ValueError("Supply classes for the first batch")
            return self._start(X, y, np.unique(classes))
        if classes is not None and not np.array_equal(np.unique(classes), self.classes_):
            raise ValueError("Classes cannot change during partial_fit")
        self._model.update(_array(X), self._encode(y, self.classes_))
        return self

    def predict_proba(self, X):
        probs = self._fitted().probabilities(_array(X))
        if probs.shape[1] == self.classes_.size:
            return probs
        out = np.zeros((len(probs), self.classes_.size))
        out[:, self._model.classes()] = probs
        return out

    def predict(self, X):
        indices = self.predict_proba(X).argmax(axis=1)
        return self.classes_[indices]


class _KNeighbors(_Estimator):
    _params = ("n_neighbors", "weights")

    def __init__(self, n_neighbors=5, *, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.weights = weights

    def _fit_neighbors(self, factory, X, y):
        k = self.n_neighbors
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0:
            raise ValueError("n_neighbors must be a positive integer")
        x = _array(X)
        return self._store(factory(x, y, k, self.weights), x)

    def kneighbors(self, X, *, return_distance=True):
        """Find the configured k neighbors for explicit query rows."""
        distances, indices = self._fitted().kneighbors(_array(X))
        return (distances, indices) if return_distance else indices


class KNeighborsClassifier(_Classifier, _KNeighbors):
    """Euclidean k-NN. Equal-distance neighbors are ordered by training row."""

    def fit(self, X, y):
        classes, encoded = self._labels(y)
        self._fit_neighbors(_native.NeighborVotes, X, encoded)
        self.classes_ = classes
        return self

    def predict_proba(self, X):
        return self._fitted().probabilities(_array(X))


class KNeighborsRegressor(_Regressor, _KNeighbors):
    """Euclidean k-NN regression with uniform or inverse-distance weights."""

    def fit(self, X, y):
        return self._fit_neighbors(_native.NeighborMean, X, _array(y))


class NearestCentroid(_Classifier, _Estimator):
    """Euclidean class means, uniform priors and no shrinkage."""

    def fit(self, X, y):
        x = _array(X)
        classes, codes = self._labels(y)
        model = _native.ClassMeans(x, codes)
        self.classes_, self.centroids_ = classes, model.centroids()
        return self._store(model, x)


class KMeans(_Estimator):
    """A single seeded k-means++ initialization with Euclidean distances."""
    _params = ("n_clusters", "max_iter", "random_state")

    def __init__(self, n_clusters=8, max_iter=300, random_state=0):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y=None):
        x = _array(X)
        model = _native.Centroids(x, self.n_clusters, self.max_iter, self.random_state)
        self.labels_ = model.labels()
        self.cluster_centers_ = model.centers()
        self.inertia_ = model.inertia()
        self.n_iter_ = model.iterations()
        return self._store(model, x)

    def predict(self, X):
        return self._fitted().predict(_array(X))

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_


class KernelDensity(_Estimator):
    """Gaussian kernel density with a scalar bandwidth."""
    _params = ("bandwidth",)

    def __init__(self, bandwidth=1.0):
        self.bandwidth = bandwidth

    def fit(self, X, y=None):
        x = _array(X)
        return self._store(_native.Density(x, self.bandwidth), x)

    def score_samples(self, X):
        return self._fitted().score_samples(_array(X))
