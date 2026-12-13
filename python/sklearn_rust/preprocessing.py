"""Feature-wise transforms with Rust fitting and inference."""
import numpy as np

from . import _native
from ._base import _array, _features, _integer, _seed, _Transformer, _unpack


def _names(model, input_features):
    model._fitted()
    if input_features is None:
        input_features = [f"x{i}" for i in range(model.n_features_in_)]
    names = np.asarray(input_features, dtype=object)
    if names.shape != (model.n_features_in_,):
        raise ValueError("Expected one name per input feature")
    return names


class _Marginals(_Transformer):
    def _finish(self, x, model):
        self.__dict__.update(model.attributes())
        return self._store(model, x)

    def _apply(self, X, inverse):
        out = _unpack(self._fitted().transform(_features(X), inverse))
        if not self.copy and isinstance(X, np.ndarray) and X.dtype.kind == "f" and X.flags.writeable:
            X[...] = out
            return X
        return out

    def transform(self, X):
        return self._apply(X, False)

    def inverse_transform(self, X):
        return self._apply(X, True)

    def get_feature_names_out(self, input_features=None):
        return _names(self, input_features)


class QuantileTransformer(_Marginals):
    """Learn empirical ranks and map them to a uniform or Gaussian marginal."""
    _params = ("n_quantiles", "output_distribution", "ignore_implicit_zeros",
               "subsample", "random_state", "copy")

    def __init__(self, *, n_quantiles=1000, output_distribution="uniform",
                 ignore_implicit_zeros=False, subsample=10_000, random_state=None, copy=True):
        self.n_quantiles, self.output_distribution = n_quantiles, output_distribution
        self.ignore_implicit_zeros, self.subsample = ignore_implicit_zeros, subsample
        self.random_state, self.copy = random_state, copy

    def fit(self, X, y=None, sample_weight=None):
        x = _features(X)
        size = None if self.subsample is None else _integer(self.subsample, "subsample", 1)
        settings = (_integer(self.n_quantiles, "n_quantiles", 1), self.output_distribution,
                    self.ignore_implicit_zeros, size, _seed(self.random_state))
        weight = None if sample_weight is None else _array(sample_weight)
        return self._finish(x, _native.Marginals.quantile(x, settings, weight))

    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, y, sample_weight).transform(X)


class PowerTransformer(_Marginals):
    """Fit Yeo-Johnson or Box-Cox exponents by profile likelihood."""
    _params = ("method", "standardize", "copy")

    def __init__(self, method="yeo-johnson", *, standardize=True, copy=True):
        self.method, self.standardize, self.copy = method, standardize, copy

    def fit(self, X, y=None):
        x = _features(X)
        return self._finish(x, _native.Marginals.power(x, self.method, self.standardize))


def _dtype(x, dtype=None):
    if dtype is None:
        return np.float32 if getattr(x, "dtype", None) == np.float32 else np.float64
    if dtype not in (np.float32, np.float64):
        raise ValueError("Expected float32 or float64")
    return dtype


class _Expansion(_Transformer):
    def fit_transform(self, X, y=None, sample_weight=None):
        return self.fit(X, y, sample_weight).transform(X)


class KBinsDiscretizer(_Expansion):
    """Discretize each column, returning sparse indicators by default."""
    _params = ("n_bins", "encode", "strategy", "quantile_method", "dtype",
               "subsample", "random_state")

    def __init__(self, n_bins=5, *, encode="onehot", strategy="quantile",
                 quantile_method="averaged_inverted_cdf", dtype=None,
                 subsample=200_000, random_state=None):
        self.n_bins, self.encode, self.strategy = n_bins, encode, strategy
        self.quantile_method, self.dtype = quantile_method, dtype
        self.subsample, self.random_state = subsample, random_state

    def fit(self, X, y=None, sample_weight=None):
        if self.encode not in ("ordinal", "onehot", "onehot-dense"):
            raise ValueError("Unknown bin encoding")
        _dtype(X, self.dtype)
        x = _features(X)
        counts = [self.n_bins] * x.shape[1] if np.isscalar(self.n_bins) else self.n_bins
        counts = [_integer(k, "n_bins", 2) for k in counts]
        size = None if self.subsample is None else _integer(self.subsample, "subsample", 1)
        settings = (self.strategy, self.quantile_method, self.encode == "ordinal",
                    size, _seed(self.random_state))
        weight = None if sample_weight is None else _array(sample_weight)
        model = _native.Expansion.bins(x, counts, settings, weight)
        edges = model.grids()
        self.bin_edges_ = np.empty(len(edges), dtype=object)
        self.bin_edges_[:] = edges
        self.n_bins_ = np.asarray([len(e) - 1 for e in edges])
        return self._store(model, x)

    def transform(self, X):
        z = _unpack(self._fitted().transform(_features(X), self.encode == "onehot"))
        return z.astype(_dtype(X, self.dtype), copy=False)

    def inverse_transform(self, X):
        return self._fitted().inverse(_features(X)).astype(_dtype(X), copy=False)

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        if self.encode == "ordinal":
            return names
        return np.asarray([f"{name}_{j}.0" for name, k in zip(names, self.n_bins_)
                           for j in range(k)], dtype=object)


class SplineTransformer(_Expansion):
    """Local B-spline features. ``knots_`` contains the extended knot vectors."""
    _params = ("n_knots", "degree", "knots", "extrapolation", "include_bias",
               "order", "handle_missing", "sparse_output")

    def __init__(self, n_knots=5, degree=3, *, knots="uniform", extrapolation="constant",
                 include_bias=True, order="C", handle_missing="error", sparse_output=False):
        self.n_knots, self.degree, self.knots = n_knots, degree, knots
        self.extrapolation, self.include_bias = extrapolation, include_bias
        self.order, self.handle_missing, self.sparse_output = order, handle_missing, sparse_output

    def fit(self, X, y=None, sample_weight=None):
        if self.order not in ("C", "F") or self.handle_missing not in ("error", "zeros"):
            raise ValueError("Invalid spline output order or missing-value policy")
        x = _features(X)
        knots = None if isinstance(self.knots, str) else _array(self.knots)
        settings = (_integer(self.n_knots, "n_knots", 2), _integer(self.degree, "degree", 0),
                    self.knots if knots is None else "explicit", self.extrapolation,
                    self.include_bias, self.handle_missing == "zeros")
        weight = None if sample_weight is None else _array(sample_weight)
        model = _native.Expansion.splines(x, settings, knots, weight)
        self.knots_, self.n_features_out_ = model.grids(), model.width()
        return self._store(model, x)

    def transform(self, X):
        z = _unpack(self._fitted().transform(_features(X), self.sparse_output))
        if self.sparse_output:
            return z.astype(_dtype(X), copy=False)
        return np.asarray(z, dtype=_dtype(X), order=self.order)

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        width = self.n_features_out_ // len(names)
        return np.asarray([f"{name}_sp_{j}" for name in names for j in range(width)], dtype=object)


def _category_key(value):
    return np.nan if isinstance(value, (float, np.floating)) and np.isnan(value) else value


def _category_codes(x, lookups):
    if x.ndim != 2 or x.shape[1] != len(lookups):
        raise ValueError("Expected one column per vocabulary")
    out = np.empty(x.shape, dtype=np.float64)
    for j, table in enumerate(lookups):
        out[:, j] = [table.get(_category_key(v), -1) for v in x[:, j]]
    return out


def _vocabulary(x, categories):
    """Map Python objects to numeric category IDs for the Rust encoder."""
    if x.ndim != 2:
        raise ValueError("Expected a two-dimensional array")
    if isinstance(categories, str):
        if categories != "auto":
            raise ValueError("Expected 'auto' or one vocabulary per feature")
        categories = []
        for column in x.T:
            values = {_category_key(v) for v in column}
            keys = sorted(v for v in values if v is not None and v is not np.nan)
            categories.append(keys + [v for v in (None, np.nan) if v in values])
    vocab = [np.asarray(col, dtype=object) for col in categories]
    tables = [{_category_key(v): i for i, v in enumerate(col)} for col in vocab]
    if any(len(table) != len(col) for table, col in zip(tables, vocab)):
        raise ValueError("Duplicate category")
    return vocab, tables


def _fold_assignments(splitter, x, y):
    """Convert complementary validation splits to one fold ID per row."""
    ids = np.full(len(x), -1, dtype=np.intp)
    rows = np.arange(len(x))
    for f, (train, test) in enumerate(splitter.split(x, y)):
        train, test = rows[train], rows[test]
        if (not len(test) or (ids[test] != -1).any()
                or not np.array_equal(np.sort(np.r_[train, test]), rows)):
            raise ValueError("Expected complementary splits with disjoint validation rows")
        ids[test] = f
    if (ids < 0).any():
        raise ValueError("Validation folds must cover every row")
    return ids.astype(np.uintp)


class TargetEncoder(_Transformer):
    """Use cross-fitted category averages for training, full-data averages for prediction."""
    _params = ("categories", "target_type", "smooth", "cv", "shuffle", "random_state")

    def __init__(self, categories="auto", target_type="auto", smooth="auto", cv=5,
                 shuffle="deprecated", random_state="deprecated"):
        self.categories, self.target_type, self.smooth = categories, target_type, smooth
        self.cv, self.shuffle, self.random_state = cv, shuffle, random_state

    def _fit(self, X, y, training):
        raw = np.asarray(X) if hasattr(X, "dtype") else np.asarray(X, dtype=object)
        vocab = tables = categories = None
        if raw.dtype.kind in "biuf":
            x = _array(raw)
            if np.isinf(x).any():
                raise ValueError("Infinite category")
            if not isinstance(self.categories, str):
                categories = [_array(v).tolist() for v in self.categories]
            elif self.categories != "auto":
                raise ValueError("Unknown vocabulary option")
        else:
            vocab, tables = _vocabulary(raw, self.categories)
            x = _category_codes(raw, tables)
            categories = [list(range(len(v))) for v in vocab]
        labels = np.asarray(y)
        if labels.ndim != 1:
            raise ValueError("Expected one target per row")
        classes = None
        if self.target_type != "continuous" and labels.dtype.kind not in "biuf":
            classes, labels = np.unique(labels, return_inverse=True)
        shuffle = True if self.shuffle == "deprecated" else self.shuffle
        seed = None if self.random_state == "deprecated" else self.random_state
        smooth = None if self.smooth == "auto" else float(self.smooth)
        folds = None
        if hasattr(self.cv, "split"):
            cv = 2
            if training:
                folds = _fold_assignments(self.cv, raw, y)
        else:
            cv = _integer(self.cv, "cv", 2)
        settings = (self.target_type, smooth, cv, shuffle, _seed(seed), training)
        model, z = _native.TargetMeans.fit(x, _array(labels), settings, categories, folds)
        self.__dict__.update(model.attributes())
        self._lookups = tables
        if vocab is not None:
            self.categories_ = vocab
        if classes is not None:
            self.classes_ = classes
        elif self.classes_ is not None:
            self.classes_ = self.classes_.astype(labels.dtype, copy=False)
        self._store(model, x)
        return z

    def fit(self, X, y):
        self._fit(X, y, False)
        return self

    def fit_transform(self, X, y):
        return self._fit(X, y, True)

    def transform(self, X):
        model = self._fitted()
        if self._lookups is not None:
            return model.transform(_category_codes(np.asarray(X, dtype=object), self._lookups))
        return model.transform(_array(X))

    def get_feature_names_out(self, input_features=None):
        names = _names(self, input_features)
        if self.target_type_ != "multiclass":
            return names
        return np.asarray([f"{name}_{c}" for name in names for c in self.classes_], dtype=object)
