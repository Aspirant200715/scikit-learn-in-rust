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
