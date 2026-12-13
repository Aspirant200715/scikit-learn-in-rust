"""Feature-wise distribution transforms with Rust fitting and inference."""
import numpy as np

from . import _native
from ._base import _array, _features, _integer, _seed, _Transformer, _unpack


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
        self._fitted()
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        names = np.asarray(input_features, dtype=object)
        if names.shape != (self.n_features_in_,):
            raise ValueError("Expected one name per input feature")
        return names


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
