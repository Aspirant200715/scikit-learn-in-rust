"""Weighted ranks, sparse storage and likelihood exponents against scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import preprocessing as sk
from sklearn.base import clone

from sklearn_rust import PowerTransformer, QuantileTransformer


@pytest.mark.parametrize("output", ["normal", "uniform"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("count,subsample", [(5, None), (101, None), (17, 47), (1, 73)])
def test_quantile_weights_missing_values_and_seeded_sampling(output, weighted, count, subsample):
    rng = np.random.default_rng(825)
    x = rng.normal(size=(96, 5))
    x[:, 0] = np.round(x[:, 0])
    x[:, 1] = 7.
    x[::7, 3] = np.nan
    w = rng.integers(0, 6, size=len(x)) if weighted else None
    cfg = dict(output_distribution=output, n_quantiles=count, subsample=subsample, random_state=714)
    model, ref = clone(QuantileTransformer(**cfg)), sk.QuantileTransformer(**cfg)
    z = model.fit_transform(x, sample_weight=w)
    expected = ref.fit(x, sample_weight=w).transform(x)
    assert_allclose(model.references_, ref.references_)
    assert_allclose(model.quantiles_, ref.quantiles_, atol=1e-13)
    assert_allclose(z, expected, atol=1e-9)
    query = np.vstack((x[:10], x[:10, ::-1] * 20))
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-9)
    assert_allclose(model.inverse_transform(z), ref.inverse_transform(expected), atol=1e-8)
    assert list(model.get_feature_names_out()) == list(ref.get_feature_names_out())


@pytest.mark.parametrize("output", ["normal", "uniform"])
@pytest.mark.parametrize("ignore", [False, True])
@pytest.mark.parametrize("subsample", [None, 27])
def test_quantile_sparse_implicit_and_stored_zeros(output, ignore, subsample):
    rng = np.random.default_rng(85)
    x = sparse.csr_array(rng.poisson(.72, (250, 6)).astype(float))
    x.data[::6] = 0.
    if ignore:
        x.data[1::5] *= -1.
    cfg = dict(n_quantiles=17, output_distribution=output,
               ignore_implicit_zeros=ignore, subsample=subsample, random_state=98)
    model, ref = QuantileTransformer(**cfg), sk.QuantileTransformer(**cfg)
    z, expected = model.fit_transform(x), ref.fit_transform(x)
    assert z.nnz == x.nnz
    assert_allclose(model.quantiles_, ref.quantiles_)
    assert_allclose(z.toarray(), expected.toarray(), atol=1e-9)
    assert_allclose(model.inverse_transform(z).toarray(),
                    ref.inverse_transform(expected).toarray(), atol=1e-8)


@pytest.mark.parametrize("method", ["box-cox", "yeo-johnson"])
@pytest.mark.parametrize("standardize", [True, False])
@pytest.mark.parametrize("seed", [3, 342, 644])
def test_power_marginals_held_out_and_inverse(method, standardize, seed):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(0, .8, size=(239, 5))
    if method == "yeo-johnson":
        x[:, 1] = -x[:, 1]
        x[:, 2] -= 1.3
        x[:, 3] = 9.
        x[::5, 4] = 0.
    x[::31, 0] = np.nan
    cfg = dict(method=method, standardize=standardize)
    model, ref = clone(PowerTransformer(**cfg)), sk.PowerTransformer(**cfg)
    z, expected = model.fit_transform(x[:191]), ref.fit_transform(x[:191])
    assert_allclose(model.lambdas_, ref.lambdas_, atol=2e-7)
    assert_allclose(z, expected, atol=1e-6, rtol=2e-6)
    query = x[191:, ::-1]
    scores = model.transform(query)
    assert_allclose(scores, ref.transform(query), atol=1e-6, rtol=2e-6)
    assert_allclose(model.inverse_transform(scores), query, atol=1e-10)


def test_distribution_controls_and_copy_policy():
    x = np.arange(1., 61.).reshape(20, 3)
    for model in [PowerTransformer(copy=False), QuantileTransformer(copy=False)]:
        view = x.copy()
        assert model.fit_transform(view) is view
        assert not np.allclose(view, x)
    for model in [QuantileTransformer(n_quantiles=9, subsample=4),
                  QuantileTransformer(output_distribution="bad"),
                  PowerTransformer("unknown")]:
        with pytest.raises(ValueError):
            model.fit(x)
    with pytest.raises(ValueError):
        QuantileTransformer().fit(sparse.csr_array(x), sample_weight=np.ones(len(x)))
    with pytest.raises(ValueError):
        PowerTransformer("box-cox").fit(-x)
