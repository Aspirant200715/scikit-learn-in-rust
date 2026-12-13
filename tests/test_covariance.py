"""Compare covariance estimates with scikit-learn on independent batches."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn import covariance
from sklearn.base import clone

import sklearn_rust as rust


@pytest.fixture
def data():
    rng = np.random.default_rng(805)
    factors = rng.normal(size=(6, 6))
    rows = rng.normal(size=(572, 6)) @ factors + rng.normal(size=6)
    rows[:165] += np.arange(6)
    return rows[:512, ::-1], rows[512:, ::-1]


@pytest.mark.parametrize("centered", [True, False])
@pytest.mark.parametrize("name,options", [
    ("EmpiricalCovariance", {}),
    ("ShrunkCovariance", {"shrinkage": .35}),
    ("LedoitWolf", {"block_size": 3}),
    ("OAS", {}),
])
def test_batch_stream_and_likelihood(data, name, options, centered):
    x, q = data
    options = dict(options, assume_centered=centered)
    ref = getattr(covariance, name)(**options).fit(x)
    batch = getattr(rust, name)(**options).fit(x)
    stream = clone(batch).set_params(store_precision=False)
    for rows in np.split(x, [1, 77, 301, 439]):
        stream.partial_fit(rows)
    assert stream.precision_ is None
    for model in [batch, stream]:
        assert model.n_samples_seen_ == len(x)
        if hasattr(ref, "shrinkage_"):
            assert_allclose(model.shrinkage_, ref.shrinkage_, atol=1e-13)
        assert_allclose(model.location_, ref.location_, atol=1e-13)
        assert_allclose(model.covariance_, ref.covariance_, atol=1e-13)
        assert_allclose(model.get_precision(), ref.get_precision(), atol=1e-11)
        assert_allclose(model.mahalanobis(q), ref.mahalanobis(q), atol=1e-10)
        assert_allclose(model.score(q), ref.score(q), atol=1e-10)
        comp = np.cov(q.T)
        for args in [("spectral", False, False), ("frobenius", True, True)]:
            assert_allclose(model.error_norm(comp, *args), ref.error_norm(comp, *args))


@pytest.mark.parametrize("name", ["OAS", "LedoitWolf"])
def test_single_feature_and_wide_singular_data(name):
    rng = np.random.default_rng(21)
    for x in (rng.normal(size=(11, 1)), rng.normal(size=(7, 35)), np.ones((5, 4))):
        model = getattr(rust, name)().fit(x)
        ref = getattr(covariance, name)().fit(x)
        assert_allclose(model.shrinkage_, ref.shrinkage_, atol=1e-13)
        assert_allclose(model.covariance_, ref.covariance_, atol=1e-13)
        assert_allclose(model.get_precision(), ref.get_precision(), atol=1e-11)
        ref = covariance.EmpiricalCovariance().fit(x)
        empirical = rust.EmpiricalCovariance().fit(x)
        assert_allclose(empirical.get_precision(), ref.get_precision(), atol=1e-11)
        if x.shape[1] > 1:
            assert empirical.score(x) == -np.inf


def test_bad_update_leaves_previous_estimate_usable(data):
    x, q = data
    model = rust.ShrunkCovariance().fit(x)
    score = model.score(q)
    with pytest.raises(ValueError):
        model.partial_fit(q[:, 1:])
    with pytest.raises(ValueError):
        model.set_params(shrinkage=1.1).partial_fit(q)
    assert model.score(q) == score and model.n_samples_seen_ == len(x)
