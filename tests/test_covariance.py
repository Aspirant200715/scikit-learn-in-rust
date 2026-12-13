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


@pytest.fixture
def graph_rows():
    x = np.random.default_rng(389).normal(size=(263, 5))
    x[:, 1] += 1.1*x[:, 0]
    x[:, 2] -= .8*x[:, 1]
    x[:, 4] += .35*x[:, 3]
    return x


@pytest.mark.parametrize("alpha", [0., .08, .35, 2.])
def test_sparse_precision_and_precomputed_input(graph_rows, alpha):
    x = graph_rows + .5
    params = dict(alpha=alpha, tol=1e-9, enet_tol=1e-10)
    ref = covariance.GraphicalLasso(**params).fit(x)
    model = rust.GraphicalLasso(**params).fit(x)
    assert model.converged_
    assert_allclose(model.precision_, ref.precision_, atol=1e-8)
    # The reference stops on the scalar gap alone. Its reported covariance
    # can still have a ~1.5e-6 inverse residual on inactive edges at alpha=.35.
    assert_allclose(model.covariance_, np.linalg.inv(ref.precision_), atol=1e-8)
    assert_allclose(model.score(graph_rows), ref.score(graph_rows), atol=1e-8)
    assert_allclose(model.covariance_ @ model.precision_, np.eye(x.shape[1]), atol=1e-9)
    if alpha:
        assert_allclose(model.costs_[-1], ref.costs_[-1], atol=1e-8)
    pre = clone(model).set_params(covariance="precomputed").fit(np.cov(x.T, bias=True))
    assert_allclose(pre.location_, 0.)
    assert_allclose(pre.precision_, model.precision_, atol=1e-8)


@pytest.mark.parametrize("grid", [[.03, .12, .2, .6], 4])
def test_cross_validation_likelihood_path(graph_rows, grid):
    params = dict(alphas=grid, n_refinements=2, cv=4, tol=1e-9, enet_tol=1e-10, max_iter=300)
    ref = covariance.GraphicalLassoCV(**params).fit(graph_rows)
    model = rust.GraphicalLassoCV(**params).fit(graph_rows)
    assert_allclose(model.alpha_, ref.alpha_)
    for key, expected in ref.cv_results_.items():
        assert_allclose(model.cv_results_[key], expected, atol=1e-8)
    assert_allclose(model.precision_, ref.precision_, atol=1e-8)
