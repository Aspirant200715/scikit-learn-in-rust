"""Independent optimization, held-out response means and weighted deviances."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import linear_model, metrics
from sklearn.base import clone

import sklearn_rust as rust


def claims():
    rng = np.random.default_rng(917)
    x = rng.normal(size=(492, 12))
    x[np.abs(x) < .8] = 0
    exposure = rng.uniform(.2, 4., len(x))
    exposure[::23] = 0.
    prediction = np.exp(.25 + .47*x[:, 3] - .28*x[:, 9])
    y = rng.gamma(3, prediction/3)
    return x, y, exposure


@pytest.mark.parametrize("name,params", [
    ("PoissonRegressor", {}),
    ("GammaRegressor", {}),
    ("TweedieRegressor", {"power": 0}),
    ("TweedieRegressor", {"power": 0, "link": "log"}),
    ("TweedieRegressor", {"power": 1.5}),
    ("TweedieRegressor", {"power": 1.35}),
    ("TweedieRegressor", {"power": 3}),
    ("TweedieRegressor", {"power": 2, "link": "identity"}),
    ("TweedieRegressor", {"power": -.5, "link": "log"}),
])
@pytest.mark.parametrize("compressed", [False, True])
def test_held_out_fits(name, params, compressed):
    x, y, weights = claims()
    if name == "PoissonRegressor" or params.get("power") == 1.5:
        y = np.round(y)
    if compressed:
        x = sparse.csc_matrix(x)
    opts = dict(alpha=.35, tol=1e-9, max_iter=300, **params)
    if params.get("link") == "identity":
        opts["alpha"] = 2.
    elif compressed:
        opts["fit_intercept"] = False
    ours = getattr(rust, name)(**opts).fit(x[:380], y[:380], sample_weight=weights[:380])
    reference = getattr(linear_model, name)(**opts).fit(x[:380], y[:380], sample_weight=weights[:380])
    assert clone(ours).get_params() == ours.get_params()
    assert_allclose(ours.coef_, reference.coef_, atol=2e-6)
    assert_allclose(ours.intercept_, reference.intercept_, atol=2e-6)
    query = x[380:]
    assert_allclose(ours.predict(query), reference.predict(query), atol=1e-6, rtol=4e-6)
    test = (query, y[380:], weights[380:])
    assert_allclose(ours.score(*test), reference.score(*test), atol=1e-6)
    assert ours.converged_ and ours.gradient_norm_ <= opts["tol"]


@pytest.mark.parametrize("power", [0., 1., 1.5, 2.])
@pytest.mark.parametrize("ratio", [.5, 1.])
def test_orthant_solver_against_newton_coordinate_descent(power, ratio):
    x, y, w = claims()
    x = sparse.csr_matrix(x)
    opts = dict(alpha=.09, power=power, l1_ratio=ratio, max_iter=500, tol=1e-8)
    ours = rust.TweedieRegressor(**opts, warm_start=True).fit(x, y, w)
    ref = linear_model.TweedieRegressor(**opts, solver="newton-cd").fit(x, y, w)
    assert_array_equal(ours.coef_ == 0, ref.coef_ == 0)
    assert_allclose(ours.coef_, ref.coef_, atol=2e-6)
    assert_allclose(ours.predict(x), ref.predict(x), rtol=1e-5, atol=1e-6)
    assert ours.converged_
    ours.fit(x, y, w)
    assert ours.n_iter_ == 0


@pytest.mark.parametrize("power", [-1., 0., 1., 1.2, 1.5, 2., 2.7, 3.])
def test_scores(power):
    y = np.array([.1, .9, 4., 3., 1., 16.])
    if power < 2:
        y[0] = -1. if power <= 0 else 0.
    pred = np.array([.05, 1., 2., 3., 2., 10.])
    w = np.array([1., 3., 0., .5, 2., .7])
    for name in ["mean_tweedie_deviance", "d2_tweedie_score"]:
        opts = dict(sample_weight=w, power=power)
        assert_allclose(getattr(rust.metrics, name)(y, pred, **opts),
                        getattr(metrics, name)(y, pred, **opts), atol=1e-12)
    if power in (1., 2.):
        name = "mean_poisson_deviance" if power == 1 else "mean_gamma_deviance"
        assert_allclose(getattr(rust.metrics, name)(y, pred, sample_weight=w),
                        getattr(metrics, name)(y, pred, sample_weight=w))


def test_invalid_domain_does_not_replace_previous_fit():
    x = [[0.], [1.], [2.]]
    fit = rust.GammaRegressor().fit(x, [1., 2., 4.])
    previous = fit.predict(x)
    with pytest.raises(ValueError):
        fit.fit(x, [0., 2., 4.])
    assert_array_equal(previous, fit.predict(x))
    with pytest.raises(ValueError):
        rust.metrics.mean_poisson_deviance([1., 0.], [1., 0.])
    with pytest.raises(ValueError):
        rust.PoissonRegressor().fit(x, [1., 0., 2.], [1., -1., 1.])
