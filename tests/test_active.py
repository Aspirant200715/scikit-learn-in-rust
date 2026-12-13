"""Independent comparisons for sparse least-squares paths and model selection."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import linear_model as ref
from sklearn.base import clone

from sklearn_rust import linear_model as rust


@pytest.fixture
def data():
    rng = np.random.default_rng(503)
    x = rng.normal(size=(129, 34))[:, ::2]
    x[x < .4] = 0.
    x[:, 7] += .45 * x[:, 2]
    y = x[:, [2, 4, 6]] @ np.array([[1.5, -1.], [2., .5], [-.8, .1]])
    y += [1.2, -.6] + .19 * rng.normal(size=y.shape)
    return x, y


@pytest.mark.parametrize("name,options", [
    ("OrthogonalMatchingPursuit", {}),
    ("OrthogonalMatchingPursuit", dict(n_nonzero_coefs=5)),
    ("OrthogonalMatchingPursuit", dict(tol=12.)),
    ("Lars", dict(n_nonzero_coefs=6)),
    ("LassoLars", dict(alpha=.045)),
    ("LassoLars", dict(alpha=.08, positive=True)),
])
@pytest.mark.parametrize("multi", [False, True])
def test_independent_targets_and_support(data, name, options, multi):
    x, y = data
    if not multi:
        y = y[:, 0]
    reference = getattr(ref, name)(**options).fit(x[:-20], y[:-20])
    for features in [x[:-20], sparse.csr_matrix(x[:-20])]:
        fit = getattr(rust, name)(**options).fit(features, y[:-20])
        assert clone(fit).get_params() == fit.get_params()
        assert fit.n_iter_ == reference.n_iter_
        assert_allclose(fit.coef_, reference.coef_, atol=2e-11)
        assert_allclose(fit.intercept_, reference.intercept_, atol=2e-11)
        assert_allclose(fit.predict(sparse.csc_array(x[-20:])), reference.predict(x[-20:]), atol=2e-11)
        if name.startswith("Orthogonal"):
            assert fit.n_nonzero_coefs_ == reference.n_nonzero_coefs_
        else:
            assert fit.active_ == reference.active_
            for attr in ["alphas_", "coef_path_"]:
                a, b = getattr(fit, attr), getattr(reference, attr)
                for actual, expected in zip(a, b) if multi else [(a, b)]:
                    assert_allclose(actual, expected, atol=2e-11)


@pytest.mark.parametrize("name,options", [
    ("OrthogonalMatchingPursuitCV", dict(max_iter=8)),
    ("LarsCV", dict(max_n_alphas=17)),
    ("LassoLarsCV", {}),
    ("LassoLarsIC", dict(criterion="bic")),
    ("LassoLarsIC", dict(criterion="aic", noise_variance=.08)),
])
@pytest.mark.parametrize("intercept", [True, False])
def test_selection_and_refit(data, name, options, intercept):
    x, y = data
    y = y[:, 0]
    args = dict(options, fit_intercept=intercept)
    if name.endswith("CV"):
        args["cv"] = 4
    expected = getattr(ref, name)(**args).fit(x, y)
    fit = getattr(rust, name)(**args).fit(sparse.csr_array(x), y)
    assert clone(fit).get_params() == fit.get_params()
    if name.startswith("Orthogonal"):
        assert fit.n_nonzero_coefs_ == expected.n_nonzero_coefs_
    else:
        attrs = ["cv_alphas_", "mse_path_", "coef_path_"] if name.endswith("CV") else [
            "criterion_", "noise_variance_"]
        for attr in ["alpha_", "alphas_"] + attrs:
            assert_allclose(getattr(fit, attr), getattr(expected, attr), rtol=1e-9, atol=2e-11)
    assert_allclose(fit.coef_, expected.coef_, atol=2e-11)
    assert_allclose(fit.predict(x), expected.predict(x), atol=2e-11)


def test_functional_paths_drop_rejoin_and_refit(data):
    x = np.array([[-3., -1.], [-1., -1.], [1., 1.], [3., 1.]])
    y = np.array([-.2, -1.4, 1.4, .2])
    for return_path in (True, False):
        args = dict(method="lasso", return_path=return_path, return_n_iter=True)
        for a, b in zip(rust.lars_path(x, y, **args), ref.lars_path(x, y, **args)):
            assert_allclose(a, b, atol=2e-13)
    model = rust.LassoLars(alpha=.1).fit(x, y)
    assert model.coef_path_.shape == (2, 5)
    model.set_params(fit_path=False).fit(x, y)
    assert not hasattr(model, "coef_path_")
    x, y = data
    args = dict(n_nonzero_coefs=7, return_path=True, return_n_iter=True)
    expected, steps = ref.orthogonal_mp(x, y, **args)
    actual, n = rust.orthogonal_mp(sparse.csr_matrix(x), y, **args)
    assert n == steps
    assert_allclose(actual, expected, atol=2e-12)


def test_invalid_selection_or_failed_refit(data):
    x, y = data
    for model in [rust.LarsCV(), rust.LassoLarsIC(), rust.OrthogonalMatchingPursuitCV()]:
        model.fit(x, y[:, 0])
        pred = model.predict(x)
        with pytest.raises(ValueError):
            model.fit(x, y)
        assert_allclose(model.predict(x), pred)
    for model in [rust.LassoLarsIC(criterion="other"), rust.LassoLarsIC(noise_variance=0.),
                  rust.OrthogonalMatchingPursuit(tol=-1.), rust.LarsCV(cv=1)]:
        with pytest.raises(ValueError):
            model.fit(x, y[:, 0])
