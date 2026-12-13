"""Independent optimization and held-out prediction checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import linear_model
from sklearn.base import clone

import sklearn_rust as rust


@pytest.fixture
def regression():
    rng = np.random.default_rng(331)
    x = rng.normal(size=(500, 28))
    x[x < 0.75] = 0
    x[:, 0] = 4
    x[:, 2] = x[:, 1] + 0.2*x[:, 2]
    y = 0.8 + x[:, 1]*2 - x[:, 4]*3 + 0.02*rng.normal(size=len(x))
    return x[:-50], y[:-50], x[-50:]


@pytest.mark.parametrize("name,kw", [
    ("Lasso", {}),
    ("ElasticNet", {"l1_ratio": 0.25}),
    ("ElasticNet", {"fit_intercept": False, "l1_ratio": 0.9}),
    ("ElasticNet", {"positive": True}),
])
@pytest.mark.parametrize("compressed", [False, True])
def test_coordinate_fit_and_duality_gap(regression, name, kw, compressed):
    x, y, query = regression
    opts = dict(alpha=0.04, max_iter=5000, tol=1e-10, **kw)
    model = getattr(rust, name)(**opts).fit(sparse.csr_array(x) if compressed else x, y)
    ref = getattr(linear_model, name)(**opts).fit(x, y)
    assert model.converged_ and 0 <= model.dual_gap_ <= opts["tol"] * np.mean(y**2)
    assert clone(model).get_params() == model.get_params()
    assert_allclose(model.coef_, ref.coef_, atol=1e-8)
    assert_allclose(model.intercept_, ref.intercept_, atol=1e-9)
    assert_allclose(model.predict(sparse.csc_matrix(query)), ref.predict(query), atol=1e-8)


def test_matching_ridge_objective_and_failed_refit(regression):
    x, y, test = regression
    fit = rust.ElasticNet(0.2, l1_ratio=0, tol=1e-12).fit(x, y)
    # The elastic-net loss divides by n; the ridge loss does not.
    ref = linear_model.Ridge(alpha=0.2 * len(x)).fit(x, y)
    assert_allclose(fit.predict(test), ref.predict(test), atol=1e-9)
    with pytest.raises(ValueError):
        fit.set_params(alpha=-1).fit(x, y)
    assert_allclose(fit.predict(test), ref.predict(test), atol=1e-9)
    with pytest.warns(RuntimeWarning, match="dual gap"):
        stopped = rust.Lasso(0.02, max_iter=1).fit(x, y)
    assert stopped.n_iter_ == 1 and not stopped.converged_


def test_sparse_linear_prediction_after_dense_fit(regression):
    x, y, test = regression
    for estimator in (rust.Ridge(), rust.LinearRegression()):
        estimator.fit(x, y)
        assert_allclose(estimator.predict(sparse.csr_matrix(test)), estimator.predict(test), atol=1e-11)
