"""Compare complete stratified paths and refits with scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.base import clone
from sklearn.linear_model import LogisticRegressionCV as Reference
from sklearn.metrics import log_loss

import sklearn_rust as rust


def problem(multiclass):
    rng = np.random.default_rng(374)
    x = rng.normal(size=(159, 16))[:, ::2]
    x[abs(x) < .6] = 0.
    margins = x[:, 0] - .8 * x[:, 1] + rng.normal(size=len(x))
    y = np.where(margins > .35, "green", "blue")
    if multiclass:
        y[x[:, 3] + rng.normal(size=len(x)) > .9] = "red"
    return x, y, rng.uniform(.2, 3., len(x))


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("score", ["accuracy", "neg_log_loss"])
@pytest.mark.parametrize("refit", [False, True])
def test_logistic_validation(multi, score, refit):
    x, y, w = problem(multi)
    opts = dict(alphas=(50., 5., .5, .05), cv=4, scoring=score, refit=refit,
                max_iter=500, tol=1e-9, class_weight="balanced", fit_intercept=refit)
    ref = Reference(solver="lbfgs", **opts).fit(x, y, sample_weight=w)
    for design in [x, sparse.csr_array(x)]:
        model = rust.LogisticRegressionCV(**opts).fit(design, y, sample_weight=w)
        assert clone(model).get_params() == model.get_params()
        assert_allclose(model.alphas_, ref.alphas_)
        assert_allclose(model.alpha_, ref.alpha_)
        assert_allclose(model.scores_, ref.scores_, atol=3e-6)
        assert_allclose(model.coefs_paths_, ref.coefs_paths_, atol=2e-5)
        assert model.n_iter_.shape == ref.n_iter_.shape
        assert_allclose(model.coef_, ref.coef_, atol=1e-5)
        assert_allclose(model.intercept_, ref.intercept_, atol=1e-5)
        assert_allclose(model.predict_proba(design), ref.predict_proba(x), atol=1e-5)
        assert_array_equal(model.predict(design), ref.predict(x))
        if score == "neg_log_loss":
            expected = -log_loss(y, ref.predict_proba(x), sample_weight=w)
        else:
            expected = np.average(ref.predict(x) == y, weights=w)
        assert_allclose(model.score(design, y, sample_weight=w), expected, atol=1e-6)


def test_logistic_elastic_net_against_newton_coordinate_descent():
    x, y, w = problem(False)
    opts = dict(alphas=(16., 4., 1.), l1_ratios=(.25, .75, 1.), scoring="neg_log_loss",
                cv=3, max_iter=800, tol=1e-8)
    ref = Reference(solver="newton-cd", **opts).fit(x, y, sample_weight=w)
    model = rust.LogisticRegressionCV(**opts).fit(sparse.csr_matrix(x), y, sample_weight=w)
    assert_allclose(model.scores_, ref.scores_, atol=2e-5)
    assert_allclose(model.alpha_, ref.alpha_)
    assert_allclose(model.l1_ratio_, ref.l1_ratio_)
    assert_allclose(model.coef_, ref.coef_, atol=3e-5)
    assert_allclose(model.coefs_paths_, ref.coefs_paths_, atol=3e-5)


def test_log_grid_and_low_memory_fit():
    x, y, w = problem(False)
    m = rust.LogisticRegressionCV(alphas=5, cv=3, store_paths=False, parallel_folds=1)
    m.fit(x, y, sample_weight=w)
    assert_allclose(m.alphas_, np.logspace(4, -4, 5))
    assert m.coefs_paths_ is None and m.scores_.shape == (3, 1, 5)
    before = m.predict(x)
    with pytest.raises(ValueError):
        m.fit(x, y, sample_weight=np.zeros_like(w))
    assert_array_equal(m.predict(x), before)
    with pytest.raises(ValueError):
        m.score(x, ["unknown"] * len(x))
