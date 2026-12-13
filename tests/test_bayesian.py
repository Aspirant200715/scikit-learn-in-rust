"""Predictive distributions and evidence histories against scikit-learn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import linear_model
from sklearn.base import clone
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

import sklearn_rust as rust


def compare(model, reference, query, *, wide_ard=False):
    assert model.n_iter_ == reference.n_iter_
    assert clone(model).get_params() == model.get_params()
    # In the wide ARD case scipy's Woodbury pseudoinverse subtracts
    # nearly equal matrices before applying the posterior to y. Rust solves
    # the dual system directly. Check the primal equation independently below.
    atol = 1e-5 if wide_ard else 2e-8
    rtol = 1e-5 if wide_ard else 2e-7
    assert_allclose(model.coef_, reference.coef_, atol=atol, rtol=rtol)
    assert_allclose(model.intercept_, reference.intercept_, atol=atol)
    assert_allclose(model.alpha_, reference.alpha_, rtol=rtol)
    assert_allclose(model.lambda_, reference.lambda_, atol=atol, rtol=max(rtol, 2e-6))
    assert_allclose(model.sigma_, reference.sigma_, atol=atol, rtol=max(rtol, 2e-6))
    assert_allclose(model.scores_, reference.scores_, atol=max(atol, 2e-6), rtol=rtol)
    assert_allclose(model.predict(query, return_std=True),
                    reference.predict(query, return_std=True), atol=atol, rtol=rtol)


@pytest.mark.parametrize("name", ["BayesianRidge", "ARDRegression"])
@pytest.mark.parametrize("shape", [(117, 9), (14, 37)])
@pytest.mark.parametrize("intercept", [True, False])
def test_evidence_and_uncertainty(name, shape, intercept):
    n, p = shape
    rng = np.random.default_rng(629)
    x = rng.normal(size=(n, p))[:, ::-1]
    query = rng.normal(size=(19, p))
    y = 1.4*x[:, 1] - 2.1*x[:, 4] + .4*rng.normal(size=n) + int(intercept)
    opts = dict(max_iter=23, fit_intercept=intercept, compute_score=True,
                lambda_1=2e-5, lambda_2=1e-4, alpha_1=3e-4, alpha_2=1e-4)
    if name == "BayesianRidge":
        opts.update(alpha_init=2., lambda_init=.7)
    model = getattr(rust, name)(**opts).fit(x, y)
    # NumPy's Accelerate slogdet can set spurious FP flags. Check every
    # returned likelihood explicitly, including the wide ARD case.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        reference = getattr(linear_model, name)(**opts).fit(x, y)
    assert np.isfinite(reference.scores_).all()
    wide_ard = name == "ARDRegression" and n < p
    if wide_ard:
        centered = x - model.X_offset_
        z = y-y.mean() if intercept else y
        lhs = centered.T @ centered + np.diag(model.lambda_ / model.alpha_)
        direct = np.linalg.solve(lhs, centered.T @ z)
        assert_allclose(model.coef_, direct, atol=2e-10, rtol=2e-9)
    compare(model, reference, query, wide_ard=wide_ard)


@pytest.mark.parametrize("name", ["BayesianRidge", "ARDRegression"])
def test_held_out_diabetes(name):
    x, test, y, _ = train_test_split(*load_diabetes(return_X_y=True), random_state=48)
    model = getattr(rust, name)().fit(x, y)
    reference = getattr(linear_model, name)().fit(x, y)
    compare(model, reference, test)


def test_weights_and_rank_deficiency():
    x = np.array([[1., 2.], [2., 4.], [3., 6.], [-3., -6.], [7., 14.]])
    y, w = [1., 3., 4., 100., 6.], [1., 2.5, 3., 0., .25]
    ours = rust.BayesianRidge(compute_score=True).fit(x, y, sample_weight=w)
    ref = linear_model.BayesianRidge(compute_score=True).fit(x, y, sample_weight=w)
    compare(ours, ref, x+3)
    with pytest.raises(ValueError):
        ours.fit(x, y, sample_weight=np.zeros(5))
    assert_allclose(ours.predict(x), ref.predict(x))


@pytest.mark.parametrize("threshold", [.01, 150, 1e4])
def test_ard_pruning_and_predictive_noise(threshold):
    rng = np.random.RandomState(47)
    x = rng.normal(size=(150, 24))
    y = .4*x[:, 3] + .6*x[:, 16] + rng.normal(scale=.07, size=len(x))
    opts = dict(compute_score=True, threshold_lambda=threshold)
    ours = rust.ARDRegression(**opts).fit(x, y)
    ref = linear_model.ARDRegression(**opts).fit(x, y)
    assert_array_equal(ours.coef_ == 0, ref.coef_ == 0)
    compare(ours, ref, x[:7])
