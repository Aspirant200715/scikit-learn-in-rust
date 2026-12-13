"""Ridge validation against an independent solver, including per-row errors."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import linear_model as ref
from sklearn.base import clone
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

import sklearn_rust as rust


def data(n, p):
    rng = np.random.default_rng(473)
    x = rng.normal(size=(n, 2 * p))[:, ::2]
    x[np.abs(x) < .6] = 0.
    x[:, 2] = 2.5 * x[:, 1]
    y = np.column_stack((3 + 2 * x[:, 0] + .1 * rng.normal(size=n), rng.normal(size=n)))
    return x, y, rng.uniform(.1, 3., size=n)


@pytest.mark.parametrize("dims", [(301, 9), (15, 60)])
@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("mode", ["single", "shared", "per_target"])
def test_weighted_ridge_and_deleted_errors(dims, intercept, mode):
    x, y, w = data(*dims)
    if mode == "single":
        y = y[:, 0]
    args = dict(alphas=(.15, 3., 85., 1800.), fit_intercept=intercept, cv=None,
                store_cv_results=True, alpha_per_target=mode == "per_target")
    expected = ref.RidgeCV(**args).fit(x, y, sample_weight=w)
    fixed = ref.Ridge(alpha=3., fit_intercept=intercept).fit(x, y, sample_weight=w)
    for design in [x, sparse.csr_matrix(x)]:
        model = rust.RidgeCV(**args).fit(design, y, sample_weight=w)
        assert clone(model).get_params() == args
        assert_allclose(model.alpha_, expected.alpha_)
        assert_allclose(model.best_score_, expected.best_score_, atol=1e-8)
        assert_allclose(model.cv_results_, expected.cv_results_, atol=2e-8)
        direct = rust.Ridge(alpha=3., fit_intercept=intercept).fit(design, y, sample_weight=w)
        for fit, control in [(model, expected), (direct, fixed)]:
            assert_allclose(fit.coef_, control.coef_, atol=2e-8)
            assert_allclose(fit.intercept_, control.intercept_, atol=2e-8)
            assert_allclose(fit.predict(design), control.predict(x), atol=1e-7)


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("cv", [None, 4])
@pytest.mark.parametrize("weights", [None, "balanced", {"green": 2.3}])
def test_ridge_class_weights_margins_and_folds(classes, cv, weights):
    x, y, w = data(141, 11)
    labels = np.where(y[:, 0] >= 3.3, "green", "blue")
    if classes == 3:
        labels[x[:, 3] > 1.] = "red"
    args = dict(class_weight=weights, fit_intercept=weights is not None)
    grid = dict(alphas=(.3, 7., 173.), cv=cv, store_cv_results=cv is None, **args)
    expected = ref.RidgeClassifierCV(**grid).fit(x, labels, sample_weight=w)
    fixed = ref.RidgeClassifier(**args).fit(x, labels, sample_weight=w)
    for design in [x, sparse.csc_array(x)]:
        fit = rust.RidgeClassifierCV(**grid).fit(design, labels, sample_weight=w)
        assert clone(fit).get_params() == grid
        assert_allclose(fit.alpha_, expected.alpha_)
        assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
        if cv is None:
            assert_allclose(fit.cv_results_, expected.cv_results_, atol=1e-8)
        else:
            assert not hasattr(fit, "cv_results_")
        direct = rust.RidgeClassifier(**args).fit(design, labels, sample_weight=w)
        for model, control in [(fit, expected), (direct, fixed)]:
            assert_array_equal(model.classes_, control.classes_)
            assert_array_equal(model.predict(design), control.predict(x))
            assert_allclose(model.decision_function(design), control.decision_function(x), atol=1e-8)
            assert_allclose(model.coef_, np.atleast_2d(control.coef_), atol=1e-8)
            assert_allclose(model.intercept_, control.intercept_, atol=1e-8)


@pytest.mark.parametrize("alpha", [0., .002])
def test_unequal_contiguous_regression_folds_and_refit(alpha):
    x, y, w = data(57, 8)
    if alpha == 0:
        # Cholesky at zero penalty requires a full-rank reference design.
        x = np.delete(x, 2, axis=1)
    args = dict(alphas=(alpha, .01, 3., 740.), cv=5)
    expected = ref.RidgeCV(**args).fit(x, y, sample_weight=w)
    fit = rust.RidgeCV(store_cv_results=True).fit(x, y)
    assert fit.cv_results_.shape == (57, 2, 3)
    fit.set_params(**args, store_cv_results=False).fit(sparse.csr_array(x), y, sample_weight=w)
    assert not hasattr(fit, "cv_results_")
    assert_allclose(fit.alpha_, expected.alpha_)
    assert_allclose(fit.best_score_, expected.best_score_, atol=1e-9)
    assert_allclose(fit.predict(x), expected.predict(x), atol=1e-8)
    for invalid in [dict(cv=1), dict(alphas=[]), dict(alphas=[0.]), dict(cv=3, alpha_per_target=True)]:
        with pytest.raises(ValueError):
            rust.RidgeCV(**invalid).fit(x, y)


def test_zero_penalty_on_singular_folds_uses_minimum_norm():
    x, y, w = data(57, 8)
    scores = []
    for train, test in KFold(5).split(x):
        fit = ref.LinearRegression().fit(x[train], y[train], sample_weight=w[train])
        scores.append(r2_score(y[test], fit.predict(x[test]), sample_weight=w[test]))
    for design in [x, sparse.csr_array(x)]:
        model = rust.RidgeCV(alphas=[0.], cv=5).fit(design, y, sample_weight=w)
        assert_allclose(model.best_score_, np.mean(scores), atol=1e-9)
