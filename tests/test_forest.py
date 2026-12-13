"""Exact unbagged limits and independent held-out checks for seeded tree ensembles."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import ensemble
from sklearn.base import clone
from sklearn.datasets import load_digits, make_friedman1
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split

import sklearn_rust as rust


@pytest.mark.parametrize("name", ["RandomForestClassifier", "ExtraTreesClassifier"])
def test_forests_on_digits(name):
    x, y = load_digits(return_X_y=True)
    train, test, labels, truth = train_test_split(
        x, y.astype(str), test_size=.25, random_state=125, stratify=y)
    model = getattr(rust, name)(40, random_state=125).fit(train, labels)
    ref = getattr(ensemble, name)(40, random_state=125).fit(train, labels)
    assert model.apply(test).shape == (len(test), 40)
    assert_array_equal(model.classes_, ref.classes_)
    assert_allclose(model.predict_proba(test).sum(axis=1), 1.)
    assert_allclose(np.exp(model.predict_log_proba(test)), model.predict_proba(test))
    assert_allclose(model.feature_importances_.sum(), 1.)
    # The Rust and NumPy generators differ. Compare task quality on the same split.
    assert model.score(test, truth) > .93
    assert abs(model.score(test, truth) - ref.score(test, truth)) < .04
    repeated = clone(model).fit(train, labels)
    assert_array_equal(model.apply(test), repeated.apply(test))


@pytest.mark.parametrize("name", ["RandomForestRegressor", "ExtraTreesRegressor"])
def test_nonlinear_regression(name):
    x, y = make_friedman1(n_samples=1300, noise=.2, random_state=234)
    model = getattr(rust, name)(40, random_state=123).fit(x[:1000], y[:1000])
    ref = getattr(ensemble, name)(40, random_state=123).fit(x[:1000], y[:1000])
    score = model.score(x[1000:], y[1000:])
    assert score > .85 and abs(score-ref.score(x[1000:], y[1000:])) < .05
    assert model.feature_importances_[:5].sum() > .9


def test_without_bootstrap_or_feature_sampling_forests_match_cart():
    x = np.arange(51.)[:, None]
    y = np.sin(x[:, 0]/6)
    w = np.linspace(.2, 2., len(x))
    params = dict(n_estimators=5, max_depth=3, bootstrap=False, random_state=17)
    model = rust.RandomForestRegressor(**params).fit(x, y, sample_weight=w)
    ref = ensemble.RandomForestRegressor(**params).fit(x, y, sample_weight=w)
    assert_allclose(model.predict(x + .13), ref.predict(x + .13))
    assert_array_equal(model.apply(x), ref.apply(x))


def test_out_of_bag_predictions_and_refit():
    x = np.arange(150.)[:, None]
    labels = np.where(x[:, 0] > 70, "a", "b")
    y = np.sin(x[:, 0]/6)
    params = dict(n_estimators=60, max_samples=.8, oob_score=True, random_state=71)
    model = rust.RandomForestClassifier(**params).fit(x, labels)
    assert np.all(model.oob_counts_ > 0)
    p = model.oob_decision_function_
    assert_allclose(p.sum(axis=1), 1.)
    assert model.oob_score_ == accuracy_score(labels, model.classes_[p.argmax(1)])
    fit = rust.ExtraTreesRegressor(bootstrap=True, **params).fit(x, y)
    assert_allclose(fit.oob_score_, r2_score(y, fit.oob_prediction_))
    assert fit.oob_score_ > .95
    fit.set_params(oob_score=False).fit(x, y)
    assert not hasattr(fit, "oob_prediction_")
    with pytest.raises(ValueError):
        fit.set_params(bootstrap=False).fit(x, y)
    assert fit.predict(x).shape == y.shape


def test_weighted_draws_and_missing_oob_rows():
    x = [[0], [1], [2]]
    params = dict(n_estimators=8, max_samples=1., random_state=0)
    with pytest.warns(RuntimeWarning, match="no out-of-bag"):
        model = rust.RandomForestClassifier(oob_score=True, **params).fit(
            x, ["a", "b", "c"], sample_weight=[0, 8, 0])
    assert_array_equal(model.oob_counts_, [8, 0, 8])
    assert_array_equal(model.predict_proba(x), [[0, 1, 0]]*3)
