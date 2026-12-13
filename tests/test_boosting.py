"""Compare each boosting iteration with scikit-learn on unseen rows."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import ensemble
from sklearn.base import clone

import sklearn_rust as rust


@pytest.mark.parametrize("classes", [0, 2, 3])
def test_weighted_gradient_boosting_stages(classes):
    rng = np.random.default_rng(324)
    x = rng.normal(size=(600, 5))
    w = rng.uniform(.2, 2, len(x))
    y = x[:, 0] - .43*x[:, 1] + np.sin(x[:, 2]) + rng.normal(size=len(x))*.6
    if classes:
        y = np.digitize(y, [0] if classes == 2 else [-.6, .8]).astype(str)
    query = rng.normal(size=(120, 5))
    name = "GradientBoostingClassifier" if classes else "GradientBoostingRegressor"
    params = dict(max_depth=2, n_estimators=15, random_state=0, min_samples_leaf=10)
    model = getattr(rust, name)(**params).fit(x, y, sample_weight=w)
    ref = getattr(ensemble, name)(**params).fit(x, y, sample_weight=w)
    assert clone(model).get_params() == model.get_params()
    assert model.n_trees_per_iteration_ == ref.n_trees_per_iteration_
    assert model.n_estimators_ == ref.n_estimators_
    assert_allclose(model.train_score_, ref.train_score_, atol=1e-12)
    assert_allclose(model.feature_importances_, ref.feature_importances_, atol=1e-12)
    assert_array_equal(model.apply(query), ref.apply(query))
    compare = assert_array_equal if classes else assert_allclose
    compare(model.predict(query), ref.predict(query))
    for actual, expected in zip(model.staged_predict(query), ref.staged_predict(query), strict=True):
        compare(actual, expected)
    if classes:
        assert_array_equal(model.classes_, ref.classes_)
        assert_allclose(model.decision_function(query), ref.decision_function(query), atol=1e-12)
        assert_allclose(model.predict_log_proba(query), ref.predict_log_proba(query), atol=1e-12)
        assert_allclose(model.predict_proba(query), ref.predict_proba(query), atol=1e-12)
        for method in ("staged_decision_function", "staged_predict_proba"):
            actual, expected = getattr(model, method)(query), getattr(ref, method)(query)
            for a, b in zip(actual, expected, strict=True):
                assert_allclose(a, b, atol=1e-12)


def test_subsampled_fit_preserves_stages_after_refit():
    x = np.linspace(-2., 2., 200)[:, None]
    y = np.where(np.abs(x[:, 0]) < .6, "near", "far")
    model = rust.GradientBoostingClassifier(subsample=.65, n_estimators=25, random_state=61).fit(x, y)
    assert_allclose(model.oob_improvement_[1:], -np.diff(model.oob_scores_))
    assert model.oob_score_ == model.oob_scores_[-1]
    assert model.score(x, y) > .98
    assert_array_equal(model.oob_scores_, clone(model).fit(x, y).oob_scores_)
    original = model.predict_proba(x)
    seq = model.staged_predict_proba(x)
    first = next(seq)
    first[:] = -1.
    model.set_params(subsample=1.).fit(x, np.arange(len(x)) % 3)
    assert not hasattr(model, "oob_scores_")
    assert_array_equal(list(seq)[-1], original)


def test_zero_init_and_stable_binary_log_probabilities():
    x = [[0], [1], [2], [3]]
    y = [10, 10, 10, 30]
    model = rust.GradientBoostingClassifier(init="zero", n_estimators=1, learning_rate=500).fit(x, y)
    assert_allclose(model.decision_function(x), [-1000., -1000., -1000., 1000.])
    assert np.isfinite(model.predict_log_proba(x)).all()
    with pytest.raises(ValueError):
        model.fit(x, y, sample_weight=[1., 1., 1., 0.])
    assert_array_equal(model.predict(x), y)
    with pytest.raises(ValueError):
        rust.GradientBoostingRegressor(subsample=0.).fit(x, y)
