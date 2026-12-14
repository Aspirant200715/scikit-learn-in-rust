"""Shared fold concurrency settings and unchanged numerical results."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone

import sklearn_rust as rust
from sklearn_rust._base import _parallel_limit


@pytest.mark.parametrize("value,expected", [(None, 2), (-1, 5), (1, 1), (9, 9),
                                            (np.int64(-1), 5), (np.int64(3), 3)])
def test_parallel_limit(value, expected):
    assert _parallel_limit(value, 5) == expected


@pytest.mark.parametrize("value", [0, -2, -1., 1., True, False, np.bool_(True), "2"])
def test_invalid_parallel_limit(value):
    with pytest.raises(ValueError, match="n_jobs"):
        _parallel_limit(value, 5)


@pytest.mark.parametrize("name", ["LassoCV", "ElasticNetCV", "MultiTaskLassoCV",
                                 "MultiTaskElasticNetCV", "LogisticRegressionCV"])
def test_n_jobs_preserves_paths_and_predictions(name):
    rng = np.random.default_rng(318)
    x = rng.normal(size=(48, 4))
    y = x[:, 0] - .4 * x[:, 1]
    options = dict(cv=3, alphas=[1., .1], tol=1e-7, max_iter=500)
    if name.startswith("MultiTask"):
        y = np.column_stack([y, -2 * y])
    elif name == "LogisticRegressionCV":
        y = np.where(y > 0, "yes", "no")
    estimator = getattr(rust, name)
    serial = estimator(n_jobs=1, **options).fit(x, y)
    path = "scores_" if name == "LogisticRegressionCV" else "mse_path_"
    for n_jobs in [None, -1, 2, 10, np.int64(1)]:
        model = estimator(n_jobs=n_jobs, **options).fit(x, y)
        assert clone(model).get_params() == model.get_params()
        assert_array_equal(getattr(model, path), getattr(serial, path))
        assert_array_equal(model.coef_, serial.coef_)
        assert_array_equal(model.predict(x), serial.predict(x))
    for invalid in [0, -2, True, -1.]:
        with pytest.raises(ValueError, match="n_jobs"):
            estimator(n_jobs=invalid, **options).fit(x, y)


def test_logistic_parallel_folds_compatibility_and_conflict():
    x = np.arange(24, dtype=float).reshape(12, 2)
    y = np.tile(["yes", "no"], 6)
    options = dict(cv=3, alphas=[1.])
    old = rust.LogisticRegressionCV(parallel_folds=1, **options).fit(x, y)
    new = rust.LogisticRegressionCV(n_jobs=1, **options).fit(x, y)
    assert_array_equal(old.scores_, new.scores_)
    assert_array_equal(old.coefs_paths_, new.coefs_paths_)
    assert clone(old).parallel_folds == 1
    assert clone(new).n_jobs == 1
    with pytest.raises(ValueError, match="only one"):
        old.set_params(n_jobs=2).fit(x, y)
    for invalid in [0, -1, True, 1.]:
        with pytest.raises(ValueError, match="parallel_folds"):
            rust.LogisticRegressionCV(parallel_folds=invalid, **options).fit(x, y)
