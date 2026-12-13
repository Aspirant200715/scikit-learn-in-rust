import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.sparse import csr_matrix, issparse
from sklearn import feature_selection as ref
from sklearn.base import clone

from sklearn_rust import feature_selection as rust


@pytest.fixture
def data():
    rng = np.random.default_rng(81)
    x = rng.poisson(.31, size=(387, 73)).astype(float)
    classes = np.where(x[:, 3] > 0, "red", np.where(x[:, 2] > 1, "blue", "green"))
    target = x[:, 4] - .2 * x[:, 11] + rng.normal(size=len(x))
    return x[:, ::-1], classes, target


@pytest.mark.parametrize("name", ["f_regression", "r_regression", "chi2", "f_classif"])
@pytest.mark.parametrize("sparse", [False, True])
def test_column_statistics_match_scipy_tails(data, name, sparse):
    x, classes, target = data
    y = target if "regression" in name else classes
    expected = getattr(ref, name)(x, y)
    actual = getattr(rust, name)(csr_matrix(x) if sparse else x, y)
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name,options", [
    ("SelectKBest", dict(k=7)), ("SelectKBest", dict(k="all")),
    ("SelectPercentile", dict(percentile=11)), ("SelectFpr", dict(alpha=.1)),
    ("SelectFwe", dict(alpha=.1)), ("SelectFdr", dict(alpha=.1)),
    ("GenericUnivariateSelect", dict(mode="fdr", param=.1)),
])
def test_sparse_held_out_selection_and_inverse(data, name, options):
    x, y, _ = data
    train, test = csr_matrix(x[:300]), csr_matrix(x[300:])
    expected = getattr(ref, name)(ref.chi2, **options).fit(train, y[:300])
    model = clone(getattr(rust, name)(rust.chi2, **options)).fit(train, y[:300])
    assert_array_equal(model.get_support(), expected.get_support())
    assert_array_equal(model.get_support(True), expected.get_support(True))
    z = model.transform(test)
    assert issparse(z)
    assert_array_equal(z.toarray(), expected.transform(test).toarray())
    assert_array_equal(model.inverse_transform(z).toarray(),
                       expected.inverse_transform(z).toarray())
    assert_array_equal(model.transform(test.toarray()), z.toarray())


def test_invalid_counts_constants_and_score_only_callbacks():
    x = [[0., 1.], [0., 2.], [0., 3.], [0., 5.]]
    y = [0, 0, 1, 1]
    score, p = rust.f_classif(x, y)
    assert np.isnan(score[0]) and np.isnan(p[0])
    assert_array_equal(rust.SelectKBest(rust.r_regression, k=1).fit(x, y).get_support(), [False, True])
    with pytest.raises(ValueError):
        rust.SelectFdr(rust.r_regression).fit(x, y)
    with pytest.raises(ValueError):
        rust.chi2(-np.asarray(x), y)
