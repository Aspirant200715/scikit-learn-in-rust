"""Compare the Rust masked-distance search with an independent pairwise implementation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn import impute
from sklearn.metrics.pairwise import nan_euclidean_distances

import sklearn_rust as rust


def masked_rows():
    rng = np.random.RandomState(672)
    x = rng.normal(size=(84, 9))
    x[rng.uniform(size=x.shape) < .26] = np.nan
    x[:60, -1] = np.nan
    x[-1] = np.nan
    return x[:60, ::-1], x[60:, ::-1]


@pytest.mark.parametrize("weights", ["uniform", "distance"])
@pytest.mark.parametrize("k", [1, 5, 200])
@pytest.mark.parametrize("keep", [False, True])
def test_donors_per_feature_and_empty_columns(weights, k, keep):
    train, query = masked_rows()
    opts = dict(weights=weights, n_neighbors=k, keep_empty_features=keep, add_indicator=True)
    ours = rust.KNNImputer(**opts).fit(train)
    ref = impute.KNNImputer(**opts).fit(train)
    assert_array_equal(ours.indicator_.features_, ref.indicator_.features_)
    assert_allclose(ours.transform(query), ref.transform(query), atol=1e-11, rtol=1e-10)
    assert_allclose(ours.transform(query[:1]), ours.transform(query)[:1])


def test_nan_distances_and_zero_distance_matches():
    train, query = masked_rows()
    assert_allclose(rust.metrics.nan_euclidean_distances(train, query),
                    nan_euclidean_distances(train, query), atol=1e-11)
    x = [[1, 2], [1, 4], [2, 400], [np.nan, 30]]
    q = [[1, np.nan], [np.nan, np.nan]]
    model = rust.KNNImputer(weights="distance")
    assert_allclose(model.fit(x).transform(q), impute.KNNImputer(weights="distance").fit(x).transform(q))
    with pytest.raises(ValueError):
        model.transform([[1, np.inf]])


@pytest.mark.parametrize("features", ["missing-only", "all"])
@pytest.mark.parametrize("strict", [False, True])
def test_indicator_schema(features, strict):
    opts = dict(features=features, error_on_new=strict)
    x = [[1, np.nan, 2], [2, 3, 4]]
    q = [[np.nan, 7, 3]]
    ours = rust.MissingIndicator(**opts).fit(x)
    ref = impute.MissingIndicator(**opts).fit(x)
    assert_array_equal(ours.features_, ref.features_)
    assert_array_equal(ours.transform(x), ref.transform(x), strict=True)
    if features == "missing-only" and strict:
        with pytest.raises(ValueError):
            ours.transform(q)
    else:
        assert_array_equal(ours.transform(q), ref.transform(q), strict=True)
