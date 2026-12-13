"""Compare cross-fitting, category statistics and new-row inference."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder as Reference

from sklearn_rust import TargetEncoder


@pytest.mark.parametrize("kind", ["continuous", "binary", "multiclass"])
@pytest.mark.parametrize("smooth", ["auto", 0., 5.2])
@pytest.mark.parametrize("shuffle", [True, False])
def test_training_and_inference(kind, smooth, shuffle):
    rng = np.random.default_rng(75)
    x = rng.integers(0, 18, size=(133, 3)).astype(float)
    x[::7, 0] = np.nan
    x[:, 1] %= 3
    x[:, 2] = np.arange(len(x))
    if kind == "continuous":
        y = rng.normal(4, 1.1, len(x))
    else:
        y = rng.choice(["tea", "pear", "milk", "bread"][:2 if kind == "binary" else 4], len(x))
    cfg = dict(cv=4, smooth=smooth, shuffle=shuffle, random_state=723 if shuffle else None)
    model, ref = clone(TargetEncoder(**cfg)), Reference(**cfg)
    z, expected = model.fit_transform(x, y), ref.fit_transform(x, y)
    assert model.target_type_ == ref.target_type_ == kind
    assert_array_equal(model.classes_, ref.classes_)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert_allclose(model.target_mean_, ref.target_mean_, atol=1e-13)
    for a, b in zip(model.categories_, ref.categories_, strict=True):
        assert_array_equal(a, b)
    for a, b in zip(model.encodings_, ref.encodings_, strict=True):
        assert_allclose(a, b, atol=1e-13)
    assert_allclose(z, expected, atol=1e-12)
    query = np.vstack((x[::11], [np.nan, 15, 200]))
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-12)
    assert_allclose(model.fit(x, y).transform(x), ref.fit(x, y).transform(x), atol=1e-12)


@pytest.mark.parametrize("categories", ["auto", [["cc", "bb", "aa", "dd"], ["w", "x", "y", "z"]]])
def test_object_categories_and_external_splitter(categories):
    x = np.asarray([["bb", "x"], ["cc", "w"], ["bb", "y"], ["aa", "w"]] * 5, dtype=object)
    y = np.arange(len(x)) % 7
    cfg = dict(categories=categories, target_type="continuous", smooth=3.,
               cv=KFold(5, shuffle=True, random_state=61))
    model, ref = TargetEncoder(**cfg), Reference(**cfg)
    assert_allclose(model.fit_transform(x, y), ref.fit_transform(x, y), atol=1e-13)
    for a, b in zip(model.categories_, ref.categories_, strict=True):
        assert_array_equal(a, b)
    query = [["bb", "w"], ["cc", "z"], ["other", "x"]]
    assert_allclose(model.transform(query), ref.transform(query), atol=1e-13)


def test_missing_objects_and_leakage_guards():
    x = np.array([["red"], [None], [np.nan], ["red"], [np.nan], [None]], dtype=object)
    y = np.array([3., 2., 7., 5., 9., 4.])
    cfg = dict(target_type="continuous", smooth=0., cv=2, shuffle=False)
    model, ref = TargetEncoder(**cfg), Reference(**cfg)
    assert_allclose(model.fit_transform(x, y), ref.fit_transform(x, y))
    assert_allclose(model.transform(x), ref.transform(x))

    class Overlap:
        def split(self, X, y):
            yield np.arange(3), np.arange(3, 6)
            yield np.arange(4, 6), np.arange(4)

    with pytest.raises(ValueError):
        TargetEncoder(cv=Overlap()).fit_transform(x, y)
    with pytest.raises(ValueError):
        TargetEncoder(smooth=-1).fit(x, y)
