"""Density connectivity, including core, border and noise assignments."""
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from sklearn.base import clone
from sklearn.cluster import DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

import sklearn_rust as rust


@pytest.mark.parametrize("weighted", [True, False])
def test_dbscan_nonconvex_partition_and_outliers(weighted):
    x, _ = make_moons(n_samples=900, noise=0.045, random_state=201)
    x = np.vstack([x, x[:5], [8, 12], [-4, 6]])[::-1, ::-1]
    w = None if not weighted else np.random.default_rng(8).integers(-1, 4, size=len(x))
    kwargs = dict(eps=0.105, min_samples=8)
    model = rust.DBSCAN(**kwargs)
    ref = DBSCAN(**kwargs).fit(x, sample_weight=w)
    pred = model.fit_predict(x, sample_weight=w)
    assert clone(model).get_params() == kwargs
    assert adjusted_rand_score(ref.labels_, pred) == 1
    assert_array_equal(pred == -1, ref.labels_ == -1)
    assert_array_equal(model.core_sample_indices_, ref.core_sample_indices_)
    assert_array_equal(model.components_, ref.components_)
    assert model.n_clusters_ == len(set(ref.labels_) - {-1})


def test_dbscan_border_tie_and_inhibitory_weights():
    x = np.array([[0], [1], [1.5], [1.5], [1.5], [-1], [-1.5], [-1.5], [-1.5]])
    model = rust.DBSCAN(eps=1, min_samples=4)
    ref = DBSCAN(eps=1, min_samples=4)
    for batch in [x, -x, x[::-1]]:
        assert_array_equal(model.fit_predict(batch), ref.fit_predict(batch))
    assert_array_equal(model.fit_predict([[1], [1], [10]], sample_weight=[4, -1, 5]), [-1, -1, 0])
    with pytest.raises(ValueError):
        model.fit(x, sample_weight=[1])
    assert_array_equal(model.labels_, [-1, -1, 0])
    model.fit(x[:1])
    assert model.components_.shape == (0, 1)
    assert model.n_clusters_ == 0
