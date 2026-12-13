"""Check seeded maps, explicit kernels and held-out transforms against sklearn."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import kernel_approximation as maps
from sklearn.base import clone
from sklearn.preprocessing import KernelCenterer

import sklearn_rust as rust


@pytest.fixture
def rows():
    rng = np.random.default_rng(71)
    x = rng.normal(size=(811, 11))
    x[rng.uniform(size=x.shape) < .72] = 0.
    return x[:180, ::-1], x[180:, ::-1]


def test_centerer_applies_training_mean_to_test_kernel(rows):
    x, q = rows
    train, test = x @ x.T, q @ x.T
    model = rust.KernelCenterer().fit(train)
    ref = KernelCenterer().fit(train)
    assert_allclose(model.K_fit_rows_, ref.K_fit_rows_, atol=1e-14)
    assert_allclose(model.K_fit_all_, ref.K_fit_all_, atol=1e-14)
    assert_allclose(model.transform(test), (q-x.mean(0)) @ (x-x.mean(0)).T, atol=1e-13)
    with pytest.raises(ValueError):
        model.fit(test)


@pytest.mark.parametrize("name,params", [
    ("RBFSampler", {"gamma": "scale"}),
    ("RBFSampler", {"gamma": .7}),
    ("SkewedChi2Sampler", {"skewedness": .35}),
    ("PolynomialCountSketch", {"degree": 3, "gamma": .8, "coef0": 1.5}),
    ("PolynomialCountSketch", {"degree": 2, "gamma": .5}),
])
def test_seeded_random_maps_and_sparse_inputs(rows, name, params):
    x, q = rows
    if name == "SkewedChi2Sampler":
        x, q = abs(x), abs(q)
    args = dict(n_components=97, random_state=219, **params)
    ref = getattr(maps, name)(**args).fit(x)
    expected = ref.transform(q)
    for make in (np.asarray, sparse.csr_matrix):
        model = getattr(rust, name)(**args).fit(make(x))
        assert clone(model).get_params() == model.get_params()
        assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
        if name == "PolynomialCountSketch":
            assert_array_equal(model.indexHash_, ref.indexHash_)
            assert_array_equal(model.bitHash_, ref.bitHash_)
        else:
            assert_allclose(model.random_weights_, ref.random_weights_, atol=1e-13)
            assert_allclose(model.random_offset_, ref.random_offset_, atol=1e-13)
        assert_allclose(model.transform(make(q)), expected, atol=1e-11)
        with pytest.raises(ValueError):
            model.transform(q[:, 1:])


@pytest.mark.parametrize("steps,interval", [(1, None), (2, None), (3, None), (5, .27)])
def test_nonnegative_histograms_stay_sparse(rows, steps, interval):
    x = abs(rows[0])
    args = dict(sample_steps=steps, sample_interval=interval)
    ref = maps.AdditiveChi2Sampler(**args).fit(x)
    model = rust.AdditiveChi2Sampler(**args)
    z = model.fit_transform(sparse.csr_matrix(x))
    assert z.format == "csr" and z.has_canonical_format
    assert_allclose(z.toarray(), ref.transform(x), atol=1e-13)
    assert_allclose(model.transform(x), z.toarray(), atol=1e-13)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    with pytest.raises(ValueError):
        model.transform(-x)
