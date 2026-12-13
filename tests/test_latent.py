"""Independent source recovery, posterior expectations and Gaussian scores."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse
from sklearn import decomposition as ref
from sklearn.base import clone

import sklearn_rust as rust


def sensors():
    rng = np.random.default_rng(138)
    signals = np.column_stack((rng.laplace(size=1600), rng.uniform(-2., 2., 1600),
                               rng.choice([-1., 1.], size=1600)))
    x = signals @ rng.normal(size=(3, 6)) + .04 * rng.normal(size=(1600, 6))
    return (x + np.arange(6))[:, ::-1]


@pytest.mark.parametrize("algorithm", ["parallel", "deflation"])
@pytest.mark.parametrize("solver", ["svd", "eigh"])
@pytest.mark.parametrize("whiten", ["unit-variance", "arbitrary-variance"])
@pytest.mark.parametrize("fun", ["logcosh", "exp", "cube"])
def test_separate_sources_and_reconstruct_held_out_sensors(algorithm, solver, whiten, fun):
    x = sensors()
    train, query = x[:1370], x[1370:]
    options = dict(n_components=3, algorithm=algorithm, whiten_solver=solver, whiten=whiten,
                   fun=fun, random_state=52, tol=1e-7, fun_args={"alpha": 1.35})
    model = rust.FastICA(**options)
    expected = ref.FastICA(**options)
    z = model.fit_transform(train)
    target = expected.fit_transform(train)
    assert clone(model).get_params() == options | {"w_init": None, "max_iter": 200}
    assert model.n_iter_ == expected.n_iter_
    assert model.converged_
    assert_allclose(model.whitening_, expected.whitening_, atol=1e-11)
    assert_allclose(z, target, atol=1e-8)
    assert_allclose(model.components_, expected.components_, atol=1e-9)
    assert_allclose(model.mixing_, expected.mixing_, atol=1e-7)
    sources = model.transform(sparse.csr_array(query))
    assert_allclose(sources, expected.transform(query), atol=1e-8)
    assert_allclose(model.inverse_transform(sources),
                    expected.inverse_transform(expected.transform(query)), atol=1e-9)


def test_prewhitened_input_and_rank_checks():
    x = sensors()
    cfg = rust.FastICA(3, random_state=33)
    white = cfg.fit_transform(x)
    init = np.array([[.3, 1., .5], [1., .7, -.4], [-.1, -.8, .4]])
    expected = ref.FastICA(whiten=False, w_init=init).fit(white)
    cfg.set_params(whiten=False, w_init=init, n_components=None).fit(white)
    assert not hasattr(cfg, "mean_")
    assert not hasattr(cfg, "whitening_")
    assert_allclose(cfg.transform(white), expected.transform(white), atol=1e-9)
    assert_allclose(cfg.inverse_transform(cfg.transform(white)), white, atol=1e-11)
    redundant = np.column_stack([x[:, 0], x[:, 0], x[:, 2]])
    assert rust.FastICA(random_state=5).fit_transform(redundant).shape == (len(x), 2)
    for kw in [dict(n_components=3), dict(fun_args={"alpha": .5}), dict(w_init=np.eye(4))]:
        with pytest.raises(ValueError):
            rust.FastICA(**kw).fit(redundant)


@pytest.mark.parametrize("shape", [(571, 7), (203, 29), (38, 81)])
@pytest.mark.parametrize("method", ["lapack", "randomized"])
@pytest.mark.parametrize("rotation", [None, "varimax", "quartimax"])
def test_rotated_gaussian_posteriors_and_log_determinant(shape, method, rotation):
    rng = np.random.default_rng(310)
    n, p = shape
    x = rng.normal(size=(n+18, 3)) @ rng.normal(size=(3, p))
    x += rng.normal(size=x.shape) * np.linspace(.35, .72, p) + np.arange(p)/2
    train, query = x[:n], x[n:]
    options = dict(n_components=3, max_iter=70, tol=1e-3, svd_method=method, iterated_power=2,
                   noise_variance_init=np.linspace(.6, 1.1, p), rotation=rotation, random_state=73)
    model = clone(rust.FactorAnalysis(**options)).fit(train)
    expected = ref.FactorAnalysis(**options).fit(train)
    assert model.n_iter_ == expected.n_iter_
    assert_allclose(model.mean_, expected.mean_, atol=1e-11)
    assert_allclose(model.loglike_, expected.loglike_, atol=2e-7, rtol=1e-10)
    assert_allclose(model.noise_variance_, expected.noise_variance_, atol=2e-8)
    assert_allclose(model.get_covariance(), expected.get_covariance(), atol=2e-8)
    assert_allclose(model.get_precision(), expected.get_precision(), atol=2e-7)
    assert_allclose(model.score_samples(query), expected.score_samples(query), atol=2e-7)
    assert_allclose(model.score(query), expected.score(query), atol=2e-7)
    # Signs of the singular vectors depend on the SVD implementation.
    sign = np.sign((model.components_*expected.components_).sum(axis=1))
    assert_allclose(sign[:, None]*model.components_, expected.components_, atol=1e-7)
    z = model.transform(sparse.csc_matrix(query))
    assert_allclose(z*sign, expected.transform(query), atol=2e-7)
    assert_allclose(model.inverse_transform(z),
                    expected.transform(query) @ expected.components_ + expected.mean_, atol=2e-7)


def test_noise_only_model_and_rejected_refits():
    x = sensors()[:150]
    model = rust.FactorAnalysis(0).fit(x)
    expected = ref.FactorAnalysis(0, svd_method="lapack").fit(x)
    assert_allclose(model.score_samples(x), expected.score_samples(x), atol=1e-9)
    assert_allclose(model.get_precision(), expected.get_precision(), atol=1e-10)
    assert model.transform(x).shape == (len(x), 0)
    before = model.score(x)
    for kwargs in [dict(noise_variance_init=[1., 1.]), dict(rotation="bad"),
                   dict(noise_variance_init=np.zeros(6))]:
        with pytest.raises(ValueError):
            model.set_params(**kwargs).fit(x)
        assert model.score(x) == before
