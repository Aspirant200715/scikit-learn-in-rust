"""Reference graph weights, invariant eigenspaces and spectral partitions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn import cluster, manifold
from sklearn.base import clone
from sklearn.datasets import make_circles
from sklearn.metrics import pairwise_distances
from sklearn.metrics.pairwise import rbf_kernel

import sklearn_rust as rust


def dense(x):
    return x.toarray() if sparse.issparse(x) else x


def same_partition(a, b):
    assert_array_equal(a[:, None] == a, b[:, None] == b)


@pytest.mark.parametrize("affinity", [
    "rbf", "nearest_neighbors", "precomputed", "precomputed_nearest_neighbors",
])
def test_embedding_matches_weighted_reference_subspace(affinity):
    x = np.random.default_rng(618).normal(size=(87, 5))
    if affinity == "precomputed":
        x = sparse.csr_matrix(rbf_kernel(x, gamma=.34))
    elif affinity == "precomputed_nearest_neighbors":
        x = pairwise_distances(x)
    opts = dict(affinity=affinity, n_components=3, random_state=4, n_neighbors=12)
    ours = rust.SpectralEmbedding(**opts)
    ref = manifold.SpectralEmbedding(**opts)
    z, w = ours.fit_transform(x), ref.fit_transform(x)
    assert_allclose(dense(ours.affinity_matrix_), dense(ref.affinity_matrix_), atol=1e-12)
    assert_allclose(z @ z.T, w @ w.T, atol=1e-10)
    assert clone(ours).get_params() == ours.get_params()
    if affinity == "rbf":
        assert ours.gamma_ == ref.gamma_


@pytest.mark.parametrize("method", ["cluster_qr", "kmeans", "discretize"])
@pytest.mark.parametrize("affinity", ["rbf", "precomputed", "nearest_neighbors"])
def test_spectral_partitions_curved_shapes(method, affinity):
    x, y = make_circles(n_samples=150, factor=.38, noise=.018, random_state=103)
    opts = dict(n_clusters=2, assign_labels=method, n_init=6,
                affinity=affinity, gamma=15., n_neighbors=11, random_state=8)
    if affinity == "precomputed":
        x = rbf_kernel(x, gamma=15.)
    ours = rust.SpectralClustering(**opts)
    ref = cluster.SpectralClustering(**opts)
    data = x if affinity == "precomputed" else sparse.csr_matrix(x)
    same_partition(ours.fit_predict(data), ref.fit_predict(x))
    same_partition(ours.labels_, y)
    assert_allclose(dense(ours.affinity_matrix_), dense(ref.affinity_matrix_), atol=1e-12)


@pytest.mark.parametrize("method", ["bistochastic", "scale", "log"])
def test_checkerboard_partitions_and_submatrices(method):
    rng = np.random.default_rng(103)
    pattern = np.array([[12., 2., 1.], [2., 15., 4.], [4., 1., 11.], [10., 9., 2.]])
    x = np.tile(pattern, (10, 9)) + rng.uniform(0, .1, (40, 27))
    opts = dict(n_clusters=(4, 3), n_components=5, n_best=2, method=method, random_state=7)
    ref = cluster.SpectralBiclustering(**opts).fit(x)
    for data in ([x] if method == "log" else [x, sparse.csr_matrix(x)]):
        ours = rust.SpectralBiclustering(**opts).fit(data)
        same_partition(ours.row_labels_, ref.row_labels_)
        same_partition(ours.column_labels_, ref.column_labels_)
        assert clone(ours).get_params() == ours.get_params()
        assert len(ours.rows_) == len(ours.columns_) == 12
        seen = np.zeros_like(x)
        for i in range(12):
            r, c = ours.get_indices(i)
            assert ours.get_shape(i) == (10, 9)
            assert_array_equal(dense(ours.get_submatrix(i, data)), x[np.ix_(r, c)])
            seen[np.ix_(r, c)] += 1
        assert_array_equal(seen, np.ones_like(x))


@pytest.mark.parametrize("mini", [False, True])
def test_coclustering_preserves_joint_row_column_blocks(mini):
    x = np.tile(np.eye(3) * 10., (18, 13))
    x += np.random.default_rng(42).uniform(0, .2, x.shape)
    opts = dict(n_clusters=3, mini_batch=mini, n_init=4, random_state=8)
    ref = cluster.SpectralCoclustering(**opts).fit(x)
    ours = rust.SpectralCoclustering(**opts).fit(sparse.csr_matrix(x))
    same_partition(np.r_[ours.row_labels_, ours.column_labels_],
                   np.r_[ref.row_labels_, ref.column_labels_])
    assert len(ours.rows_) == len(ours.columns_) == 3
    assert np.all(ours.rows_.sum(axis=0) == 1)
    assert np.all(ours.columns_.sum(axis=0) == 1)
