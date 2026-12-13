"""Independent reference cases for text features and sparse matrices."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from sklearn.feature_extraction import text

import sklearn_rust as rust


@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
@pytest.mark.parametrize("compressed", [False, True])
def test_vocabulary_and_held_out_documents(name, compressed):
    docs = ["Red, red blue", "a blue café", "a_b BOOK_2", "", "café · 東京"]
    test = ["BLUE red red", "green", "book_2", "", "東京"]
    model = getattr(rust, name)(sparse_output=compressed)
    ref = getattr(text, name)()
    actual = model.fit_transform(iter(docs))
    expected = ref.fit_transform(docs)
    assert_array_equal(model.get_feature_names_out(), ref.get_feature_names_out())
    assert model.vocabulary_ == ref.vocabulary_
    assert sparse.issparse(actual) == compressed
    if compressed:
        assert actual.has_canonical_format and actual.nnz == expected.nnz
    assert_allclose(actual.toarray() if compressed else actual, expected.toarray())
    out = model.transform(test)
    assert_allclose(out.toarray() if compressed else out, ref.transform(test).toarray())
    if name == "TfidfVectorizer":
        assert_allclose(model.idf_, ref.idf_)
    with pytest.raises(ValueError):
        model.fit(["x", "!"])
    with pytest.raises(ValueError):
        model.transform("one document")


def test_transformer_canonicalizes_sparse_counts_without_mutating_input():
    # Unsorted columns and duplicate entries in one document.
    counts = sparse.csr_matrix(([2., 1., 4., 1.], [2, 0, 2, 1], [0, 3, 3, 4]), shape=(3, 4))
    original = counts.data.copy()
    ref = text.TfidfTransformer().fit(counts.toarray())
    model = rust.TfidfTransformer(sparse_output=True).fit(counts)
    assert_allclose(model.idf_, ref.idf_)
    assert_array_equal(counts.data, original)
    for x in [counts, counts.tocsc(), counts.toarray()]:
        z = model.transform(x)
        assert sparse.isspmatrix_csr(z)
        assert_allclose(z.toarray(), ref.transform(counts.toarray()).toarray())
    with pytest.raises(ValueError):
        model.transform([[1, -1, 0, 0]])


def test_sparse_text_stays_proportional_to_stored_terms():
    # Dense output would need 1.15 GB. No toarray in the sparse path.
    n = 12_000
    x = rust.CountVectorizer(sparse_output=True).fit_transform(f"token{i}" for i in range(n))
    z = rust.TfidfTransformer(sparse_output=True).fit_transform(x)
    assert z.shape == (n, n) and z.nnz == n
    assert_allclose(z.data, np.ones(n))
