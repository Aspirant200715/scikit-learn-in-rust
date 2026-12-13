"""Word unigrams and smoothed TF-IDF. Dense by default, optional SciPy CSR output."""
import numpy as np

from . import _native
from ._base import _features, _Transformer


def _documents(docs):
    if isinstance(docs, (str, bytes)):
        raise ValueError("Pass an iterable of documents, not a single string")
    return docs if isinstance(docs, list) else list(docs)


def _output(model, x, sparse):
    if not sparse:
        return model.transform(x, False)
    from scipy.sparse import csr_matrix

    (data, indices, offsets), shape = model.transform(x, True)
    return csr_matrix((data, indices.view(np.intp), offsets.view(np.intp)), shape=shape)


class _Text(_Transformer):
    _params = ("sparse_output",)

    def __init__(self, *, sparse_output=False):
        self.sparse_output = sparse_output

    def fit(self, raw_documents, y=None):
        model = _native.Vocabulary(_documents(raw_documents), self._weighted)
        self.vocabulary_ = {term: i for i, term in enumerate(model.terms())}
        if self._weighted:
            self.idf_ = np.asarray(model.idf())
        self._model = model
        return self

    def transform(self, raw_documents):
        return _output(self._fitted(), _documents(raw_documents), self.sparse_output)

    def fit_transform(self, raw_documents, y=None):
        docs = _documents(raw_documents)
        return self.fit(docs).transform(docs)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self._fitted().terms(), dtype=object)


class CountVectorizer(_Text):
    """Count lowercase words of at least two characters in a fitted vocabulary."""
    _weighted = False


class TfidfVectorizer(_Text):
    """Smoothed IDF with raw counts, lowercase word unigrams and L2 normalization."""
    _weighted = True


class TfidfTransformer(_Transformer):
    """Weight a nonnegative count matrix using training document frequencies."""
    _params = ("sparse_output",)

    def __init__(self, *, sparse_output=False):
        self.sparse_output = sparse_output

    def fit(self, X, y=None):
        x = _features(X)
        model = _native.Tfidf(x)
        self.idf_ = np.asarray(model.idf())
        return self._store(model, x)

    def transform(self, X):
        return _output(self._fitted(), _features(X), self.sparse_output)
