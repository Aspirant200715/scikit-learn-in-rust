use super::{
    features::{Input, output},
    invalid, kernels,
};
use numpy::IntoPyArray;
use pyo3::{prelude::*, types::PyDict};
use sklearn_rust::{
    cluster::{
        AssignLabels, BiclusterNormalization, BiclusterOptions, CentroidInit, SpectralBiclustering,
        SpectralClustering, SpectralCoclustering,
    },
    manifold::{AffinityMatrix, SpectralAffinity, SpectralEmbedding},
};

#[pyfunction]
pub fn spectral_fit<'py>(
    py: Python<'py>,
    x: &Input,
    kernel: kernels::Options,
    neighbors: Option<usize>,
    settings: (usize, u32, bool),
    cluster: Option<(usize, usize, &str)>,
) -> PyResult<Bound<'py, PyDict>> {
    let (n_components, seed, sparse) = settings;
    let affinity = match kernel.0.as_str() {
        "nearest_neighbors" => {
            neighbors.map_or(SpectralAffinity::Auto, SpectralAffinity::NearestNeighbors)
        }
        "precomputed_nearest_neighbors" => SpectralAffinity::PrecomputedNearestNeighbors(
            neighbors.ok_or_else(|| invalid("precomputed neighbors require n_neighbors"))?,
        ),
        _ => SpectralAffinity::Kernel(kernels::kernel(kernel, x.view().shape().1)?),
    };
    let attrs = PyDict::new(py);
    let layout = if let Some((n_clusters, n_init, mode)) = cluster {
        let assign_labels = match mode {
            "kmeans" => AssignLabels::KMeans,
            "cluster_qr" => AssignLabels::ClusterQr,
            "discretize" => AssignLabels::Discretize,
            _ => return Err(invalid("expected kmeans, cluster_qr or discretize")),
        };
        let cfg = SpectralClustering {
            n_clusters,
            n_init,
            n_components: Some(n_components),
            assign_labels,
            affinity,
            seed,
        };
        let fit = py.detach(|| cfg.fit(x.view())).map_err(invalid)?;
        attrs.set_item("labels_", fit.labels.into_pyarray(py))?;
        fit.layout
    } else {
        let cfg = SpectralEmbedding {
            n_components,
            affinity,
            seed,
        };
        py.detach(|| cfg.fit(x.view())).map_err(invalid)?
    };
    let weights = match layout.affinity_matrix {
        AffinityMatrix::Dense(w) => w.into_pyarray(py).into_any(),
        AffinityMatrix::Sparse(w) => output(py, w, sparse)?,
    };
    attrs.set_item("affinity_matrix_", weights)?;
    attrs.set_item("embedding_", layout.embedding.into_pyarray(py))?;
    attrs.set_item("eigenvalues_", layout.eigenvalues.into_pyarray(py))?;
    Ok(attrs)
}

#[pyfunction]
pub fn bicluster<'py>(
    py: Python<'py>,
    x: &Input,
    groups: (usize, Option<usize>),
    selection: (&str, usize, usize),
    settings: (&str, usize, bool, u32),
) -> PyResult<Bound<'py, PyDict>> {
    let (method, n_components, n_best) = selection;
    let (init, n_init, mini_batch, seed) = settings;
    let opts = BiclusterOptions {
        n_components,
        n_best,
        n_init,
        mini_batch,
        seed,
        method: match method {
            "bistochastic" => BiclusterNormalization::Bistochastic,
            "scale" => BiclusterNormalization::Scale,
            "log" => BiclusterNormalization::Log,
            _ => return Err(invalid("expected bistochastic, scale or log")),
        },
        init: match init {
            "random" => CentroidInit::Random,
            "k-means++" => CentroidInit::KMeansPlusPlus,
            _ => return Err(invalid("expected random or k-means++ initialization")),
        },
    };
    let fit = py
        .detach(|| match groups {
            (k, None) => SpectralCoclustering(k).fit_with_options(x.view(), &opts),
            (r, Some(c)) => SpectralBiclustering(r, c).fit_with_options(x.view(), &opts),
        })
        .map_err(invalid)?;
    let attrs = PyDict::new(py);
    attrs.set_item("row_labels_", fit.row_labels.into_pyarray(py))?;
    attrs.set_item("column_labels_", fit.column_labels.into_pyarray(py))?;
    Ok(attrs)
}
