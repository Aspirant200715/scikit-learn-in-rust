//! Clustering by Euclidean distance, density or spectral embedding.
mod bisect;
pub use bisect::{BisectingClusters, BisectingKMeans, BisectingStrategy};
mod centroid;
pub use centroid::{CentroidInit, Clusters, KMeans};
mod density;
pub use density::{DBSCAN, DensityClusters};
mod mini_batch;
pub use mini_batch::{MiniBatchClusters, MiniBatchKMeans};
mod spectral;
pub use spectral::{Biclusters, SpectralBiclustering, SpectralCoclustering};

#[cfg(feature = "full")]
pub use ferrolearn_cluster as backend;
#[cfg(feature = "full")]
pub use ferrolearn_cluster::{
    AffinityPropagation, AgglomerativeClustering, Birch, FeatureAgglomeration, Hdbscan as HDBSCAN,
    Linkage, MeanShift, OPTICS, SpectralClustering,
};
