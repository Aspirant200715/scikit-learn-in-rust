//! Clustering by Euclidean distance, density or spectral embedding.
mod affinity;
pub use affinity::{AffinityClusters, AffinityPropagation, Preference};
mod bisect;
pub use bisect::{BisectingClusters, BisectingKMeans, BisectingNode, BisectingStrategy};
mod centroid;
pub use centroid::{CentroidInit, Clusters, KMeans};
mod density;
pub use density::{DBSCAN, DensityClusters};
mod mean_shift;
pub use mean_shift::{MeanShift, MeanShiftClusters, estimate_bandwidth, get_bin_seeds};
mod mini_batch;
pub use mini_batch::{MiniBatchClusters, MiniBatchKMeans};
mod spectral;
pub use spectral::{Biclusters, SpectralBiclustering, SpectralCoclustering};

#[cfg(feature = "full")]
pub use ferrolearn_cluster as backend;
#[cfg(feature = "full")]
pub use ferrolearn_cluster::{
    AgglomerativeClustering, Birch, FeatureAgglomeration, Hdbscan as HDBSCAN, Linkage, OPTICS,
    SpectralClustering,
};
