//! Typed integrations with the FerroLearn Rust crates. Enable `full` with system OpenBLAS.
pub use ferrolearn_core::{Fit, FitTransform, PartialFit, Predict, Transform};
pub use ferrolearn_covariance as covariance;
pub use ferrolearn_datasets as datasets;
pub use ferrolearn_kernel as gaussian_process;
pub use ferrolearn_metrics as metrics;
pub use ferrolearn_model_sel as model_selection;
pub use ferrolearn_neural as neural_network;
pub use ferrolearn_sparse as sparse;
pub use ferrolearn_tree as tree;

pub mod calibration {
    pub use ferrolearn_model_sel::{CalibratedClassifierCV, CalibrationMethod};
}
pub mod compose {
    pub use ferrolearn_model_sel::TransformedTargetRegressor;
    pub use ferrolearn_preprocess::{ColumnSelector, ColumnTransformer, Remainder};
}
pub mod cross_decomposition {
    pub use ferrolearn_decomp::{CCA, PLSCanonical, PLSRegression, PLSSVD};
}
pub mod discriminant_analysis {
    pub use ferrolearn_linear::{
        LDA as LinearDiscriminantAnalysis, QDA as QuadraticDiscriminantAnalysis,
    };
}
pub mod dummy {
    pub use ferrolearn_model_sel::{
        DummyClassifier, DummyClassifierStrategy, DummyRegressor, DummyRegressorStrategy,
    };
}
pub mod isotonic {
    pub use ferrolearn_linear::isotonic::*;
}
pub mod kernel_ridge {
    pub use ferrolearn_kernel::KernelRidge;
}
pub mod mixture {
    pub use ferrolearn_cluster::{
        BayesianCovType, BayesianGaussianMixture, CovarianceType, GaussianMixture,
    };
}
pub mod multiclass {
    pub use ferrolearn_model_sel::{OneVsOneClassifier, OneVsRestClassifier, OutputCodeClassifier};
}
pub mod multioutput {
    pub use ferrolearn_model_sel::{
        ClassifierChain, MultiOutputClassifier, MultiOutputRegressor, RegressorChain,
    };
}
pub mod pipeline {
    pub use ferrolearn_core::pipeline::*;
    pub use ferrolearn_model_sel::{FeatureUnion, make_pipeline, make_union};
}
pub mod random_projection {
    pub use ferrolearn_preprocess::{GaussianRandomProjection, SparseRandomProjection};
}
pub mod semi_supervised {
    pub use ferrolearn_cluster::{LabelPropagation, LabelSpreading};
    pub use ferrolearn_model_sel::{SelfTrainingClassifier, UNLABELED};
}
pub mod svm {
    pub use ferrolearn_linear::{
        Kernel, LinearKernel, LinearSVC, LinearSVR, NuSVC, NuSVR, OneClassSVM, PolynomialKernel,
        RbfKernel, SVC, SVR, SigmoidKernel,
    };
}
pub mod ensemble {
    pub use ferrolearn_tree::*;
}
pub mod feature_selection {
    pub use ferrolearn_preprocess::{
        RFE, RFECV, ScoreFunc, SelectFdr, SelectFpr, SelectFromModel, SelectFwe, SelectKBest,
        SelectPercentile, SequentialFeatureSelector, VarianceThreshold,
    };
}
pub mod impute {
    pub use ferrolearn_preprocess::{ImputeStrategy, IterativeImputer, KNNImputer, SimpleImputer};
}
pub mod decomposition {
    pub use ferrolearn_decomp::*;
}
pub mod manifold {
    pub use ferrolearn_decomp::{
        Isomap, LLE as LocallyLinearEmbedding, MDS, SpectralEmbedding, Tsne as TSNE,
    };
}
pub mod kernel_approximation {
    pub use ferrolearn_kernel::{Nystroem, RBFSampler};
}
pub mod feature_extraction {
    pub use ferrolearn_preprocess::{CountVectorizer, TfidfTransformer};
}
pub mod cluster {
    pub use ferrolearn_cluster::{
        AffinityPropagation, AgglomerativeClustering, Birch, BisectingKMeans, DBSCAN,
        FeatureAgglomeration, Hdbscan as HDBSCAN, KMeans, Linkage, MeanShift, MiniBatchKMeans,
        OPTICS, SpectralClustering,
    };
}
pub mod neighbors {
    pub use ferrolearn_neighbors::*;
}
pub mod naive_bayes {
    pub use ferrolearn_bayes::*;
}
