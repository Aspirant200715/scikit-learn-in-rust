//! Typed, training-only composition of a transformer and an estimator.
//!
//! `Pipeline::fit` creates a separate fitted value; predictions always use
//! that value's training-fitted preprocessing. The public traits allow custom
//! transformers and estimators without a dynamic registry or backend coupling.
//! Migration: this native `Pipeline` replaces the former backend name at
//! `pipeline::Pipeline`. With `full`, backend pipeline types remain available
//! under `pipeline::backend`, and model-selection helpers remain exported here.

use crate::{
    Labels, Result, Vector,
    compose::{ColumnTransform, ColumnTransformer, MixedData, Transformed},
    linear_model::{LinearModel, LogisticModel, LogisticRegression, Ridge},
};

#[cfg(feature = "full")]
pub use ferrolearn_core::pipeline as backend;
#[cfg(feature = "full")]
pub use ferrolearn_core::pipeline::*;
#[cfg(feature = "full")]
pub use ferrolearn_model_sel::{FeatureUnion, make_pipeline, make_union};

pub trait Transform<X> {
    type Output;
    fn transform(&self, x: &X) -> Result<Self::Output>;
}

pub trait FitTransform<X> {
    type Output;
    type Fitted: Transform<X, Output = Self::Output>;
    fn fit(&self, x: &X) -> Result<Self::Fitted>;
}

pub trait FitEstimator<X, Y> {
    type Fitted;
    fn fit(&self, x: &X, y: &Y) -> Result<Self::Fitted>;
}

pub trait Predict<X> {
    type Output;
    fn predict(&self, x: &X) -> Result<Self::Output>;
}

/// Configuration for a transformer followed by an estimator.
pub struct Pipeline<T, E> {
    pub transformer: T,
    pub estimator: E,
}

/// Fitted steps remain accessible for inspection or separate reuse.
pub struct FittedPipeline<T, E> {
    pub transformer: T,
    pub estimator: E,
}

impl<T, E> Pipeline<T, E> {
    pub fn new(transformer: T, estimator: E) -> Self {
        Self {
            transformer,
            estimator,
        }
    }

    pub fn fit<X, Y>(&self, x: &X, y: &Y) -> Result<FittedPipeline<T::Fitted, E::Fitted>>
    where
        T: FitTransform<X>,
        E: FitEstimator<T::Output, Y>,
    {
        let transformer = self.transformer.fit(x)?;
        let transformed = transformer.transform(x)?;
        let estimator = self.estimator.fit(&transformed, y)?;
        Ok(FittedPipeline {
            transformer,
            estimator,
        })
    }
}

impl<T, E> FittedPipeline<T, E> {
    pub fn predict<X>(&self, x: &X) -> Result<E::Output>
    where
        T: Transform<X>,
        E: Predict<T::Output>,
    {
        self.estimator.predict(&self.transformer.transform(x)?)
    }
}

impl<T: PartialOrd + Clone> FitTransform<MixedData<T>> for ColumnTransformer {
    type Output = Transformed;
    type Fitted = ColumnTransform<T>;
    fn fit(&self, x: &MixedData<T>) -> Result<Self::Fitted> {
        ColumnTransformer::fit(self, x)
    }
}

impl<T: PartialOrd + Clone> Transform<MixedData<T>> for ColumnTransform<T> {
    type Output = Transformed;
    fn transform(&self, x: &MixedData<T>) -> Result<Self::Output> {
        ColumnTransform::transform(self, x)
    }
}

impl FitEstimator<Transformed, Labels> for LogisticRegression {
    type Fitted = LogisticModel;
    fn fit(&self, x: &Transformed, y: &Labels) -> Result<Self::Fitted> {
        LogisticRegression::fit(self, x.features(), y)
    }
}
impl Predict<Transformed> for LogisticModel {
    type Output = Labels;
    fn predict(&self, x: &Transformed) -> Result<Self::Output> {
        LogisticModel::predict(self, x.features())
    }
}
impl FitEstimator<Transformed, Vector> for Ridge {
    type Fitted = LinearModel;
    fn fit(&self, x: &Transformed, y: &Vector) -> Result<Self::Fitted> {
        Ridge::fit(self, x.features(), y)
    }
}
impl Predict<Transformed> for LinearModel {
    type Output = Vector;
    fn predict(&self, x: &Transformed) -> Result<Self::Output> {
        LinearModel::predict(self, x.features())
    }
}
