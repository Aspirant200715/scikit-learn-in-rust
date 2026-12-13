//! Share an already fitted estimator across refits, with immutable access.
pub struct FrozenEstimator<T>(pub T);

impl<T> FrozenEstimator<T> {
    pub fn fit<X, Y>(&self, _: &X, _: &Y) -> &T {
        &self.0
    }
}

impl<T> std::ops::Deref for FrozenEstimator<T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
