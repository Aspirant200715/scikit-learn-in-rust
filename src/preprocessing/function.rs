use crate::{Axis, Matrix, Result, check};

/// A stateless Rust function and optional inverse. Fit verifies shape and,
/// when supplied, the inverse on up to 100 evenly spaced training rows.
pub struct FunctionTransformer<F, G = fn(&Matrix) -> Result<Matrix>> {
    forward: F,
    inverse: Option<G>,
}

pub struct FittedFunction<F, G> {
    functions: FunctionTransformer<F, G>,
    input_width: usize,
    output_width: usize,
}

impl<F: Fn(&Matrix) -> Result<Matrix>> FunctionTransformer<F> {
    pub fn new(forward: F) -> Self {
        Self {
            forward,
            inverse: None,
        }
    }
    pub fn with_inverse<G: Fn(&Matrix) -> Result<Matrix>>(
        self,
        inverse: G,
    ) -> FunctionTransformer<F, G> {
        FunctionTransformer {
            forward: self.forward,
            inverse: Some(inverse),
        }
    }
}

impl<F, G> FunctionTransformer<F, G>
where
    F: Fn(&Matrix) -> Result<Matrix>,
    G: Fn(&Matrix) -> Result<Matrix>,
{
    pub fn fit(self, x: &Matrix) -> Result<FittedFunction<F, G>> {
        check(x, x.ncols())?;
        let ids: Vec<_> = (0..x.nrows()).step_by(x.nrows().div_ceil(100)).collect();
        let sample = x.select(Axis(0), &ids);
        let z = (self.forward)(&sample)?;
        check(&z, z.ncols())?;
        if z.nrows() != sample.nrows() {
            return Err("transform must preserve row count");
        }
        if let Some(inverse) = &self.inverse {
            let restored = inverse(&z)?;
            check(&restored, x.ncols())?;
            if restored.dim() != sample.dim()
                || restored
                    .iter()
                    .zip(&sample)
                    .any(|(a, b)| (a - b).abs() > 1e-8 + 1e-5 * b.abs())
            {
                return Err("inverse does not recover training samples");
            }
        }
        Ok(FittedFunction {
            functions: self,
            input_width: x.ncols(),
            output_width: z.ncols(),
        })
    }
}

impl<F, G> FittedFunction<F, G>
where
    F: Fn(&Matrix) -> Result<Matrix>,
    G: Fn(&Matrix) -> Result<Matrix>,
{
    pub fn transform(&self, x: &Matrix) -> Result<Matrix> {
        check(x, self.input_width)?;
        let z = (self.functions.forward)(x)?;
        check(&z, self.output_width)?;
        if z.nrows() != x.nrows() {
            return Err("transform must preserve row count");
        }
        Ok(z)
    }
    pub fn inverse_transform(&self, z: &Matrix) -> Result<Matrix> {
        check(z, self.output_width)?;
        let inverse = self
            .functions
            .inverse
            .as_ref()
            .ok_or("no inverse supplied")?;
        let x = inverse(z)?;
        check(&x, self.input_width)?;
        if x.nrows() != z.nrows() {
            return Err("inverse must preserve row count");
        }
        Ok(x)
    }
}
