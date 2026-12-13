# 🦀 Scikit-learn in Rust

Rust machine learning for tabular data. Start with a dense model, then
fit large datasets in batches without keeping the training rows in memory.

```rust
use sklearn_rust::{array, linear_model::RidgeStats};

fn main() -> sklearn_rust::Result<()> {
    let mut state = RidgeStats::from_batch(&array![[0.], [1.]], &array![1., 3.])?;
    state.partial_fit(&array![[2.], [3.]], &array![5., 7.])?;
    let fit = state.solve(1.0)?;
    println!("{:?}", fit.predict(&array![[4.]])?);
    Ok(())
}
```

Run `cargo test --locked` to check the MVP. Independent project, MIT licensed.
