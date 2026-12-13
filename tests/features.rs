use sklearn_rust::{
    feature_extraction::*, impute::MissingIndicator, kernel_approximation::*,
    preprocessing::KernelCenterer, *,
};

#[test]
fn fitted_vocabulary_and_missingness_do_not_leak() -> Result<()> {
    let text = TfidfVectorizer::fit(&["rust rust book", "rust code"])?;
    let z = text.transform(&["RUST code", "unknown"]);
    assert_eq!(text.dictionary.vocabulary, ["book", "code", "rust"]);
    assert!(z[[0, 1]] > z[[0, 2]]);
    assert_eq!(z.row(1).sum(), 0.);
    let hash = HashingVectorizer(128).transform(&["book rust", "Rust BOOK"])?;
    assert_eq!(hash.row(0), hash.row(1));
    let indicator = MissingIndicator::fit(&array![[1., f64::NAN]])?;
    assert!(indicator.transform(&array![[f64::NAN, 0.]]).is_err());
    assert_eq!(
        PatchExtractor(1, 2).transform(&array![[1., 2., 3.]])?,
        array![[1., 2.], [2., 3.]]
    );
    Ok(())
}

#[test]
fn explicit_kernel_maps() -> Result<()> {
    let k = array![[1., 2.], [2., 4.]];
    assert_eq!(
        KernelCenterer::fit(&k)?.transform(&k)?,
        array![[0.25, -0.25], [-0.25, 0.25]]
    );
    let x = array![[2.], [3.]];
    let z = PolynomialCountSketch {
        degree: 3,
        gamma: 1.,
        coef0: 0.,
        components: 32,
        seed: 42,
    }
    .transform(&x)?;
    assert!((z.row(0).dot(&z.row(1)) - 216.).abs() < 1e-9);
    let h = AdditiveChi2Sampler {
        steps: 3,
        interval: 0.4,
    }
    .transform(&x)?;
    assert!((h.row(0).dot(&h.row(0)) - 2.).abs() < 0.2);
    let s = SkewedChi2Sampler {
        skew: 1.,
        components: 4096,
        seed: 10,
    }
    .transform(&x)?;
    assert!((s.row(0).dot(&s.row(0)) - 1.).abs() < 0.08);
    Ok(())
}
