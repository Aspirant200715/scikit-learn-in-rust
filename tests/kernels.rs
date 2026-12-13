use sklearn_rust::{
    Axis, Result, array,
    csr::Features,
    kernel_approximation::Nystroem,
    kernel_ridge::{Kernel, KernelRidge},
};

#[test]
fn zero_weight_removes_a_landmark_and_precomputed_predictions_agree() -> Result<()> {
    let x = array![[0.], [1.], [3.], [4.]];
    let q = array![[1.], [2.]];
    let y = array![1., 2., -1., 1.];
    let w = array![1., 0., 2., 3.];
    let kernel = Kernel::Rbf(0.4);
    let model = KernelRidge::new(0.2).with_kernel(kernel).fit_targets(
        &x,
        &y.clone().insert_axis(Axis(1)),
        Some(&w),
        None,
    )?;
    assert_eq!(model.dual_coef[[1, 0]], 0.);
    let expected = model.predict(&q)?;
    assert!((expected[0] - 0.16951721).abs() < 1e-8);
    let gram = kernel.matrix(&x, &x)?;
    let fit = KernelRidge::new(0.2)
        .with_kernel(Kernel::Precomputed)
        .fit_targets(&gram, &y.insert_axis(Axis(1)), Some(&w), None)?;
    let sparse = Features::Dense(&q).to_csr()?;
    let test = kernel.matrix(&sparse, &x)?;
    assert!((fit.predict(&test)? - expected).mapv(f64::abs).sum() < 1e-12);
    assert!(fit.predict(&q).is_err());
    Ok(())
}

#[test]
fn all_landmarks_reconstruct_the_rbf_kernel() -> Result<()> {
    let x = array![[0., 1.], [1., 0.], [3., 2.], [4., 0.]];
    let kernel = Kernel::Rbf(0.4);
    let sparse = Features::Dense(&x).to_csr()?;
    let fit = Nystroem {
        kernel,
        components: 4,
        seed: 7,
    }
    .fit(&sparse)?;
    assert_eq!(&fit.component_indices[..3], [2, 1, 0]);
    let z = fit.transform(&sparse)?;
    assert!(
        (z.dot(&z.t()) - kernel.matrix(&x, &x)?)
            .mapv(f64::abs)
            .sum()
            < 1e-11
    );
    Ok(())
}
