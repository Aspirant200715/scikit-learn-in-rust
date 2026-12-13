use sklearn_rust::{neighbors::*, *};

#[test]
fn ties_radius_boundary_and_distant_log_density() -> Result<()> {
    let x = array![[1.], [-1.], [3.]];
    let q = array![[0.]];
    assert_eq!(
        KNeighborsTransformer(1).fit(&x)?.transform(&q)?[0],
        vec![(0, 1.)]
    );
    assert_eq!(
        RadiusNeighborsTransformer(1.).fit(&x)?.transform(&q)?[0].len(),
        2
    );
    let kde = KernelDensity::fit(&q, 1.)?;
    let log = kde.score_samples(&array![[0.], [100.]])?;
    assert!((log[0] + 0.9189385332046727).abs() < 1e-12);
    assert!((log[0] - log[1] - 5000.).abs() < 1e-10);
    Ok(())
}

#[test]
fn nca_separates_neighboring_classes() -> Result<()> {
    let x = array![[-0.3], [-0.2], [0.2], [0.3]];
    let projection = NeighborhoodComponentsAnalysis {
        n_components: 1,
        max_iter: 40,
    }
    .fit(&x, &array![0, 0, 1, 1])?;
    assert!(projection.transform(&x)?[[3, 0]] > 0.3);
    Ok(())
}
