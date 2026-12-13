use super::*;

#[test]
fn analytical_gradient_matches_central_differences() -> Result<()> {
    let x = Matrix::from_shape_fn((9, 3), |(i, j)| ((i * 17 + j * 23) as f64).sin());
    let p = TSNE {
        method: TsneMethod::Exact,
        perplexity: 3.,
        ..Default::default()
    }
    .joint_probabilities(&x)?;
    for dim in [1, 2, 3, 4] {
        let mut z: Vec<_> = (0..x.nrows() * dim)
            .map(|i| (i as f64 * 0.7).cos())
            .collect();
        let mut forces = Forces::new(&p, dim, 0.);
        forces.gradient(&z, 1., true)?;
        let analytic = forces.grad.clone();
        for i in 0..z.len() {
            let value = z[i];
            let eps = 1e-5;
            z[i] = value + eps;
            let plus = forces.gradient(&z, 1., true)?;
            z[i] = value - eps;
            let minus = forces.gradient(&z, 1., true)?;
            z[i] = value;
            let numeric = (plus - minus) / (2. * eps);
            assert!((numeric - analytic[i]).abs() < 2e-9);
        }
    }
    Ok(())
}

#[test]
fn tree_repulsion_resolves_close_neighbors_and_coincident_rows() -> Result<()> {
    let mut rng = Mt19937::new(49);
    let x = Matrix::from_shape_fn((148, 4), |_| rng.normal());
    let p = TSNE {
        perplexity: 7.,
        ..Default::default()
    }
    .joint_probabilities(&x)?;
    for dim in [1, 2, 3] {
        let mut z: Vec<_> = (0..x.nrows() * dim).map(|_| rng.normal()).collect();
        z[..dim * 12].fill(1.);
        let mut exact = Forces::new(&p, dim, 0.);
        let mut tree = Forces::new(&p, dim, 0.2);
        let a = exact.gradient(&z, 1., true)?;
        let b = tree.gradient(&z, 1., true)?;
        let err = exact
            .grad
            .iter()
            .zip(&tree.grad)
            .map(|(u, v)| (u - v).powi(2))
            .sum::<f64>();
        let norm = exact.grad.iter().map(|g| g * g).sum::<f64>();
        assert!((a - b).abs() < 0.003 && err / norm < 0.0002);
        z.fill(0.);
        let a = exact.gradient(&z, 1., true)?;
        let b = tree.gradient(&z, 1., true)?;
        assert_eq!(a, b);
        assert!(tree.grad.iter().all(|&v| v == 0.));
    }
    Ok(())
}
