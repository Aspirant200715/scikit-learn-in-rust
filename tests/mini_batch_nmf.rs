use sklearn_rust::{
    Matrix, Result, array,
    csr::Features,
    decomposition::{MiniBatchNMF, NmfInit},
};

#[test]
fn discounted_updates_match_independent_rank_one_statistics() -> Result<()> {
    // For H = [a,b] each row weight is the nonnegative projection
    // (ax+by)/(a²+b²). Each feature's old loading scales both
    // contributions before they are added to its discounted totals.
    let batches = [
        array![[2., 1.], [1., 2.]],
        array![[5., 1.]],
        array![[3., 7.], [0., 3.], [1., 9.]],
    ];
    let init = array![[1.], [1.]];
    let dictionary = array![[1., 2.]];
    for decay in [0., 0.4, 1.] {
        let cfg = MiniBatchNMF {
            forget_factor: decay,
            ..MiniBatchNMF::new(1)
        };
        let mut model = cfg.partial_fit_with_init(&batches[0], Some((&init, &dictionary)))?;
        let mut num = [1., 2.];
        let mut den = [1., 1.];
        for (i, x) in batches.iter().enumerate() {
            if i > 0 {
                model.partial_fit(&Features::from(x).to_csr()?)?;
            }
            let [a, b] = [num[0] / den[0], num[1] / den[1]];
            num = num.map(|v| v * decay);
            den = den.map(|v| v * decay);
            for row in x.rows() {
                let w = (a * row[0] + b * row[1]) / (a * a + b * b);
                for (j, loading) in [a, b].into_iter().enumerate() {
                    den[j] += loading * w * w;
                    num[j] += loading * w * row[j];
                }
            }
            for (j, v) in num.iter().enumerate() {
                assert!((model.components()[[0, j]] - v / den[j]).abs() < 1e-12);
            }
        }
        assert_eq!(model.n_steps(), 3);
    }
    Ok(())
}

#[test]
fn online_and_fresh_restarts_agree_for_uneven_batches() -> Result<()> {
    let x = Matrix::from_shape_fn((17, 6), |(i, j)| {
        ((13 * i + 7 * j + i * j) % 17) as f64 + 0.4
    });
    let w = Matrix::ones((17, 2));
    let h = array![[1., 0.1, 0.2, 0.5, 1., 1.2], [0.1, 1., 0.3, 2., 0.2, 0.6]];
    for beta in [0., 1., 1.5, 2., 3.] {
        let mut cfg = MiniBatchNMF {
            batch_size: 7,
            max_no_improvement: None,
            forget_factor: 1.,
            fresh_restarts: true,
            fresh_restarts_max_iter: 5,
            ..MiniBatchNMF::new(2)
        };
        cfg.options.beta_loss = beta;
        cfg.options.max_iter = 3;
        cfg.options.tol = 0.;
        let (batch, codes) = cfg.fit_transform_with_init(&x, Some((&w, &h)))?;
        let chunks: Vec<_> = x
            .axis_chunks_iter(sklearn_rust::Axis(0), 7)
            .map(|chunk| Features::from(&chunk.to_owned()).to_csr())
            .collect::<Result<_>>()?;
        let mut stream =
            cfg.partial_fit_with_init(&chunks[0], Some((&Matrix::ones((7, 2)), &h)))?;
        for chunk in chunks.iter().cycle().skip(1).take(8) {
            stream.partial_fit(chunk)?;
        }
        assert_eq!(batch.n_iter, Some(3));
        assert_eq!(batch.n_steps(), 9);
        assert_eq!(stream.n_steps(), 9);
        assert!(
            (stream.components() - batch.components())
                .mapv(f64::abs)
                .sum()
                < 1e-9
        );
        assert!((stream.transform(&x)? - codes).mapv(f64::abs).sum() < 1e-8);
    }
    Ok(())
}

#[test]
fn rejected_updates_preserve_dictionary_history_and_diagnostics() -> Result<()> {
    let x = array![
        [0., 1., 3.],
        [4., 0., 1.],
        [3., 1., 0.],
        [1., 2., 3.],
        [1., 4., 1.]
    ];
    let mut cfg = MiniBatchNMF {
        batch_size: 2,
        ..MiniBatchNMF::new(2)
    };
    cfg.options.init = NmfInit::Random;
    cfg.options.max_iter = 6;
    let (mut model, codes) = cfg.fit_transform(&x)?;
    let mut control = cfg.fit(&x)?;
    let residual = model.inverse_transform(&codes)? - &x;
    assert!(
        (residual.mapv(|v| v * v).sum().sqrt() - model.reconstruction_err.unwrap()).abs() < 1e-10
    );
    for bad in [
        array![[0., 1.]],
        array![[0., -1., 3.]],
        array![[1e190, 1e190, 1e190]],
    ] {
        assert!(model.partial_fit(&bad).is_err());
        assert_eq!(model.n_steps(), control.n_steps());
        assert_eq!(model.components(), control.components());
        assert_eq!(model.reconstruction_err, control.reconstruction_err);
    }
    control.partial_fit(&x)?;
    model.partial_fit(&x)?;
    assert_eq!(model.components(), control.components());
    assert_eq!(model.n_iter, None);
    assert_eq!(model.reconstruction_err, None);
    Ok(())
}
