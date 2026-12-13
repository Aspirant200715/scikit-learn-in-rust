use sklearn_rust::{cluster::*, decomposition::*, manifold::ClassicalMDS, *};

#[test]
fn recover_blocks_and_pairwise_distances() -> Result<()> {
    let x = array![
        [8., 9., 1., 1.],
        [9., 8., 1., 1.],
        [1., 1., 8., 9.],
        [1., 1., 9., 8.]
    ];
    for groups in [
        SpectralCoclustering(2).fit(&x)?,
        SpectralBiclustering(2, 2).fit(&x)?,
    ] {
        for y in [groups.column_labels, groups.row_labels] {
            assert_eq!(y[0], y[1]);
            assert_ne!(y[1], y[2]);
            assert_eq!(y[2], y[3]);
        }
    }
    let z = ClassicalMDS(1).fit_transform(&array![[0., 2., 5.], [2., 0., 3.], [5., 3., 0.]])?;
    assert!(((z[[0, 0]] - z[[2, 0]]).abs() - 5.).abs() < 1e-10);
    Ok(())
}

#[test]
fn sparse_codes_shrink_and_learn() -> Result<()> {
    let x = array![[2., 0.], [0., 1.], [-2., 0.], [0., -1.]];
    let sparse = SparseCoder {
        dictionary: Matrix::eye(2),
        alpha: 0.5,
    };
    assert_eq!(sparse.transform(&x)?.row(0), array![1.5, 0.]);
    let opts = MiniBatchDictionaryLearning {
        n_components: 2,
        alpha: 0.1,
        epochs: 3,
        seed: 1,
        batch_size: 2,
    };
    let model = opts.fit(&x)?;
    let recon = model.transform(&x)?.dot(&model.dictionary);
    assert!((&recon - &x).mapv(|v| v * v).sum() < 9.);
    let projected = MiniBatchSparsePCA(opts).fit(&x)?.transform(&x)?;
    assert!(projected.mapv(f64::abs).sum() > 1.);
    Ok(())
}
