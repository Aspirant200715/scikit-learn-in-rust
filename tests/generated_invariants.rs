use ndarray::{ShapeBuilder, s};
use sklearn_rust::{
    Axis, Labels, Matrix, Result, array,
    csr::CsrMatrix,
    impute::{SimpleImputer, Strategy},
    linear_model::RidgeStats,
    naive_bayes::MultinomialNB,
    preprocessing::StandardScaler,
};

const SEED: u64 = 0x19_5eed;

fn generated_matrix(rows: usize) -> Matrix {
    Matrix::from_shape_fn((rows, 5), |(i, j)| {
        if j == 4 {
            7.
        } else if i % 11 == 0 {
            0.
        } else {
            (((i as u64 + 1) * (j as u64 + 3) * SEED) % 17) as f64
        }
    })
}

fn assert_close(a: &Matrix, b: &Matrix, tolerance: f64, context: &str) {
    assert_eq!(a.dim(), b.dim(), "{context}");
    for ((i, j), &left) in a.indexed_iter() {
        let right = b[[i, j]];
        assert!(
            (left - right).abs() <= tolerance,
            "{context}: seed={SEED:#x}, ({i}, {j}) {left} != {right}, tol={tolerance}"
        );
    }
}

fn csr_with_explicit_zeros(dense: &Matrix) -> Result<CsrMatrix> {
    let mut offsets = vec![0];
    let mut indices = Vec::new();
    let mut values = Vec::new();
    for i in 0..dense.nrows() {
        for j in 0..dense.ncols() {
            if dense[[i, j]] != 0. || (j == 1 && i % 7 == 0) {
                indices.push(j);
                values.push(dense[[i, j]]);
            }
        }
        offsets.push(values.len());
    }
    CsrMatrix::new(dense.dim(), offsets, indices, values)
}

#[test]
fn generated_stream_partitions_and_layouts_preserve_training_moments() -> Result<()> {
    let x = generated_matrix(79);
    let y = x.dot(&array![0.3, -0.7, 1.1, 0.2, 0.]).mapv(|v| v + 4.);
    let batch_scaler = StandardScaler::fit(&x)?;
    let batch_stats = RidgeStats::from_batch(&x, &y)?;
    for chunk_size in [1, 4, 13, 32, 100] {
        let mut scaler: Option<StandardScaler> = None;
        let mut ridge: Option<RidgeStats> = None;
        for start in (0..x.nrows()).step_by(chunk_size) {
            let end = (start + chunk_size).min(x.nrows());
            let features = x.slice(s![start..end, ..]).to_owned();
            let targets = y.slice(s![start..end]).to_owned();
            let next_scaler = StandardScaler::fit(&features)?;
            if let Some(state) = &mut scaler {
                state.merge(&next_scaler)?;
            } else {
                scaler = Some(next_scaler);
            }
            let next_ridge = RidgeStats::from_batch(&features, &targets)?;
            if let Some(state) = &mut ridge {
                state.merge(&next_ridge)?;
            } else {
                ridge = Some(next_ridge);
            }
        }
        let scaler = scaler.unwrap();
        assert_eq!(
            scaler.count(),
            x.nrows(),
            "seed={SEED:#x}, chunk={chunk_size}"
        );
        assert_close(
            &scaler.mean().clone().insert_axis(Axis(0)).to_owned(),
            &batch_scaler.mean().clone().insert_axis(Axis(0)).to_owned(),
            1e-12,
            "scaler merge",
        );
        assert_close(
            &scaler.variance().insert_axis(Axis(0)).to_owned(),
            &batch_scaler.variance().insert_axis(Axis(0)).to_owned(),
            1e-11,
            "scaler variance merge",
        );
        let model = ridge.unwrap().solve(0.5)?;
        let expected = batch_stats.solve(0.5)?;
        assert!(
            (&model.coef - &expected.coef).mapv(f64::abs).sum() < 1e-9,
            "seed={SEED:#x}, chunk={chunk_size}: RidgeStats merge differs"
        );
    }

    let strided = Matrix::from_shape_fn((x.nrows(), x.ncols()).f(), |(i, j)| x[[i, j]]);
    assert!(
        !strided.is_standard_layout(),
        "seed={SEED:#x}: expected a nonstandard strided matrix"
    );
    assert_eq!(strided.strides(), &[1, 79], "seed={SEED:#x}: strides");
    let strided_scaler = StandardScaler::fit(&strided)?;
    assert_close(
        &strided_scaler
            .mean()
            .clone()
            .insert_axis(Axis(0))
            .to_owned(),
        &batch_scaler.mean().clone().insert_axis(Axis(0)).to_owned(),
        1e-12,
        "strided view",
    );
    assert!(batch_scaler.transform(&array![[1., 2.]]).is_err());

    let parallel_x = generated_matrix(8_301);
    let parallel_y = parallel_x.dot(&array![0.3, -0.7, 1.1, 0.2, 0.]) + 4.;
    let parallel_batch = RidgeStats::from_batch(&parallel_x, &parallel_y)?.solve(0.5)?;
    for chunk_size in [997, 4096] {
        let mut state: Option<RidgeStats> = None;
        for start in (0..parallel_x.nrows()).step_by(chunk_size) {
            let end = (start + chunk_size).min(parallel_x.nrows());
            let part = RidgeStats::from_batch(
                &parallel_x.slice(s![start..end, ..]).to_owned(),
                &parallel_y.slice(s![start..end]).to_owned(),
            )?;
            if let Some(current) = &mut state {
                current.merge(&part)?;
            } else {
                state = Some(part);
            }
        }
        let serial_chunks = state.unwrap().solve(0.5)?;
        assert!(
            (&parallel_batch.coef - &serial_chunks.coef)
                .mapv(f64::abs)
                .sum()
                < 1e-9,
            "seed={SEED:#x}, chunk={chunk_size}: parallel and serial ridge differ"
        );
    }
    Ok(())
}

#[test]
fn held_out_values_cannot_restore_empty_training_columns() -> Result<()> {
    let data = generated_matrix(79);
    for missing in 0..data.ncols() {
        let mut train = data.slice(s![..65, ..]).to_owned();
        train.column_mut(missing).fill(f64::NAN);
        let mut held_out = data.slice(s![65.., ..]).to_owned();
        let columns: Vec<_> = (0..data.ncols()).filter(|&j| j != missing).collect();
        let expected = held_out.select(Axis(1), &columns);
        for strategy in [Strategy::Mean, Strategy::Median] {
            let imputer = SimpleImputer::new(strategy).fit(&train)?;
            for value in [1e6, f64::NAN, -1e6] {
                held_out.column_mut(missing).fill(value);
                assert_eq!(
                    imputer.transform(&held_out)?,
                    expected,
                    "seed={SEED:#x}, missing={missing}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn generated_dense_csr_and_incremental_class_counts_agree() -> Result<()> {
    let dense = generated_matrix(72).slice(s![.., ..4]).to_owned();
    let labels = (0..dense.nrows())
        .map(|i| if i % 3 == 0 { 2 } else { 5 })
        .collect::<Labels>();
    let sparse = csr_with_explicit_zeros(&dense)?;
    let sparse_tail = csr_with_explicit_zeros(&dense.slice(s![29.., ..]).to_owned())?;
    assert_eq!(sparse.to_dense(), dense, "seed={SEED:#x}");

    let model = MultinomialNB::default();
    let batch = model.fit_with_classes(&dense, &labels, &[2, 5, 9])?;
    let mut incremental = model.fit_with_classes(
        &dense.slice(s![..29, ..]).to_owned(),
        &labels.slice(s![..29]).to_owned(),
        &[2, 5, 9],
    )?;
    incremental.partial_fit(&sparse_tail, &labels.slice(s![29..]).to_owned())?;
    assert_eq!(batch.classes(), &[2, 5, 9]);
    assert_eq!(incremental.class_count(), batch.class_count());
    assert_eq!(incremental.feature_count(), batch.feature_count());
    assert_close(
        &incremental.predict_proba(&sparse)?,
        &batch.predict_proba(&dense)?,
        1e-13,
        "dense/CSR and serial/incremental classification",
    );

    let query = csr_with_explicit_zeros(&generated_matrix(1_025).slice(s![.., ..4]).to_owned())?;
    // DiscreteModel::predict_log_proba parallelizes independent query rows
    // with Rayon; use explicit one- and two-worker pools to exercise both.
    let serial_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let parallel_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let serial = serial_pool.install(|| batch.predict_proba(&query))?;
    let parallel = parallel_pool.install(|| batch.predict_proba(&query))?;
    assert_close(
        &serial,
        &parallel,
        1e-14,
        "one-worker/two-worker query-row predictions",
    );

    let before_counts = incremental.class_count().clone();
    let before_features = incremental.feature_count().clone();
    let unexpected = array![9, 99];
    assert!(
        incremental
            .partial_fit(&array![[1., 0., 0., 0.], [0., 1., 0., 0.]], &unexpected)
            .is_err(),
        "seed={SEED:#x}: an undeclared label must fail"
    );
    assert_eq!(incremental.class_count(), &before_counts);
    assert_eq!(incremental.feature_count(), &before_features);
    Ok(())
}
