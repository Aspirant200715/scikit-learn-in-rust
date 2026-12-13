#![cfg(feature = "serde")]
use serde_json::{from_slice, from_value, json, to_value, to_vec};
use sklearn_rust::{
    array,
    cluster::{CentroidInit, MiniBatchClusters, MiniBatchKMeans},
    linear_model::RidgeStats,
    naive_bayes::GaussianNB,
    preprocessing::StandardScaler,
};

#[test]
fn checkpoints_resume_training_and_accept_new_classes() -> Result<(), Box<dyn std::error::Error>> {
    let a = array![[0.1, 3.], [1., 4.], [2., 1.], [0.7, 3.]];
    let b = array![[2., 1.], [1., -1.]];
    let mut stats = RidgeStats::from_batch(&a, &array![2., 5., 6., 1.])?;
    let mut loaded: RidgeStats = from_slice(&to_vec(&stats)?)?;
    for state in [&mut stats, &mut loaded] {
        state.partial_fit(&b, &array![-2., 1.])?;
    }
    assert_eq!(
        stats.solve(0.17)?.predict(&a)?,
        loaded.solve(0.17)?.predict(&a)?
    );
    let mut nb = GaussianNB::fit(&a, &array![3, 3, 8, 8])?;
    let mut loaded: GaussianNB = from_slice(&to_vec(&nb)?)?;
    for state in [&mut nb, &mut loaded] {
        state.partial_fit(&b, &array![12, 12])?;
    }
    assert_eq!(nb.predict_proba(&a)?, loaded.predict_proba(&a)?);
    assert_eq!(loaded.classes(), [3, 8, 12]);
    let scale = StandardScaler::fit(&a)?;
    let loaded: StandardScaler = from_slice(&to_vec(&scale)?)?;
    assert_eq!(loaded.transform(&b)?, scale.transform(&b)?);
    Ok(())
}

#[test]
fn reject_inconsistent_checkpoint_shapes_and_counts() -> Result<(), Box<dyn std::error::Error>> {
    let a = array![[0., 1.], [2., 3.]];
    let mut ridge = to_value(RidgeStats::from_batch(&a, &array![1., 2.])?)?;
    ridge["rhs"] = to_value(array![1.])?;
    assert!(from_value::<RidgeStats>(ridge).is_err());
    let mut nb = to_value(GaussianNB::fit(&a, &array![3, 4])?)?;
    nb["all"]["count"] = json!(4);
    assert!(from_value::<GaussianNB>(nb).is_err());
    let mut scale = to_value(StandardScaler::fit(&a)?)?;
    scale["m2"] = to_value(array![-3., 1.])?;
    assert!(from_value::<StandardScaler>(scale).is_err());
    Ok(())
}

#[test]
fn resume_low_count_center_reassignments_with_the_same_random_sequence()
-> Result<(), Box<dyn std::error::Error>> {
    let cfg = MiniBatchKMeans {
        init: CentroidInit::Centers(array![[0.], [10.], [500.]]),
        seed: 42,
        reassignment_ratio: 0.9,
        batch_size: 6,
        ..MiniBatchKMeans::new(3)
    };
    let mut fit = cfg.partial_fit(&array![[0.], [1.], [2.], [3.], [4.], [10.]])?;
    let saved = to_vec(&fit)?;
    let mut loaded: MiniBatchClusters = from_slice(&saved)?;
    for i in 0..13 {
        let batch = array![[0.], [0.], [1.], [i as f64]];
        fit.partial_fit(&batch)?;
        loaded.partial_fit(&batch)?;
        assert_eq!(fit.centers(), loaded.centers());
        assert_eq!(fit.counts(), loaded.counts());
        assert_eq!(fit.labels, loaded.labels);
    }
    assert_eq!(to_vec(&fit)?, to_vec(&loaded)?);
    for (key, bad) in [
        ("rng", json!([[], 0, null])),
        ("counts", to_value(array![-2., 0., 1.])?),
        ("since", json!(30)),
        ("labels", to_value(array![3usize])?),
    ] {
        let mut state: serde_json::Value = from_slice(&saved)?;
        state[key] = bad;
        assert!(from_value::<MiniBatchClusters>(state).is_err());
    }
    Ok(())
}
