use sklearn_rust::{
    array,
    metrics::native::{self, ClassificationStats},
};

#[test]
fn uneven_chunks_and_shards_match_whole_vector_scores() {
    let actual = array![9, 1, 1, 9, 9, 2, 2];
    let predicted = array![9, 1, 9, 9, 1, 2, usize::MAX];
    let mut stats = ClassificationStats::from_batch(&array![9, 1], &array![9, 1]).unwrap();
    stats
        .partial_fit(&array![1, 9, 9, 2], &array![9, 9, 1, 2])
        .unwrap();
    stats
        .merge(&ClassificationStats::from_batch(&array![2], &array![usize::MAX]).unwrap())
        .unwrap();
    assert_eq!(stats.count(), 7);
    assert_eq!(stats.support(9), 3);
    assert_eq!(stats.support(usize::MAX), 0);
    assert_eq!(
        stats.accuracy(),
        native::accuracy_score(&actual, &predicted)
    );
    assert_eq!(
        stats.balanced_accuracy(),
        native::balanced_accuracy_score(&actual, &predicted)
    );
    for label in [1, 2, 9, 11, usize::MAX] {
        assert_eq!(
            stats.f1(label),
            native::f1_score(&actual, &predicted, label)
        );
    }
}

#[test]
fn failed_updates_leave_counts_intact() {
    let mut stats = ClassificationStats::default();
    assert!(stats.accuracy().is_err());
    stats.partial_fit(&array![7], &array![7]).unwrap();
    assert!(stats.partial_fit(&array![1], &array![2, 3]).is_err());
    for _ in 1..usize::BITS {
        stats.merge(&stats.clone()).unwrap();
    }
    let n = stats.count();
    assert!(stats.merge(&stats.clone()).is_err());
    assert_eq!(stats.count(), n);
    assert_eq!(stats.f1(7), Ok(1.));
}
