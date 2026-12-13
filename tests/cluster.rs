use sklearn_rust::{cluster::KMeans, *};

#[test]
fn separated_clouds_and_degenerate_rows() -> Result<()> {
    let x = array![[0., 0.], [0., 2.], [8., 0.], [8., 2.]];
    let m = KMeans::new(2).fit(&x)?;
    assert_eq!(m.inertia, 4.);
    assert_eq!(m.labels[0], m.labels[1]);
    assert_ne!(m.labels[0], m.labels[2]);
    assert_eq!(m.labels, m.predict(&x)?);
    let same = Matrix::ones((5, 2));
    assert_eq!(KMeans::new(3).fit(&same)?.inertia, 0.);
    assert!(KMeans::new(0).fit(&x).is_err());
    Ok(())
}
