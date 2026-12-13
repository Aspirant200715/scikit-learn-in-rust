//! Rotate two unit vectors in disjoint planes. Before projection their
//! squared distance is always two. After projection it depends on both angles.
use sklearn_rust::{Matrix, Result, csr::CsrMatrix, random_projection::SparseRandomProjection};
use std::f64::consts::TAU;

fn main() -> Result<()> {
    // Four disjoint 16-feature blocks, each of unit Euclidean norm.
    let basis = CsrMatrix::new(
        (4, 256),
        vec![0, 16, 32, 48, 64],
        (0..64).collect(),
        vec![0.25; 64],
    )?;
    let probes = [
        [0., 0.],
        [0.25, 0.5],
        [0.61, 0.39],
        [0.75, 0.1],
        [0.02, 0.89],
    ];
    let points = Matrix::from_shape_fn((2 * probes.len(), 256), |(i, j)| {
        let side = i % 2;
        let a = probes[i / 2][side] * TAU;
        match j / 16 {
            b if b == 2 * side => a.cos() / 4.,
            b if b == 2 * side + 1 => a.sin() / 4.,
            _ => 0.,
        }
    });
    println!("export const angleChecks = {probes:?};");
    println!("export const sketches = [");
    for k in (8..=128).step_by(8) {
        let fit = SparseRandomProjection::new(k).fit(&basis)?;
        let z = fit.transform_sparse(&basis)?;
        // The browser needs only the 4 × 4 Gram matrix to evaluate any pair.
        let mapped = z.to_dense();
        let gram = mapped.dot(&mapped.t());
        let projected = fit.transform(&points)?;
        let reference: Vec<_> = (0..probes.len())
            .map(|i| {
                let delta = &projected.row(2 * i) - &projected.row(2 * i + 1);
                delta.dot(&delta) / 2.
            })
            .collect();
        println!(
            "[{:?}, {}, {reference:?}],",
            gram.as_slice().unwrap(),
            z.nnz()
        );
    }
    println!("];");
    Ok(())
}
