//! Train the clustering gallery in Rust and emit small, inspectable models.
//! Each slider position also carries predictions for five independent probes.
use serde_json::json;
#[path = "cluster_surfaces/hierarchy.rs"]
mod hierarchy;
use sklearn_rust::{
    Matrix, Result, array,
    cluster::{
        AffinityPropagation, BisectingKMeans, BisectingNode, CentroidInit, KMeans, MeanShift,
        MiniBatchKMeans, Preference,
    },
};

fn points(a: &Matrix) -> Vec<[f64; 2]> {
    a.outer_iter().map(|r| [r[0], r[1]]).collect()
}

fn batch(step: usize) -> Matrix {
    // Two groups drifting in parallel. Four observations surround each mean.
    let d = step as f64 * 0.025;
    Matrix::from_shape_fn((8, 2), |(i, j)| {
        let center = if i / 4 == j { 0.18 } else { 0.59 };
        let offset = if i & (1 << j) == 0 { -0.043 } else { 0.043 };
        center + d + offset
    })
}

fn main() -> Result<()> {
    let x = array![
        [0.24, 0.67],
        [0.29, 0.56],
        [0.13, 0.58],
        [0.13, 0.71],
        [0.24, 0.81],
        [0.61, 0.29],
        [0.49, 0.24],
        [0.64, 0.17],
        [0.7, 0.32],
        [0.57, 0.4],
        [0.71, 0.68],
        [0.81, 0.59],
        [0.84, 0.75],
        [0.72, 0.8],
        [0.65, 0.62]
    ];
    let probes = array![
        [0.15, 0.15],
        [0.94, 0.27],
        [0.42, 0.65],
        [0.52, 0.53],
        [0.86, 0.89]
    ];
    println!(
        "export const sites = {:?}, clusterChecks = {:?};",
        points(&x),
        points(&probes)
    );
    println!("export const lloyd = [");
    for k in 1..=5 {
        let init = CentroidInit::Centers(x.select(sklearn_rust::Axis(0), &[0, 5, 10, 1, 6][..k]));
        let fit = KMeans::new(k).fit_with_options(&x, None, &init, None, 0.)?;
        println!(
            "{},",
            json!([
                points(&fit.centers),
                fit.inertia,
                fit.predict(&probes)?.to_vec()
            ])
        );
    }
    println!("];\nexport const stream = [");
    let cfg = MiniBatchKMeans {
        init: CentroidInit::Centers(array![[0.18, 0.59], [0.59, 0.18]]),
        ..MiniBatchKMeans::new(2)
    };
    let mut fit = cfg.partial_fit(&batch(0))?;
    for step in 0..=12 {
        let latest = batch(step);
        if step > 0 {
            fit.partial_fit(&latest)?;
        }
        let distances = fit
            .transform(&probes)?
            .outer_iter()
            .map(|r| r[0].min(r[1]))
            .collect::<Vec<_>>();
        println!(
            "{},",
            json!([
                points(fit.centers()),
                points(&latest),
                fit.inertia,
                distances
            ])
        );
    }
    println!("];\nexport const divisions = [");
    let grid = Matrix::from_shape_fn((41 * 41, 2), |(i, j)| {
        (if j == 0 { i % 41 } else { i / 41 }) as f64 / 40.
    });
    for k in 2..=8 {
        let fit = BisectingKMeans {
            init: CentroidInit::KMeansPlusPlus,
            n_init: 5,
            seed: 7,
            ..BisectingKMeans::new(k)
        }
        .fit(&x)?;
        let tree: Vec<_> = fit
            .hierarchy()
            .map(|node| match node {
                BisectingNode::Leaf(id) => json!(id),
                BisectingNode::Split { left, centers } => {
                    json!([left, centers.row(0).to_vec(), centers.row(1).to_vec()])
                }
            })
            .collect();
        let diff = fit
            .predict(&grid)?
            .iter()
            .zip(fit.leaves.predict(&grid)?)
            .filter(|(a, b)| **a != *b)
            .count();
        println!(
            "{},",
            json!([
                points(&fit.centers),
                tree,
                diff,
                fit.predict(&probes)?.to_vec()
            ])
        );
    }
    println!("];\nexport const modes = [");
    for tick in (12..=60).step_by(2) {
        let fit = MeanShift::new(tick as f64 / 100.).fit(&x)?;
        let volume = |p: [f64; 2]| {
            x.outer_iter()
                .map(|r| {
                    let d = (p[0] - r[0]).powi(2) + (p[1] - r[1]).powi(2);
                    (1. - d / fit.bandwidth.powi(2)).max(0.)
                })
                .sum::<f64>()
        };
        let levels = points(&probes).into_iter().map(volume).collect::<Vec<_>>();
        println!(
            "{},",
            json!([points(fit.centers()), fit.iterations, levels])
        );
    }
    println!("];\nexport const exemplars = [");
    for tick in (2..=80).step_by(2) {
        let cfg = AffinityPropagation {
            preference: Preference::Shared(-(tick as f64) / 100.),
            damping: 0.75,
            seed: 7,
            max_iter: 500,
            ..Default::default()
        };
        let fit = cfg.fit(&x)?;
        assert!(fit.converged);
        println!(
            "{},",
            json!([
                fit.center_indices,
                fit.iterations,
                fit.predict(&probes)?.to_vec()
            ])
        );
    }
    println!("];");
    hierarchy::render(&x, &points(&probes))
}
