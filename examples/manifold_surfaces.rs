//! Fitted coordinates and probe values for the distance and manifold labs.
use serde_json::json;
use sklearn_rust::{
    Matrix, Result, array,
    manifold::{
        DistanceMetric, Isomap, IsomapNeighbors, LocallyLinearEmbedding, MDS, MdsInit, TSNE,
        TsneMethod, trustworthiness,
    },
};
use std::f64::consts::{FRAC_PI_4, TAU};

type Point = [f64; 2];
const CHECKS: [[usize; 2]; 5] = [[8, 13], [11, 39], [23, 23], [34, 4], [41, 27]];
const DIV: usize = 46;

fn point([i, j]: [usize; 2]) -> Point {
    [i as f64 / DIV as f64, j as f64 / DIV as f64]
}
fn sq(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}
fn points(x: &Matrix) -> Vec<Point> {
    x.outer_iter().map(|r| [r[0], r[1]]).collect()
}

fn stress() -> Result<()> {
    let x = array![
        [0.60, 0.31],
        [0.20, 0.20],
        [0.40, 0.76],
        [0.82, 0.63],
        [0.28, 0.52],
        [0.80, 0.23],
        [0.6, 0.86]
    ];
    let init = array![
        [0.21, 0.68],
        [0.23, 0.10],
        [0.50, 0.83],
        [0.66, 0.72],
        [0.15, 0.44],
        [0.8, 0.29],
        [0.69, 0.82]
    ];
    println!("export const stressMaps=[");
    for max_iter in 1..=18 {
        let fit = MDS {
            init: MdsInit::Coordinates(init.clone()),
            max_iter,
            eps: 0.,
            ..Default::default()
        }
        .fit(&x)?;
        let sites = points(&(&fit.embedding + 0.5));
        let target = fit.dissimilarity_matrix.row(0).to_vec();
        let cost = |p| {
            sites
                .iter()
                .zip(&target)
                .skip(1)
                .map(|(&s, &d)| (sq(s, p).sqrt() - d).powi(2))
                .sum::<f64>()
        };
        println!(
            "{},",
            json!([sites, target, fit.stress, CHECKS.map(|ij| cost(point(ij)))])
        );
    }
    println!("];");
    Ok(())
}

fn path() -> Result<()> {
    let path = Matrix::from_shape_fn((39, 2), |(i, j)| {
        let theta = FRAC_PI_4 + 0.40 + (TAU - 0.8) * i as f64 / 38.;
        let r = 0.36 + 0.012 * (2.7 * i as f64).sin();
        0.5 + r * if j == 0 { theta.cos() } else { theta.sin() }
    });
    let sites = points(&path);
    let length = sites.windows(2).map(|w| sq(w[0], w[1]).sqrt()).sum::<f64>();
    println!("export const trail={sites:?}, trailLength={length}, paths=[");
    for k in 2..=17 {
        let fit = Isomap {
            neighbors: IsomapNeighbors::Count(k),
            ..Isomap::new(1)
        }
        .fit(&path)?;
        let d = fit.dist_matrix.row(0).to_vec();
        let height = |p| {
            sites
                .iter()
                .zip(&d)
                .map(|(&s, &v)| (0.18 + 0.82 * v / length) * (-sq(s, p) / 0.012).exp())
                .fold(0., f64::max)
        };
        println!(
            "{},",
            json!([
                d,
                fit.reconstruction_error(),
                CHECKS.map(|ij| height(point(ij)))
            ])
        );
    }
    // Align the samples with Three.js vertices. Only the browser callouts
    // and grid skirts need interpolation between the Rust evaluations.
    let w = DIV + 1;
    let grid = Matrix::from_shape_fn((w * w, 2), |(i, j)| point([i % w, i / w])[j]);
    println!("];\nexport const localMaps=[");
    for k in 3..=12 {
        let fit = LocallyLinearEmbedding {
            n_neighbors: k,
            reg: 0.03,
            ..LocallyLinearEmbedding::new(1)
        }
        .fit(&path)?;
        let sign = (fit.embedding[[38, 0]] - fit.embedding[[0, 0]]).signum();
        let heights = fit
            .transform(&grid)?
            .column(0)
            .mapv(|v| 0.5 + 0.46 * (5. * sign * v).tanh());
        let samples = heights.mapv(|v| (v * 1e6).round() as u32).to_vec();
        println!(
            "{},",
            json!([
                samples,
                fit.reconstruction_error,
                CHECKS.map(|[i, j]| heights[i + j * w])
            ])
        );
    }
    println!("];");
    Ok(())
}

fn islands() -> Result<()> {
    let x = Matrix::from_shape_fn((60, 5), |(i, j)| {
        let group = if i % 3 == j { 3.8 } else { 0. };
        group
            + 0.75 * (0.31 * i as f64 + 1.2 * j as f64).sin()
            + 0.3 * ((11 * i + 19 * j) as f64).cos()
    });
    println!("export const islands=[");
    for perplexity in (4..=28).step_by(2) {
        let fit = TSNE {
            perplexity: perplexity as f64,
            method: TsneMethod::Exact,
            max_iter: 450,
            learning_rate: Some(20.),
            ..Default::default()
        }
        .fit(&x)?;
        let z = fit.embedding;
        let score = trustworthiness(&x, &z, 5, DistanceMetric::Euclidean)?;
        let mid = |j| {
            let col = z.column(j);
            let lo = col.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = col.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            ((lo + hi) / 2., hi - lo)
        };
        let ((u, a), (v, b)) = (mid(0), mid(1));
        let scale = 0.74 / a.max(b);
        let sites: Vec<_> = points(&z)
            .into_iter()
            .map(|[x, y]| [0.5 + (x - u) * scale, 0.5 + (y - v) * scale])
            .collect();
        let mass = |p| {
            sites
                .iter()
                .map(|&s| (-sq(s, p) / 0.011).exp())
                .sum::<f64>()
        };
        println!(
            "{},",
            json!([
                sites,
                score,
                fit.kl_divergence,
                CHECKS.map(|ij| mass(point(ij)))
            ])
        );
    }
    println!("];");
    Ok(())
}

fn main() -> Result<()> {
    println!("export const mapChecks={:?};", CHECKS.map(point));
    stress()?;
    path()?;
    islands()
}
