//! Graph and hierarchy estimators are transductive. Export their fitted
//! observations plus independent checks of each visual interpolation.
use super::points;
use serde_json::json;
use sklearn_rust::{
    Matrix, Result,
    cluster::{
        AgglomerativeClustering, AssignLabels, Birch, ClusterCenters, HDBSCAN, OPTICS,
        SpectralAffinity, SpectralClustering, TreeCut,
    },
};
use std::f64::consts::{PI, TAU};

type Point = [f64; 2];
fn sq(a: Point, b: Point) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

pub fn render(x: &Matrix, probes: &[Point]) -> Result<()> {
    let tree = AgglomerativeClustering::new(2).fit(x)?.tree;
    println!("export const wardCuts = [");
    for k in 1..=8 {
        let labels = tree.cut(TreeCut::Count(k))?;
        let mut groups = vec![[0.; 3]; k];
        for (row, &label) in x.outer_iter().zip(&labels) {
            let g = &mut groups[label];
            g[0] += row[0];
            g[1] += row[1];
            g[2] += 1.;
        }
        for g in &mut groups {
            g[0] /= g[2];
            g[1] /= g[2];
        }
        let cost = |&p: &Point| {
            groups
                .iter()
                .map(|&[x, z, n]| n * sq(p, [x, z]) / (n + 1.))
                .fold(f64::INFINITY, f64::min)
        };
        let loss = tree
            .distances()
            .iter()
            .take(x.nrows() - k)
            .map(|d| 0.5 * d * d)
            .sum::<f64>();
        println!(
            "{},",
            json!([groups, loss, probes.iter().map(cost).collect::<Vec<_>>()])
        );
    }
    let readings = Matrix::from_shape_fn((8 * x.nrows(), 2), |(i, j)| {
        let theta = TAU * (i / x.nrows()) as f64 / 8.;
        x[[i % x.nrows(), j]] + 0.028 * if j == 0 { theta.cos() } else { theta.sin() }
    });
    println!("];\nexport const birchTrees = [");
    for tick in (2..=30).step_by(2) {
        let fit = Birch {
            threshold: tick as f64 / 100.,
            branching_factor: 5,
            n_clusters: None,
            compute_labels: false,
        }
        .fit(&readings)?;
        let groups = points(fit.subcluster_centers());
        let sizes = fit.subcluster_sizes();
        let radii = fit.subcluster_radii();
        let mass = |&p: &Point| {
            groups
                .iter()
                .enumerate()
                .map(|(i, &center)| {
                    let variance = 0.004 + radii[i].powi(2) / 2.;
                    sizes[i] as f64 * (-sq(p, center) / (2. * variance)).exp() / variance
                })
                .sum::<f64>()
                / (TAU * fit.count() as f64)
        };
        println!(
            "{},",
            json!([
                groups,
                sizes.to_vec(),
                radii.to_vec(),
                probes.iter().map(mass).collect::<Vec<_>>()
            ])
        );
    }
    let graph = OPTICS::new(4).graph(x)?;
    let order = graph.ordering().to_vec();
    let core = graph.core_distances();
    println!(
        "];\nexport const visitOrder = {order:?}, coreRadius = {:?}, prefixes = [",
        core.to_vec()
    );
    let sites = points(x);
    for end in 1..=order.len() {
        let reach = |&p: &Point| {
            order[..end]
                .iter()
                .map(|&i| core[i].max(sq(p, sites[i]).sqrt()))
                .fold(f64::INFINITY, f64::min)
        };
        println!("{},", json!([probes.iter().map(reach).collect::<Vec<_>>()]));
    }
    let arcs = Matrix::from_shape_fn((60, 2), |(i, j)| {
        if i >= 54 {
            return [
                [0.06, 0.12],
                [0.9, 0.12],
                [0.93, 0.82],
                [0.12, 0.9],
                [0.15, 0.74],
                [0.8, 0.17],
            ][i - 54][j];
        }
        let angle = PI * (i % 27) as f64 / 26.;
        let r = 0.267 + 0.022 * (i as f64 * 2.4).sin();
        let v = if j == 0 {
            0.358 + r * angle.cos()
        } else {
            0.543 - r * angle.sin()
        };
        if i < 27 { v } else { 1. - v }
    });
    let samples = points(&arcs);
    println!("];\nexport const arcSamples = {samples:?}, strengths = [");
    for k in 2..=15 {
        let fit = HDBSCAN {
            min_samples: Some(k),
            store_centers: Some(ClusterCenters::Medoid),
            ..HDBSCAN::new(6)
        }
        .fit(&arcs)?;
        let peaks = points(fit.medoids.as_ref().unwrap());
        let noise = fit.labels.iter().filter(|&&c| c < 0).count();
        let level = |&p: &Point| {
            samples
                .iter()
                .enumerate()
                .map(|(i, &a)| fit.probabilities[i] * (-sq(p, a) / 0.009).exp())
                .fold(0., f64::max)
        };
        println!(
            "{},",
            json!([
                peaks,
                noise,
                fit.probabilities.to_vec(),
                probes.iter().map(level).collect::<Vec<_>>()
            ])
        );
    }
    let rings = Matrix::from_shape_fn((88, 2), |(i, j)| {
        let (radius, angle) = if i < 60 {
            (0.355, TAU * i as f64 / 60.)
        } else {
            (0.138, TAU * (i - 60) as f64 / 28.)
        };
        let r = radius + 0.012 * (i as f64 * 1.8).sin();
        0.5 + r * if j == 0 { angle.cos() } else { angle.sin() }
    });
    let samples = points(&rings);
    println!("];\nexport const orbit = {samples:?}, partitions = [");
    for k in (5..=35).step_by(2) {
        let fit = SpectralClustering {
            affinity: SpectralAffinity::NearestNeighbors(k),
            assign_labels: AssignLabels::ClusterQr,
            ..SpectralClustering::new(2)
        }
        .fit(&rings)?;
        let ids = (0..rings.nrows())
            .filter(|&i| fit.labels[i] == fit.labels[0])
            .collect::<Vec<_>>();
        let mass = |&p: &Point| {
            ids.iter()
                .map(|&i| (-sq(p, samples[i]) / 0.006).exp())
                .sum::<f64>()
        };
        println!(
            "{},",
            json!([
                ids,
                fit.layout.eigenvalues[1],
                probes.iter().map(mass).collect::<Vec<_>>()
            ])
        );
    }
    println!("];");
    Ok(())
}
