//! Limited-memory inverse-Hessian products with a backtracking Armijo search.
use crate::Result;
use std::collections::VecDeque;

const MEMORY: usize = 10;

struct Pair {
    step: Vec<f64>,
    change: Vec<f64>,
    curvature: f64,
    alpha: f64,
}

pub(super) struct Solution {
    pub params: Vec<f64>,
    pub iterations: usize,
    pub gradient_norm: f64,
    pub loss: f64,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn add(x: &mut [f64], scale: f64, y: &[f64]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += scale * b;
    }
}

// The two-loop recursion stores a fixed number of vectors, never a square Hessian.
fn direction(history: &mut VecDeque<Pair>, gradient: &[f64]) -> Vec<f64> {
    let mut d = gradient.to_vec();
    for pair in history.iter_mut().rev() {
        pair.alpha = dot(&pair.step, &d) / pair.curvature;
        add(&mut d, -pair.alpha, &pair.change);
    }
    if let Some(pair) = history.back() {
        let scale = pair.curvature / dot(&pair.change, &pair.change);
        for v in &mut d {
            *v *= scale;
        }
    }
    for pair in history {
        let beta = dot(&pair.change, &d) / pair.curvature;
        add(&mut d, pair.alpha - beta, &pair.step);
    }
    d.iter_mut().for_each(|v| *v = -*v);
    d
}

pub(super) fn minimize(
    dim: usize,
    max_iter: usize,
    tol: f64,
    evaluate: impl Fn(&[f64], &mut [f64]) -> f64,
) -> Result<Solution> {
    let mut params = vec![0.; dim];
    let mut gradient = params.clone();
    let mut loss = evaluate(&params, &mut gradient);
    if !loss.is_finite() || gradient.iter().any(|v| !v.is_finite()) {
        return Err("invalid objective; rescale features or weights");
    }
    let mut history = VecDeque::with_capacity(MEMORY);
    let mut trial = params.clone();
    let mut next_grad = gradient.clone();
    let mut iterations = 0;
    while iterations < max_iter && gradient.iter().any(|v| v.abs() > tol) {
        let mut d = direction(&mut history, &gradient);
        let mut slope = dot(&gradient, &d);
        if !slope.is_finite() || slope >= 0. {
            history.clear();
            d = direction(&mut history, &gradient);
            slope = dot(&gradient, &d);
        }
        if !slope.is_finite() {
            return Err("gradient overflow; rescale features");
        }
        let mut rate = if history.is_empty() {
            1. / (-slope).sqrt().max(1.)
        } else {
            1.
        };
        let mut accepted = false;
        for _ in 0..50 {
            trial.copy_from_slice(&params);
            add(&mut trial, rate, &d);
            next_grad.fill(0.);
            let candidate = evaluate(&trial, &mut next_grad);
            if candidate.is_finite()
                && candidate <= loss + 1e-4 * rate * slope
                && next_grad.iter().all(|v| v.is_finite())
            {
                loss = candidate;
                accepted = true;
                break;
            }
            rate *= 0.5;
        }
        if !accepted {
            break;
        }
        std::mem::swap(&mut params, &mut trial);
        std::mem::swap(&mut gradient, &mut next_grad);
        let step: Vec<_> = params.iter().zip(&trial).map(|(a, b)| a - b).collect();
        let change: Vec<_> = gradient
            .iter()
            .zip(&next_grad)
            .map(|(a, b)| a - b)
            .collect();
        let curvature = dot(&step, &change);
        if curvature > 1e-12 * dot(&step, &step).sqrt() * dot(&change, &change).sqrt() {
            if history.len() == MEMORY {
                history.pop_front();
            }
            history.push_back(Pair {
                step,
                change,
                curvature,
                alpha: 0.,
            });
        }
        iterations += 1;
    }
    let gradient_norm = gradient.iter().map(|v| v.abs()).fold(0., f64::max);
    Ok(Solution {
        params,
        iterations,
        gradient_norm,
        loss,
    })
}
