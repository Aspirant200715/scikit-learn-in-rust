//! Seeded binomial counts and distinct indices for sparse projections.
use super::Mt19937;
use std::collections::HashSet;

impl Mt19937 {
    /// Preserve draw order: projection signs are assigned before CSR sorting.
    pub(crate) fn subset(&mut self, n: usize, k: usize) -> Vec<usize> {
        debug_assert!(k <= n && n > 0);
        let fraction = k as f64 / n as f64;
        if fraction <= 0.01 {
            let mut seen = HashSet::with_capacity(k);
            let mut ids = Vec::with_capacity(k);
            while ids.len() < k {
                let j = self.interval(n - 1);
                if seen.insert(j) {
                    ids.push(j);
                }
            }
            ids
        } else if fraction >= 0.99 {
            let mut ids: Vec<_> = (0..k).collect();
            for i in k..n {
                let j = self.interval(i);
                if j < k {
                    ids[j] = i;
                }
            }
            ids
        } else {
            let mut ids = self.permutation(n);
            ids.truncate(k);
            ids
        }
    }

    pub(crate) fn binomial(&mut self, n: usize, prob: f64) -> usize {
        let p = prob.min(1. - prob);
        let q = 1. - p;
        let mean = n as f64 * p;
        let k = if mean <= 30. {
            // Invert the lower tail by walking adjacent probability ratios.
            let first = (n as f64 * (-p).ln_1p()).exp();
            let bound = n.min((mean + 10. * (1. + mean * q).sqrt()) as usize);
            let mut u = self.uniform();
            let (mut k, mut mass) = (0, first);
            while u > mass {
                if k == bound {
                    (u, k, mass) = (self.uniform(), 0, first);
                } else {
                    u -= mass;
                    k += 1;
                    mass *= (n - k + 1) as f64 * p / (k as f64 * q);
                }
            }
            k
        } else {
            self.btpe(n, p, q)
        };
        if prob > 0.5 { n - k } else { k }
    }

    // Kachitvichyanukul & Schmeiser's BTPE rejection sampler. The triangle
    // lies entirely under the binomial; the other three regions need a
    // probability test. Compare with the mode by recurrence, avoiding both
    // factorial overflow and subtraction of large log-gammas for wide inputs.
    fn btpe(&mut self, n: usize, p: f64, q: f64) -> usize {
        let nf = n as f64;
        let center = nf * p + p;
        let mode = center.floor();
        let mid = mode + 0.5;
        let half = (2.195 * (nf * p * q).sqrt() - 4.6 * q).floor() + 0.5;
        let (left, right) = (mid - half, mid + half);
        let c = 0.134 + 20.5 / (15.3 + mode);
        let rate = |x: f64| x * (1. + 0.5 * x);
        let l = rate((center - left) / (center - left * p));
        let r = rate((right - center) / (right * q));
        let box_end = half * (1. + 2. * c);
        let tail = box_end + c / l;
        loop {
            let u = self.uniform() * (tail + c / r);
            let mut v = self.uniform();
            if u <= half {
                return (mid + u - half * v) as usize;
            }
            let candidate = if u <= box_end {
                let x = left + (u - half) / c;
                v = c * v + 1. - (mid - x).abs() / half;
                if v > 1. {
                    continue;
                }
                x
            } else if u <= tail {
                let x = left + v.ln() / l;
                v *= (u - box_end) * l;
                x
            } else {
                let x = right - v.ln() / r;
                v *= (u - tail) * r;
                x
            };
            if !(0.0..nf + 1.).contains(&candidate) {
                continue;
            }
            let y = candidate as usize;
            let m = mode as usize;
            let mut mass = 1.;
            for j in m + 1..=y {
                mass *= (n - j + 1) as f64 * p / (j as f64 * q);
            }
            for j in y + 1..=m {
                mass *= j as f64 * q / ((n - j + 1) as f64 * p);
            }
            if v <= mass {
                return y;
            }
        }
    }
}
