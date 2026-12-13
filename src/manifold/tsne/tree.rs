//! Flat Barnes-Hut tree for one, two or three output coordinates. A
//! subtree occupies a contiguous range, so a force query needs no stack.
use super::repel;
use std::ops::Range;

struct Cell {
    center: [f64; 3],
    size2: f64,
    members: Range<usize>,
    end: usize,
}

pub(super) struct Tree {
    cells: Vec<Cell>,
    order: Vec<usize>,
    rank: Vec<usize>,
    theta2: f64,
}

impl Tree {
    pub fn build(z: &[f64], dim: usize, angle: f64) -> Self {
        let n = z.len() / dim;
        let mut tree = Self {
            cells: Vec::with_capacity(n),
            order: (0..n).collect(),
            rank: vec![0; n],
            theta2: angle * angle,
        };
        tree.split(z, dim, 0..n, 0);
        for (pos, &i) in tree.order.iter().enumerate() {
            tree.rank[i] = pos;
        }
        tree
    }

    fn split(&mut self, z: &[f64], dim: usize, range: Range<usize>, depth: u32) {
        let mut low = [f64::INFINITY; 3];
        let mut high = [f64::NEG_INFINITY; 3];
        let mut center = [0.; 3];
        for &i in &self.order[range.clone()] {
            for j in 0..dim {
                let a = z[i * dim + j];
                low[j] = low[j].min(a);
                high[j] = high[j].max(a);
                center[j] += a;
            }
        }
        let mut width = 0_f64;
        let mut mid = [0.; 3];
        for j in 0..dim {
            center[j] /= range.len() as f64;
            width = width.max(high[j] - low[j]);
            mid[j] = low[j] * 0.5 + high[j] * 0.5;
        }
        let id = self.cells.len();
        self.cells.push(Cell {
            center,
            size2: width * width,
            members: range.clone(),
            end: id + 1,
        });
        if range.len() <= 4 || width == 0. || depth >= 64 {
            return;
        }
        let octant = |i: usize| {
            (0..dim).fold(0, |mask, j| {
                mask | ((z[i * dim + j] > mid[j]) as usize) << j
            })
        };
        // Stable counting partition, reusing the future inverse permutation.
        let mut counts = [0; 8];
        for &i in &self.order[range.clone()] {
            counts[octant(i)] += 1;
        }
        if counts.contains(&range.len()) {
            return;
        }
        let mut offsets = [range.start; 8];
        for j in 1..8 {
            offsets[j] = offsets[j - 1] + counts[j - 1];
        }
        for &i in &self.order[range.clone()] {
            let slot = &mut offsets[octant(i)];
            self.rank[*slot] = i;
            *slot += 1;
        }
        self.order[range.clone()].copy_from_slice(&self.rank[range]);
        for (end, count) in offsets.into_iter().zip(counts) {
            if count > 0 {
                self.split(z, dim, end - count..end, depth + 1);
            }
        }
        self.cells[id].end = self.cells.len();
    }

    pub fn force(&self, z: &[f64], i: usize, grad: &mut [f64], df: f64) -> f64 {
        let dim = grad.len();
        let row = &z[i * dim..][..dim];
        let mut at = 0;
        let mut total = 0.;
        while at < self.cells.len() {
            let cell = &self.cells[at];
            let center = &cell.center[..dim];
            let d2 = super::squared(row, center);
            if !cell.members.contains(&self.rank[i]) && cell.size2 < self.theta2 * d2 {
                total += repel(row, center, grad, df, d2, cell.members.len() as f64);
                at = cell.end;
            } else {
                at += 1;
                if cell.end != at {
                    continue;
                }
                for &j in &self.order[cell.members.clone()] {
                    if j == i {
                        continue;
                    }
                    let other = &z[j * dim..][..dim];
                    total += repel(row, other, grad, df, super::squared(row, other), 1.);
                }
            }
        }
        total
    }
}
