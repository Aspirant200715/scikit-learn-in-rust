//! Shared, same-host CSR files. No feature matrix goes through JSON.
use crate::Request;
use anyhow::{Context, Error, Result, ensure};
use sklearn_rust::{Labels, Vector, csr::CsrMatrix};
use std::{fs::File, io::Read, path::Path};

pub const TOPICS: [&str; 4] = ["CCAT", "ECAT", "GCAT", "MCAT"];

fn read<T: bytemuck::Pod>(path: &Path, len: usize) -> Result<Vec<T>> {
    let mut f = File::open(path)?;
    let bytes = len
        .checked_mul(size_of::<T>())
        .context("CSR length overflow")?;
    ensure!(
        f.metadata()?.len() == bytes as u64,
        "incorrect CSR file length"
    );
    let mut values = vec![T::zeroed(); len];
    f.read_exact(bytemuck::cast_slice_mut(&mut values))?;
    Ok(values)
}

impl Request {
    /// MovieLens has at most two unit entries per row. Keep just their IDs
    /// on disk; an unseen user or movie contributes no coefficient.
    fn rating_matrix(&self, name: &str, rows: usize) -> Result<CsrMatrix> {
        let root = self.prepared.as_ref().context("missing rating inputs")?;
        let pairs: Vec<[u32; 2]> = read(&root.join(format!("{name}.ids")), rows)?;
        let mut offsets = Vec::with_capacity(rows + 1);
        let mut indices = Vec::with_capacity(rows * 2);
        offsets.push(0);
        for pair in pairs {
            for id in pair {
                if id != u32::MAX {
                    indices.push(id as usize);
                }
            }
            offsets.push(indices.len());
        }
        let values = vec![1.; indices.len()];
        CsrMatrix::new((rows, self.job.features), offsets, indices, values).map_err(Error::msg)
    }

    pub fn rating_targets(&self) -> Result<Vector> {
        let root = self.prepared.as_ref().context("missing rating inputs")?;
        Ok(Vector::from_vec(read(
            &root.join("train.labels"),
            self.job.train,
        )?))
    }

    pub fn sparse(&self, train: bool) -> Result<CsrMatrix> {
        let root = self.prepared.as_ref().context("missing CSR inputs")?;
        let (name, rows) = if train {
            ("train", self.job.train)
        } else {
            ("test", self.job.test)
        };
        if self.job.case == crate::Case::Movielens {
            return self.rating_matrix(name, rows);
        }
        let offsets: Vec<usize> = read(&root.join(format!("{name}.offsets")), rows + 1)?;
        let nnz = offsets[rows];
        ensure!(
            nnz <= rows.saturating_mul(self.job.features),
            "too many CSR entries"
        );
        let indices = read(&root.join(format!("{name}.indices")), nnz)?;
        let values = read(&root.join(format!("{name}.values")), nnz)?;
        CsrMatrix::new((rows, self.job.features), offsets, indices, values).map_err(Error::msg)
    }

    pub fn topic_labels(&self) -> Result<[Labels; TOPICS.len()]> {
        let root = self.prepared.as_ref().context("missing training topics")?;
        let masks: Vec<u8> = read(&root.join("train.topics"), self.job.train)?;
        Ok(std::array::from_fn(|bit| {
            Labels::from_iter(masks.iter().map(|m| usize::from((m >> bit) & 1)))
        }))
    }
}

/// Pack four binary decisions per document after the prediction clock stops.
pub fn pack_topics(columns: Vec<Labels>, rows: usize) -> Result<Vec<f64>> {
    ensure!(columns.len() == TOPICS.len(), "wrong number of topics");
    let mut masks = vec![0_u8; rows];
    for (bit, column) in columns.into_iter().enumerate() {
        ensure!(column.len() == rows, "missing topic predictions");
        for (mask, &label) in masks.iter_mut().zip(&column) {
            ensure!(label <= 1, "invalid topic prediction");
            *mask |= (label as u8) << bit;
        }
    }
    Ok(masks.into_iter().map(f64::from).collect())
}
