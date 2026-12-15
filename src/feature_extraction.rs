//! Numeric dictionaries, text and single-channel image features.
use crate::{Matrix, Result, check, csr::CsrMatrix};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "full")]
pub use ferrolearn_preprocess as backend;

mod text;
pub use text::{CountVectorizer, TfidfTransformer, TfidfVectorizer};

pub type Record = BTreeMap<String, f64>;
pub struct DictVectorizer {
    pub vocabulary: Vec<String>,
}

impl DictVectorizer {
    pub fn fit(rows: &[Record]) -> Self {
        let terms: BTreeSet<_> = rows.iter().flat_map(|row| row.keys()).cloned().collect();
        Self {
            vocabulary: terms.into_iter().collect(),
        }
    }

    pub fn transform(&self, rows: &[Record]) -> Matrix {
        let mut x = Matrix::zeros((rows.len(), self.vocabulary.len()));
        for (i, row) in rows.iter().enumerate() {
            for (key, &value) in row {
                if let Ok(j) = self.vocabulary.binary_search(key) {
                    x[[i, j]] = value;
                }
            }
        }
        x
    }
}

pub struct FeatureHasher(pub usize);

fn hashed(key: &str, width: usize) -> (usize, f64) {
    let h = murmur3::murmur3_32(&mut key.as_bytes(), 0).expect("in-memory byte slice") as i32;
    (
        h.unsigned_abs() as usize % width,
        if h < 0 { -1. } else { 1. },
    )
}

impl FeatureHasher {
    /// Return the column and sign for one unit-valued feature without a dense row.
    pub fn signed_hash(&self, key: &str) -> Result<(usize, f64)> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        Ok(hashed(key, self.0))
    }

    pub fn transform(&self, rows: &[Record]) -> Result<Matrix> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        let mut x = Matrix::zeros((rows.len(), self.0));
        for (i, row) in rows.iter().enumerate() {
            for (key, &v) in row {
                let (j, sign) = hashed(key, self.0);
                x[[i, j]] += v * sign;
            }
        }
        Ok(x)
    }

    pub fn transform_sparse(&self, rows: &[Record]) -> Result<CsrMatrix> {
        if self.0 == 0 {
            return Err("zero hash width");
        }
        let mut offsets = Vec::with_capacity(rows.len() + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        offsets.push(0);
        let mut acc = BTreeMap::new();
        for row in rows {
            acc.clear();
            for (key, &v) in row {
                let (j, sign) = hashed(key, self.0);
                *acc.entry(j).or_insert(0.0) += v * sign;
            }
            for (j, v) in acc.iter() {
                if *v != 0.0 {
                    indices.push(*j);
                    values.push(*v);
                }
            }
            offsets.push(indices.len());
        }
        CsrMatrix::new((rows.len(), self.0), offsets, indices, values)
    }
}

fn tokenize(doc: &str) -> Record {
    let mut row = Record::new();
    for word in doc
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric() && c != '_')
    {
        if word.chars().nth(1).is_some() {
            *row.entry(word.into()).or_default() += 1.;
        }
    }
    row
}

fn normalize(mut x: Matrix) -> Matrix {
    for mut row in x.rows_mut() {
        let norm = row.dot(&row).sqrt();
        if norm > 0. {
            row /= norm;
        }
    }
    x
}

pub struct HashingVectorizer(pub usize);
impl HashingVectorizer {
    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Result<Matrix> {
        let rows: Vec<_> = docs.iter().map(|d| tokenize(d.as_ref())).collect();
        Ok(normalize(FeatureHasher(self.0).transform(&rows)?))
    }

    pub fn transform_sparse(&self, docs: &[impl AsRef<str>]) -> Result<CsrMatrix> {
        let rows: Vec<_> = docs.iter().map(|d| tokenize(d.as_ref())).collect();
        let csr = FeatureHasher(self.0).transform_sparse(&rows)?;
        let shape = csr.shape();
        let (offsets, indices, mut values) = csr.into_parts();
        for i in 0..shape.0 {
            let range = offsets[i]..offsets[i + 1];
            let norm = values[range.clone()]
                .iter()
                .map(|v| v * v)
                .sum::<f64>()
                .sqrt();
            if norm > 0. {
                for v in &mut values[range] {
                    *v /= norm;
                }
            }
        }
        CsrMatrix::new(shape, offsets, indices, values)
    }
}

/// Every valid, overlapping patch, flattened in row-major order.
pub struct PatchExtractor(pub usize, pub usize);
impl PatchExtractor {
    pub fn transform(&self, image: &Matrix) -> Result<Matrix> {
        check(image, image.ncols())?;
        let (h, w) = (self.0, self.1);
        if h == 0 || w == 0 || h > image.nrows() || w > image.ncols() {
            return Err("invalid patch size");
        }
        let stride = image.ncols() - w + 1;
        Ok(Matrix::from_shape_fn(
            ((image.nrows() - h + 1) * stride, h * w),
            |(i, j)| image[[i / stride + j / w, i % stride + j % w]],
        ))
    }
}
