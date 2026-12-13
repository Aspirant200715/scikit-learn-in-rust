//! Numeric dictionaries, text and single-channel image features.
use crate::{Matrix, Result, Vector, check};
use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "full")]
pub use ferrolearn_preprocess::{CountVectorizer, TfidfTransformer};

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
}

fn tokenize(docs: &[impl AsRef<str>]) -> Vec<Record> {
    docs.iter()
        .map(|doc| {
            let mut row = Record::new();
            for word in doc
                .as_ref()
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric() && c != '_')
            {
                if word.chars().count() >= 2 {
                    *row.entry(word.into()).or_default() += 1.;
                }
            }
            row
        })
        .collect()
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
        Ok(normalize(FeatureHasher(self.0).transform(&tokenize(docs))?))
    }
}

pub struct TfidfVectorizer {
    pub dictionary: DictVectorizer,
    idf: Vector,
}

impl TfidfVectorizer {
    pub fn fit(docs: &[impl AsRef<str>]) -> Result<Self> {
        let rows = tokenize(docs);
        let dictionary = DictVectorizer::fit(&rows);
        if dictionary.vocabulary.is_empty() {
            return Err("empty vocabulary");
        }
        let mut df = Vector::ones(dictionary.vocabulary.len());
        for term in rows.iter().flat_map(Record::keys) {
            df[dictionary.vocabulary.binary_search(term).unwrap()] += 1.;
        }
        let idf = df.mapv(|d| ((docs.len() as f64 + 1.) / d).ln() + 1.);
        Ok(Self { dictionary, idf })
    }

    pub fn transform(&self, docs: &[impl AsRef<str>]) -> Matrix {
        normalize(self.dictionary.transform(&tokenize(docs)) * &self.idf)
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
