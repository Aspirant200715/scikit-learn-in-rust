use crate::{Algorithm, data::Data};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sklearn_rust::{
    Labels,
    cluster::{MiniBatchClusters, MiniBatchKMeans},
    linear_model::RidgeStats,
    naive_bayes::GaussianNB,
};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{BufReader, BufWriter, Write},
    path::Path,
};

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Model {
    Ridge {
        alpha: f64,
        stats: RidgeStats,
    },
    GaussianNb {
        classes: Vec<String>,
        stats: GaussianNB,
    },
    #[serde(rename = "mini-batch-kmeans")]
    MiniBatchKMeans {
        stats: Box<MiniBatchClusters>,
    },
}

#[derive(Serialize, Deserialize)]
pub struct Checkpoint {
    version: u32,
    pub features: Vec<String>,
    pub target: Option<String>,
    pub model: Model,
}

// Keep existing class IDs stable even when a later CSV introduces new names.
fn codes(classes: &mut Vec<String>, y: &[String]) -> Labels {
    let mut lookup: HashMap<_, _> = classes
        .iter()
        .enumerate()
        .map(|(k, name)| (name, k))
        .collect();
    let mut added = vec![];
    let labels = Labels::from_iter(y.iter().map(|name| {
        let next = lookup.len();
        *lookup.entry(name).or_insert_with(|| {
            added.push(name.clone());
            next
        })
    }));
    classes.extend(added);
    labels
}

fn unique(names: &[String]) -> bool {
    !names.is_empty()
        && names.iter().all(|s| !s.is_empty())
        && names.iter().collect::<HashSet<_>>().len() == names.len()
}

impl Checkpoint {
    pub fn fit(
        data: &mut Data,
        target: Option<String>,
        algo: Algorithm,
        alpha: Option<f64>,
        clusters: Option<u32>,
        seed: Option<u32>,
    ) -> Result<Self> {
        let first = data.next_batch()?.context("no training rows")?;
        let model = match algo {
            Algorithm::Ridge => {
                let alpha = alpha.unwrap_or(1.);
                ensure!(alpha.is_finite() && alpha > 0., "expected positive --alpha");
                let stats = RidgeStats::from_batch(&first.x, &first.numeric()?)
                    .map_err(anyhow::Error::msg)?;
                Model::Ridge { stats, alpha }
            }
            Algorithm::GaussianNb => {
                let mut classes = Vec::new();
                let stats = GaussianNB::fit(&first.x, &codes(&mut classes, &first.targets))
                    .map_err(anyhow::Error::msg)?;
                Model::GaussianNb { stats, classes }
            }
            Algorithm::MiniBatchKMeans => {
                let config = MiniBatchKMeans {
                    n_clusters: clusters.unwrap_or(8) as usize,
                    seed: seed.unwrap_or(0),
                    batch_size: data.batch_size,
                    compute_labels: false,
                    ..Default::default()
                };
                ensure!(
                    first.x.nrows() >= config.n_clusters,
                    "the first batch must contain at least {} rows; check --batch-size and --clusters",
                    config.n_clusters
                );
                let stats = config.partial_fit(&first.x).map_err(anyhow::Error::msg)?;
                Model::MiniBatchKMeans {
                    stats: Box::new(stats),
                }
            }
        };
        let mut ckpt = Self {
            version: 1,
            features: data.features.clone(),
            target,
            model,
        };
        ckpt.update(data)?;
        Ok(ckpt)
    }
    pub fn update(&mut self, data: &mut Data) -> Result<()> {
        while let Some(batch) = data.next_batch()? {
            match &mut self.model {
                Model::Ridge { stats, .. } => stats.partial_fit(&batch.x, &batch.numeric()?),
                Model::GaussianNb { stats, classes } => {
                    stats.partial_fit(&batch.x, &codes(classes, &batch.targets))
                }
                Model::MiniBatchKMeans { stats } => stats.partial_fit(&batch.x),
            }
            .map_err(anyhow::Error::msg)?;
        }
        Ok(())
    }
    pub fn summary(&self) -> serde_json::Value {
        let (name, rows) = match &self.model {
            Model::Ridge { stats, .. } => ("ridge", stats.count()),
            Model::GaussianNb { stats, .. } => ("gaussian-nb", stats.count()),
            Model::MiniBatchKMeans { stats } => ("mini-batch-kmeans", stats.count()),
        };
        let mut info = serde_json::json!({"version":self.version,"algorithm":name,
            "target":self.target,"features":self.features,"rows":rows});
        match &self.model {
            Model::Ridge { alpha, .. } => info["alpha"] = serde_json::json!(alpha),
            Model::GaussianNb { classes, .. } => info["classes"] = serde_json::json!(classes),
            Model::MiniBatchKMeans { stats } => {
                info["clusters"] = serde_json::json!(stats.centers().nrows());
                info["steps"] = serde_json::json!(stats.n_steps);
            }
        }
        info
    }
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let ckpt: Self =
            serde_json::from_reader(BufReader::new(file)).context("invalid checkpoint")?;
        ensure!(
            ckpt.version == 1,
            "unsupported checkpoint version {}",
            ckpt.version
        );
        ensure!(
            unique(&ckpt.features)
                && match &ckpt.model {
                    Model::MiniBatchKMeans { .. } => ckpt.target.is_none(),
                    _ => ckpt
                        .target
                        .as_ref()
                        .is_some_and(|s| !s.is_empty() && !ckpt.features.contains(s)),
                },
            "invalid checkpoint header"
        );
        let width = match &ckpt.model {
            Model::Ridge { stats, alpha } => {
                ensure!(*alpha > 0. && alpha.is_finite(), "invalid alpha");
                stats.n_features()
            }
            Model::GaussianNb { classes, stats } => {
                ensure!(
                    unique(classes) && stats.classes().into_iter().eq(0..classes.len()),
                    "invalid class mapping"
                );
                stats.n_features()
            }
            Model::MiniBatchKMeans { stats } => stats.centers().ncols(),
        };
        ensure!(
            width == ckpt.features.len(),
            "checkpoint feature count mismatch"
        );
        Ok(ckpt)
    }
    pub fn save(&self, path: &Path, replace: bool) -> Result<()> {
        if let Model::Ridge { alpha, stats } = &self.model {
            stats.solve(*alpha).map_err(anyhow::Error::msg)?;
        }
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        {
            let mut writer = BufWriter::new(tmp.as_file_mut());
            serde_json::to_writer(&mut writer, self)?;
            writer.flush()?;
        }
        tmp.as_file().sync_all()?;
        // Reject non-finite statistics (JSON null) and incomplete snapshots
        // before an atomic rename can replace the last usable checkpoint.
        Self::load(tmp.path())?;
        if replace {
            tmp.persist(path)?;
        } else {
            tmp.persist_noclobber(path)
                .with_context(|| format!("creating new checkpoint {}", path.display()))?;
        }
        eprintln!("{}", self.summary());
        Ok(())
    }
}
