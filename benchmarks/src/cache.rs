//! Opt-in public inputs. Only `dataset fetch` may contact the archive.
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};
use tempfile::NamedTempFile;

#[derive(serde::Serialize)]
pub struct Asset {
    url: &'static str,
    bytes: u64,
    sha256: &'static str,
}

#[derive(serde::Serialize)]
pub struct Dataset {
    pub id: &'static str,
    shape: &'static str,
    source: &'static str,
    terms: &'static str,
    files: &'static [Asset],
}

const UCI: &str = "UCI · CC BY 4.0";

pub const COVERTYPE: Dataset = Dataset {
    terms: UCI,
    id: "covertype",
    shape: "581,012 rows × 54 predictors",
    source: "https://archive.ics.uci.edu/dataset/31/covertype",
    files: &[Asset {
        url: "https://archive.ics.uci.edu/ml/machine-learning-databases/covtype/covtype.data.gz",
        bytes: 11_240_707,
        sha256: "614360d0257557dd1792834a85a1cdebfadc3c4f30b011d56afee7ffb5b15771",
    }],
};

pub const ADULT: Dataset = Dataset {
    terms: UCI,
    id: "adult",
    shape: "48,842 rows × 14 predictors",
    source: "https://archive.ics.uci.edu/dataset/2/adult",
    files: &[
        Asset {
            url: "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
            bytes: 3_974_305,
            sha256: "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
        },
        Asset {
            url: "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
            bytes: 2_003_153,
            sha256: "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
        },
    ],
};

pub const BIKE: Dataset = Dataset {
    terms: UCI,
    id: "bike",
    shape: "17,379 hourly observations",
    source: "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
    files: &[Asset {
        url: "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        bytes: 279_992,
        sha256: "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    }],
};

pub const POKER: Dataset = Dataset {
    terms: UCI,
    id: "poker",
    shape: "1,025,010 hands × 10 predictors",
    source: "https://archive.ics.uci.edu/dataset/158/poker+hand",
    files: &[
        Asset {
            url: "https://archive.ics.uci.edu/ml/machine-learning-databases/poker/poker-hand-training-true.data",
            bytes: 613_694,
            sha256: "37becdf87d5f8cbf2b91d6471e965a25b86cb4a6d878c0f94a4025969fca464f",
        },
        Asset {
            url: "https://archive.ics.uci.edu/ml/machine-learning-databases/poker/poker-hand-testing.data",
            bytes: 24_538_333,
            sha256: "3cd75958e19dd321ed5ca3f7f154c0f6aad544aab9f37731ac545b5f66b232c7",
        },
    ],
};

pub const YEAR: Dataset = Dataset {
    terms: UCI,
    id: "year",
    shape: "515,345 songs × 90 predictors",
    source: "https://archive.ics.uci.edu/dataset/203/yearpredictionmsd",
    files: &[Asset {
        url: "https://archive.ics.uci.edu/ml/machine-learning-databases/00203/YearPredictionMSD.txt.zip",
        bytes: 211_011_981,
        sha256: "06f801af323bb7798e800583acce4ea1ed2697ac12c23f4424aea0a7a3d09e11",
    }],
};

pub const HIGGS: Dataset = Dataset {
    terms: UCI,
    id: "higgs",
    shape: "11,000,000 rows × 28 predictors",
    source: "https://archive.ics.uci.edu/dataset/280/higgs",
    files: &[Asset {
        url: "https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz",
        bytes: 2_816_407_858,
        sha256: "ea302c18164d4e3d916a1e2e83a9a8d07069fa6ebc7771e4c0540d54e593b698",
    }],
};

pub const SUSY: Dataset = Dataset {
    terms: UCI,
    id: "susy",
    shape: "5,000,000 rows × 18 predictors",
    source: "https://archive.ics.uci.edu/dataset/279/susy",
    files: &[Asset {
        url: "https://archive.ics.uci.edu/ml/machine-learning-databases/00279/SUSY.csv.gz",
        bytes: 922_377_711,
        sha256: "be56cb5598da8ece4b13912230ee713bab8b3431a7d118e0054ffdf3a2f25664",
    }],
};

pub const MNIST: Dataset = Dataset {
    id: "mnist",
    shape: "70,000 images × 784 pixels",
    source: "https://www.tensorflow.org/datasets/catalog/mnist",
    terms: "LeCun, Cortes & Burges · see original MNIST attribution and terms",
    files: &[
        Asset {
            url: "https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz",
            bytes: 9_912_422,
            sha256: "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
        },
        Asset {
            url: "https://storage.googleapis.com/cvdf-datasets/mnist/train-labels-idx1-ubyte.gz",
            bytes: 28_881,
            sha256: "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
        },
        Asset {
            url: "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-images-idx3-ubyte.gz",
            bytes: 1_648_877,
            sha256: "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
        },
        Asset {
            url: "https://storage.googleapis.com/cvdf-datasets/mnist/t10k-labels-idx1-ubyte.gz",
            bytes: 4_542,
            sha256: "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
        },
    ],
};

pub const FASHION: Dataset = Dataset {
    id: "fashion-mnist",
    shape: "70,000 images × 784 pixels",
    source: "https://github.com/zalandoresearch/fashion-mnist",
    terms: "Zalando SE · MIT (see upstream LICENSE)",
    files: &[
        Asset {
            url: "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz",
            bytes: 26_421_880,
            sha256: "3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84",
        },
        Asset {
            url: "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz",
            bytes: 29_515,
            sha256: "a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845",
        },
        Asset {
            url: "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz",
            bytes: 4_422_102,
            sha256: "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
        },
        Asset {
            url: "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz",
            bytes: 5_148,
            sha256: "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
        },
    ],
};

// Same order as the loader: judgments, then training, then test parts 0–3.
pub const RCV1: Dataset = Dataset {
    id: "rcv1",
    shape: "804,414 documents × 47,236 sparse terms",
    source: "https://jmlr.org/papers/v5/lewis04a.html",
    terms: "Reuters Corpus Volume 1 (Reuters Ltd.), LYRL2004 derived vectors and judgments · research attribution required",
    files: &[
        Asset {
            url: "https://ndownloader.figshare.com/files/5976048",
            bytes: 7_272_130,
            sha256: "2a98e5e5d8b770bded93afc8930d88299474317fe14181aee1466cc754d0d1c1",
        },
        Asset {
            url: "https://ndownloader.figshare.com/files/5976057",
            bytes: 18_594_396,
            sha256: "5468f656d0ba7a83afc7ad44841cf9a53048a5c083eedc005dcdb5cc768924ae",
        },
        Asset {
            url: "https://ndownloader.figshare.com/files/5976069",
            bytes: 159_714_548,
            sha256: "ed40f7e418d10484091b059703eeb95ae3199fe042891dcec4be6696b9968374",
        },
        Asset {
            url: "https://ndownloader.figshare.com/files/5976066",
            bytes: 161_711_007,
            sha256: "87700668ae45d45d5ca1ef6ae9bd81ab0f5ec88cc95dcef9ae7838f727a13aa6",
        },
        Asset {
            url: "https://ndownloader.figshare.com/files/5976063",
            bytes: 158_418_861,
            sha256: "48143ac703cbe33299f7ae9f4995db49a258690f60e5debbff8995c34841c7f5",
        },
        Asset {
            url: "https://ndownloader.figshare.com/files/5976060",
            bytes: 149_356_640,
            sha256: "dfcb0d658311481523c6e6ca0c3f5a3e1d3d12cde5d7a8ce629a9006ec7dbb39",
        },
    ],
};

pub const TAXI: Dataset = Dataset {
    id: "taxi",
    shape: "9,554,778 raw yellow taxi trips, January–March 2024",
    source: "https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page",
    terms: "NYC Taxi & Limousine Commission · NYC Open Data terms of use",
    files: &[
        Asset {
            url: "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet",
            bytes: 49_961_641,
            sha256: "c4d59da7bbc8abaeeeb1727947ee93d9891a71acb42854bd80db1571b2030510",
        },
        Asset {
            url: "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-02.parquet",
            bytes: 50_349_284,
            sha256: "c76c43c18c6c6664080dd920baab4928988d5786a6b65980792ca7cd796f9f20",
        },
        Asset {
            url: "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-03.parquet",
            bytes: 60_078_280,
            sha256: "2d4cdc8fb96726cdd3803b13b02d2e61e71d45720aff0ebc693a8bdd1f249823",
        },
    ],
};

pub const MOVIELENS: Dataset = Dataset {
    id: "movielens",
    shape: "25,000,095 ratings · GroupLens MovieLens 25M",
    source: "https://files.grouplens.org/datasets/movielens/ml-25m-README.html",
    terms: "GroupLens · research use with attribution; no redistribution or commercial use without permission",
    files: &[Asset {
        url: "https://files.grouplens.org/datasets/movielens/ml-25m.zip",
        bytes: 261_978_986,
        sha256: "8b21cfb7eb1706b4ec0aac894368d90acf26ebdfb6aced3ebd4ad5bd1eb9c6aa",
    }],
};

pub const CRITEO: Dataset = Dataset {
    id: "criteo",
    shape: "45,840,617 labeled displays × 13 numeric and 26 categorical predictors",
    source: "https://ailab.criteo.com/kaggle-contest-dataset-now-available-academic-use/",
    terms: "Criteo Display Advertising Challenge (Olivier Chapelle) · CC BY-NC-SA 4.0",
    files: &[Asset {
        url: "https://ndownloader.figshare.com/files/10082655",
        bytes: 4_576_820_670,
        sha256: "ffb2ecbbc4ca478d2e87cc5168cca29f35a51ac5132c3a8fdea78c378c4e4c33",
    }],
};

const CATALOG: &[Dataset] = &[
    COVERTYPE, ADULT, BIKE, POKER, YEAR, HIGGS, SUSY, MNIST, FASHION, RCV1, TAXI, MOVIELENS, CRITEO,
];
const CACHE: &str = "target/datasets";

impl Asset {
    fn name(&self) -> &str {
        self.url.rsplit('/').next().unwrap()
    }

    // Verify both length and bytes, including cache hits. Read at most one
    // byte past the pin even for a chunked response without Content-Length.
    fn check(&self, mut input: impl Read, mut out: impl Write) -> Result<()> {
        let mut hash = Sha256::new();
        let mut buf = [0; 64 * 1024];
        let mut left = self.bytes;
        while left > 0 {
            let size = left.min(buf.len() as u64) as usize;
            let n = input.read(&mut buf[..size])?;
            ensure!(n > 0, "truncated input: {left} bytes missing");
            hash.update(&buf[..n]);
            out.write_all(&buf[..n])?;
            left -= n as u64;
        }
        ensure!(
            input.read(&mut buf[..1])? == 0,
            "input larger than expected"
        );
        let digest: String = hash.finalize().iter().map(|b| format!("{b:02x}")).collect();
        ensure!(digest == self.sha256, "SHA-256 mismatch: got {digest}");
        Ok(())
    }

    fn verify(&self, path: &Path) -> Result<()> {
        self.check(File::open(path)?, io::sink())
    }

    fn install(&self, path: &Path, data: impl Read) -> Result<()> {
        let mut tmp = NamedTempFile::new_in(path.parent().unwrap())?;
        self.check(data, &mut tmp)?;
        tmp.persist(path)?;
        Ok(())
    }

    fn fetch(&self, path: &Path) -> Result<()> {
        if self.verify(path).is_ok() {
            return Ok(());
        }
        fs::create_dir_all(path.parent().unwrap())?;
        eprintln!("Fetching {} ({} bytes)", self.url, self.bytes);
        let mut response = ureq::get(self.url)
            .config()
            .https_only(true)
            .timeout_global(Some(Duration::from_secs(1800)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .build()
            .call()?;
        self.install(path, response.body_mut().as_reader())
    }
}

impl Dataset {
    pub fn open(&self, index: usize) -> Result<File> {
        let (_, path) = self.paths().nth(index).context("unknown dataset file")?;
        Ok(File::open(path)?)
    }

    fn paths(&self) -> impl Iterator<Item = (&Asset, PathBuf)> {
        self.files.iter().map(|file| {
            let path = Path::new(CACHE).join(self.id).join(file.name());
            (file, path)
        })
    }

    pub fn verify(&self) -> Result<()> {
        for (file, path) in self.paths() {
            file.verify(&path).with_context(|| {
                format!(
                    "invalid {} · run `cargo xtask dataset fetch {}`",
                    path.display(),
                    self.id
                )
            })?;
        }
        Ok(())
    }
}

pub fn command(args: impl Iterator<Item = String>) -> Result<()> {
    let args: Vec<_> = args.collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] | ["list" | "--help" | "-h"] => {
            println!("cargo xtask dataset list | fetch NAME | verify NAME | import NAME ARCHIVE");
            for dataset in CATALOG {
                println!(
                    "\n{} · {} · {}\n{}",
                    dataset.id, dataset.shape, dataset.terms, dataset.source
                );
                for (file, path) in dataset.paths() {
                    println!(
                        "{} · {} bytes · SHA-256 {}\n{}",
                        path.display(),
                        file.bytes,
                        file.sha256,
                        file.url
                    );
                }
            }
        }
        ["import", id, archive] => {
            let dataset = CATALOG
                .iter()
                .find(|d| d.id == *id)
                .with_context(|| format!("unknown dataset {id}"))?;
            ensure!(
                dataset.files.len() == 1,
                "import requires a single-file dataset"
            );
            let (asset, path) = dataset.paths().next().unwrap();
            fs::create_dir_all(path.parent().unwrap())?;
            asset.install(&path, File::open(archive)?)?;
            println!("Verified {id} · {}", path.display());
        }
        [action @ ("fetch" | "verify"), id] => {
            let dataset = CATALOG
                .iter()
                .find(|d| d.id == *id)
                .with_context(|| format!("unknown dataset {id}; see `cargo xtask dataset list`"))?;
            if *action == "fetch" {
                for (file, path) in dataset.paths() {
                    file.fetch(&path)
                        .with_context(|| format!("fetching {}", file.url))?;
                }
            } else {
                dataset.verify()?;
            }
            println!(
                "Verified {id} · {} file(s) · {CACHE}/{id}",
                dataset.files.len()
            );
        }
        _ => bail!(
            "usage: cargo xtask dataset list | fetch NAME | verify NAME | import NAME ARCHIVE"
        ),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_complete_verified_inputs_replace_the_cached_file() -> Result<()> {
        let asset = Asset {
            url: "https://example.org/test",
            bytes: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        };
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(asset.name());
        assert!(asset.verify(&path).is_err());
        asset.install(&path, &b"abc"[..])?;
        for bad in ["ab", "abcd", "xyz"] {
            assert!(asset.install(&path, bad.as_bytes()).is_err());
            assert_eq!(fs::read(&path)?, b"abc");
        }
        assert_eq!(fs::read_dir(dir.path())?.count(), 1);
        asset.fetch(&path)?; // A valid cache hit needs no network.
        fs::write(&path, b"xyz")?;
        assert!(asset.verify(&path).is_err());
        Ok(())
    }
}
