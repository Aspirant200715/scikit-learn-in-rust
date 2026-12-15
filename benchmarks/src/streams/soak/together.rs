//! One baseline and two copies of the candidate, each with an independent
//! schedule. Name the comparison and control before starting any worker.
use super::{load, write_new};
use crate::streams::bench::paired::{binaries, digest};
use anyhow::{Context, Result, ensure};
use clap::Args;
use serde::{Deserialize, Serialize};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

const NAMES: [&str; 3] = ["a", "b", "c"];
const WINDOWS: u64 = 24;
const OFFERED: u64 = 1000;

#[derive(Args)]
pub(in crate::streams) struct Settings {
    /// Record all three workers in a new directory (24 windows per worker).
    #[arg(long)]
    record: PathBuf,
    /// Local sklearn-bench executable for A. Defaults to the current executable.
    #[arg(long)]
    baseline: Option<PathBuf>,
    /// Local sklearn-bench executable for B and C. Defaults to the current executable.
    #[arg(long)]
    candidate: Option<PathBuf>,
    /// Require the same binaries as an earlier `streams paired` recording.
    #[arg(long)]
    expect_pair: Option<PathBuf>,
    /// Five seconds gives a two-minute exercise. Use 300 for two hours.
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u64).range(1..=300))]
    window_seconds: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Recording {
    window_seconds: u64,
    binary_sha256: [String; 3],
    report_sha256: [String; 3],
}

// Do not leave a two-hour job behind if another child fails to start.
#[derive(Default)]
struct Workers(Vec<Child>);

impl Drop for Workers {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn launch(root: &Path, window: u64, paths: [&Path; 3]) -> Result<()> {
    let mut workers = Workers::default();
    for (path, name) in paths.into_iter().zip(NAMES) {
        let worker = Command::new(path)
            .args([
                "streams",
                "soak",
                "--seconds",
                &(window * WINDOWS).to_string(),
                "--window-seconds",
                &window.to_string(),
                "--rate",
                &OFFERED.to_string(),
                "--output",
            ])
            .arg(root.join(name))
            .env("RAYON_NUM_THREADS", "1")
            .env("OPENBLAS_NUM_THREADS", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()
            .with_context(|| format!("starting worker {name} at {}", path.display()))?;
        workers.0.push(worker);
    }
    for (worker, name) in workers.0.iter_mut().zip(NAMES) {
        let status = worker.wait()?;
        ensure!(status.success(), "worker {name} failed: {status}");
    }
    workers.0.clear();
    Ok(())
}

pub(in crate::streams) fn run(settings: Settings) -> Result<()> {
    let here = env::current_exe()?;
    let a = settings.baseline.as_ref().unwrap_or(&here).canonicalize()?;
    let b = settings
        .candidate
        .as_ref()
        .unwrap_or(&here)
        .canonicalize()?;
    let hashes = [digest(&a)?, digest(&b)?];
    if let Some(file) = settings.expect_pair {
        ensure!(
            hashes == binaries(&file)?,
            "executables differ from the earlier pair"
        );
    }
    let root = &settings.record;
    if let Some(parent) = root.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(root).context("choose a new recording directory")?;
    let window = settings.window_seconds;
    println!(
        "A {} · B and C {} · {} seconds each",
        hashes[0],
        hashes[1],
        window * WINDOWS
    );
    launch(root, window, [&a, &b, &b])?;
    ensure!(
        hashes == [digest(&a)?, digest(&b)?],
        "executable changed during run"
    );
    let report = |name: &str| -> Result<String> {
        let path = root.join(name);
        let run = load(&path)?;
        let r = &run.report;
        ensure!(
            r.target_rows_per_second == OFFERED
                && r.window_seconds == window
                && r.total.until_s == window * WINDOWS,
            "unexpected schedule from {name}"
        );
        println!(
            "{name} · start {} · {} completed · {} dropped · {} late",
            r.start_ms, r.total.completed, r.total.dropped, r.total.late
        );
        digest(&path.join("report.json"))
    };
    let [a, b] = hashes;
    let saved = Recording {
        window_seconds: window,
        binary_sha256: [a, b.clone(), b],
        report_sha256: [report("a")?, report("b")?, report("c")?],
    };
    write_new(&root.join("recording.json"), &saved)
}
