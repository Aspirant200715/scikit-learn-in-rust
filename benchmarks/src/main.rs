//! Benchmark coordinator. Always launch a new worker for each (experiment, engine).
use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};
use sklearn_bench::{Case, ENVIRONMENT, Job, Worker, digits_path, interpreter, packages};
use std::{
    env, io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

mod cache;
mod native;
mod quality;
mod report;

#[derive(Parser)]
#[command(
    name = "cargo xtask benchmark",
    override_usage = "cargo xtask benchmark <all|CASE> [OPTIONS]",
    about = "Compare release Rust and Python scikit-learn. Use 'all' for every experiment."
)]
struct Args {
    #[arg(value_enum)]
    case: Option<Case>,
    /// Timed calls per phase, after one memory-profiled warm-up.
    #[arg(long, default_value = "7")]
    repeats: NonZeroUsize,
    /// Worker budget for Rayon, BLAS, OpenMP and forest jobs.
    #[arg(long, default_value = "1")]
    threads: NonZeroUsize,
    #[arg(long, default_value_t = 42)]
    seed: u32,
    /// Cap synthetic splits at 2,048 training rows and 256 test rows.
    #[arg(long)]
    quick: bool,
    /// Write the HTML, Markdown, CSV and JSON reports here.
    #[arg(long, value_name = "DIR")]
    output: Option<PathBuf>,
    /// Refresh the playbook snapshot from a full run.
    #[arg(long, conflicts_with_all=["case","quick"])]
    publish: bool,
}

fn run(command: &mut Command) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("starting {command:?}"))?;
    ensure!(status.success(), "{command:?} failed: {status}");
    Ok(())
}

fn prepare(needs_digits: bool) -> Result<PathBuf> {
    let python = env::current_dir()?.join(interpreter());
    if !python.is_file() || !Path::new(ENVIRONMENT).join("pyvenv.cfg").is_file() {
        run(Command::new("uv")
            .args([
                "venv",
                "--quiet",
                "--no-project",
                "--allow-existing",
                "--python",
                "3.12",
            ])
            .arg(ENVIRONMENT))?;
    }
    let mut install = Command::new("uv");
    install
        .args(["pip", "install", "--quiet", "--python"])
        .arg(&python)
        .args(["-r", "benchmarks/requirements.txt"]);
    run(&mut install)?;
    if needs_digits && !digits_path().is_file() {
        // A package's version metadata alone cannot tell uv whether a
        // bundled dataset was lost. Repair only the affected wheel.
        run(install.args(["--reinstall-package", "scikit-learn", "--no-cache"]))?;
        ensure!(
            digits_path().is_file(),
            "missing scikit-learn digits dataset after reinstall: {}",
            digits_path().display()
        );
    }
    // Only the reference executable links libpython. Use its private environment
    // for build discovery as well as imports at runtime.
    run(
        Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
            .env("PYO3_PYTHON", &python)
            .args([
                "build",
                "--release",
                "--quiet",
                "--locked",
                "-p",
                "sklearn-bench",
                "--features",
                "reference",
                "--bin",
                "sklearn-reference",
            ]),
    )?;
    Ok(env::current_exe()?.with_file_name(format!("sklearn-reference{}", env::consts::EXE_SUFFIX)))
}

fn worker(job: &Job, reference: Option<&Path>) -> Result<Worker> {
    let mut command = if let Some(path) = reference {
        let mut cmd = Command::new(path);
        cmd.env("PYTHONPATH", packages().canonicalize()?)
            .env("PYTHONNOUSERSITE", "1")
            .env_remove("PYTHONHOME");
        // uv-managed Linux interpreters keep libpython outside the loader's
        // default search path. Resolve the venv symlink to its installation.
        #[cfg(target_os = "linux")]
        {
            let python = interpreter().canonicalize()?;
            let prefix = python.ancestors().nth(2).context("missing Python prefix")?;
            let mut libs = vec![prefix.join("lib")];
            if let Some(paths) = env::var_os("LD_LIBRARY_PATH") {
                libs.extend(env::split_paths(&paths));
            }
            cmd.env("LD_LIBRARY_PATH", env::join_paths(libs)?);
        }
        cmd
    } else {
        let mut cmd = Command::new(env::current_exe()?);
        cmd.arg("__worker");
        cmd
    };
    for key in [
        "RAYON_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ] {
        command.env(key, job.threads.to_string());
    }
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    serde_json::to_writer(child.stdin.take().unwrap(), job)?;
    let out = child.wait_with_output()?;
    ensure!(
        out.status.success(),
        "{:?} worker exited with {}",
        job.case,
        out.status
    );
    Ok(serde_json::from_slice(&out.stdout)?)
}

fn main() -> Result<()> {
    if env::args().nth(1).as_deref() == Some("dataset") {
        return cache::command(env::args().skip(2));
    }
    if env::args().nth(1).as_deref() == Some("__worker") {
        let job = serde_json::from_reader(io::stdin())?;
        serde_json::to_writer(io::stdout().lock(), &native::run(&job)?)?;
        return Ok(());
    }
    let args = Args::parse();
    let label = args
        .case
        .map(|c| c.to_possible_value().unwrap().get_name().to_string())
        .unwrap_or_else(|| "all".into());
    let out = args
        .output
        .unwrap_or_else(|| Path::new("target/benchmarks").join(label));
    report::prepare_output(&out)?;
    let reference = prepare(matches!(args.case, None | Some(Case::Digits)))?;
    let mut results = Vec::new();
    let mut versions = None;
    for &case in Case::value_variants() {
        if args.case.is_some_and(|selected| selected != case) {
            continue;
        }
        let (name, model, _, mut train, mut test, features) = case.spec();
        if args.quick && case != Case::Digits {
            train = train.min(2048);
            test = test.min(256);
        }
        let job = Job {
            case,
            train,
            test,
            features,
            seed: args.seed,
            threads: args.threads.get(),
            repeats: args.repeats.get(),
        };
        eprintln!("{name} · {model} · {train} train / {test} test × {features}");
        let (rust, python) = if results.len().is_multiple_of(2) {
            (worker(&job, None)?, worker(&job, Some(&reference))?)
        } else {
            let python = worker(&job, Some(&reference))?;
            (worker(&job, None)?, python)
        };
        versions = python.versions.clone();
        let (scores, comparison) = quality::compare(&job, &rust.predictions, &python.predictions)?;
        results.push(report::Experiment::new(
            job, rust, python, scores, comparison,
        ));
    }
    report::write(
        &out,
        args.publish,
        args.quick,
        versions.context("missing reference versions")?,
        results,
    )
}
