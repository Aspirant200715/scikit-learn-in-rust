//! Native project commands. The library does not depend on this workspace member.
use anyhow::{Context, Result, bail, ensure};
use std::{env, fs, path::Path, process::Command};

mod catalog;
mod chrome;
mod playbook;
mod site;
mod terrain;

const HELP: &str = "\
Usage: cargo xtask <command>

  catalog [--write]                 Compile imports and check or refresh the inventory
  site                              Stage Rust documentation and the Three.js playbook
  serve [PORT]                      Preview target/site on loopback (default 8000)
  lessons                           Run Rust lessons and check the interactive viewer
  live                              Compare the published playbook with this checkout
  figures [--write] [ID ...]        Export PNGs and WebP previews from the staged lab
  cover [--write]                   Render the README banner from the staged playbook
  terrain [--write]                 Check or render the initial wireframe SVG
  benchmark [--rows N] [--repeats N]  Time native scaling, ridge and Gaussian KDE";

fn cargo() -> Command {
    Command::new(env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
}

fn run(command: &mut Command) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("starting {command:?}"))?;
    ensure!(status.success(), "{command:?} failed: {status}");
    Ok(())
}

// Compile as a downstream crate: a private item or an accidental dependency
// on the bindings will fail here even if the main workspace compiles.
fn external(source: &str, full: bool, test: bool) -> Result<()> {
    let dir = tempfile::Builder::new()
        .prefix("xtask-")
        .tempdir_in("target")?;
    let features = if full { "[\"full\"]" } else { "[]" };
    fs::write(
        dir.path().join("Cargo.toml"),
        format!(
            r#"[workspace]
[package]
name="playbook_check"
version="0.0.0"
edition="2024"
[lib]
path="lib.rs"
[dependencies]
scikit-learn-in-rust={{path="../..",features={features}}}
"#
        ),
    )?;
    fs::copy("Cargo.lock", dir.path().join("Cargo.lock"))?;
    fs::write(dir.path().join("lib.rs"), source)?;
    let mut cmd = cargo();
    cmd.current_dir(dir.path()).args([
        if test { "test" } else { "check" },
        "--quiet",
        "--lib",
        "--offline",
        "--target-dir",
        "..",
    ]);
    run(&mut cmd)
}

fn main() -> Result<()> {
    env::set_current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap())?;
    fs::create_dir_all("target")?;
    let args: Vec<_> = env::args().skip(1).collect();
    let args: Vec<_> = args.iter().map(String::as_str).collect();
    match args.as_slice() {
        [] | ["help" | "--help" | "-h"] => {
            println!("{HELP}");
            Ok(())
        }
        ["catalog"] => catalog::check(false),
        ["catalog", "--write"] => catalog::check(true),
        ["terrain"] | ["terrain", "--write"] => terrain::render(args.len() == 2),
        ["lessons"] => playbook::lessons(),
        ["live"] => playbook::live(),
        ["cover"] | ["cover", "--write"] => playbook::cover(args.len() == 2),
        ["figures", "--write", ids @ ..] => playbook::figures(ids, true),
        ["figures", ids @ ..] => playbook::figures(ids, false),
        ["site"] => site::stage(),
        ["serve"] | ["serve", _] => {
            let port = args.get(1).map_or(Ok(8000), |s| s.parse::<u16>())?;
            println!("Preview: {}", site::serve(port)?);
            loop {
                std::thread::park();
            }
        }
        ["benchmark", flags @ ..] => run(cargo()
            .args([
                "run",
                "--release",
                "--quiet",
                "--locked",
                "--example",
                "benchmark",
                "--",
            ])
            .args(flags)),
        _ => bail!("invalid arguments\n{HELP}"),
    }
}
