use anyhow::{Context, Result, anyhow, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use flate2::read::GzDecoder;
use sha2::{Digest, Sha512};
use std::{
    fs, io,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    thread,
    time::Duration,
};
use tiny_http::{Header, Response, Server};

pub const SITE: &str = "target/site";

fn copy_tree(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let dest = dst.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &dest)?;
        } else if entry.file_type()?.is_file() {
            fs::copy(entry.path(), dest)?;
        }
    }
    Ok(())
}

// Download only the pinned browser asset. Never run package install scripts.
fn three(out: &Path) -> Result<()> {
    let lock: serde_json::Value = serde_json::from_slice(&fs::read("package-lock.json")?)?;
    let pkg = &lock["packages"]["node_modules/three"];
    let version = pkg["version"]
        .as_str()
        .context("missing Three.js version")?;
    ensure!(
        version.split('.').all(|s| s.parse::<u32>().is_ok()),
        "invalid Three.js version"
    );
    let url = format!("https://registry.npmjs.org/three/-/three-{version}.tgz");
    ensure!(pkg["resolved"] == url, "unexpected Three.js registry");
    let cache = PathBuf::from(format!("target/three-{version}.tgz"));
    let bytes = if cache.is_file() {
        fs::read(&cache)?
    } else {
        let mut response = ureq::get(&url)
            .config()
            .timeout_global(Some(Duration::from_secs(45)))
            .build()
            .call()?;
        response
            .body_mut()
            .with_config()
            .limit(32 * 1024 * 1024)
            .read_to_vec()?
    };
    let digest = BASE64_STANDARD.encode(Sha512::digest(&bytes));
    ensure!(
        pkg["integrity"] == format!("sha512-{digest}"),
        "Three.js integrity check failed for {}",
        cache.display()
    );
    if !cache.exists() {
        fs::write(&cache, &bytes)?;
    }
    fs::create_dir_all(out)?;
    for f in tar::Archive::new(GzDecoder::new(bytes.as_slice())).entries()? {
        let mut f = f?;
        let path = f.path()?.into_owned();
        if matches!(
            path.to_str(),
            Some(
                "package/build/three.module.min.js"
                    | "package/build/three.core.min.js"
                    | "package/LICENSE"
            )
        ) {
            let mut dest = fs::File::create(out.join(path.file_name().unwrap()))?;
            io::copy(&mut f, &mut dest)?;
        }
    }
    for name in ["three.module.min.js", "three.core.min.js", "LICENSE"] {
        ensure!(out.join(name).is_file(), "missing Three.js file {name}");
    }
    Ok(())
}

pub fn stage() -> Result<()> {
    super::run(super::cargo().args([
        "doc",
        "--locked",
        "--quiet",
        "--features",
        "full",
        "--no-deps",
        "--target-dir",
        "target",
    ]))?;
    let build = tempfile::Builder::new()
        .prefix("stage-")
        .tempdir_in("target")?;
    let out = build.path();
    copy_tree(Path::new("docs"), out)?;
    three(&out.join("three"))?;
    for (name, example) in [
        ("forest", "forest_surface"),
        ("kernel", "kernel_surfaces"),
        ("imputation", "imputation_surface"),
        ("uncertainty", "uncertainty_surface"),
        ("rate", "rate_surface"),
        ("projection", "projection_surface"),
        ("cluster", "cluster_surfaces"),
        ("manifold", "manifold_surfaces"),
        ("paired", "paired_surfaces"),
        ("penalty", "penalty_surfaces"),
        ("robust", "robust_surfaces"),
    ] {
        let data = fs::File::create(out.join(format!("{name}-data.js")))?;
        super::run(
            super::cargo()
                .args(["run", "--locked", "--quiet", "--example", example])
                .stdout(Stdio::from(data)),
        )?;
    }
    copy_tree(Path::new("target/doc"), &out.join("api"))?;
    let rows = super::catalog::entries()?;
    for entry in &rows {
        let kind = if entry.name == "GenericUnivariateSelect" {
            "enum"
        } else {
            "struct"
        };
        let path = out
            .join("api/sklearn_rust")
            .join(&entry.module)
            .join(format!("{kind}.{}.html", entry.name));
        ensure!(
            path.is_file(),
            "missing documentation for {}",
            path.display()
        );
    }
    let live = Path::new(SITE);
    if live.exists() {
        fs::remove_dir_all(live)?;
    }
    fs::rename(out, live)?;
    println!("Staged {SITE} and checked {} Rust API links", rows.len());
    Ok(())
}

fn file(root: &Path, url: &str) -> Option<(fs::File, &'static str)> {
    let path = url.split('?').next()?.strip_prefix('/')?;
    let mut path = root.join(path);
    if path.is_dir() {
        path.push("index.html");
    }
    let path = path.canonicalize().ok()?;
    if !path.starts_with(root) || !path.is_file() {
        return None;
    }
    let mime = match path.extension()?.to_str()? {
        "html" => "text/html; charset=utf-8",
        "css" => "text/css",
        "js" | "mjs" => "text/javascript",
        "json" => "application/json",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "png" => "image/png",
        "svg" => "image/svg+xml",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        _ => "application/octet-stream",
    };
    Some((fs::File::open(path).ok()?, mime))
}

/// Only bind loopback; tests request port zero to avoid colliding with a preview.
pub fn serve(port: u16) -> Result<String> {
    let root = Path::new(SITE)
        .canonicalize()
        .context("run cargo xtask site first")?;
    let server = Arc::new(Server::http(("127.0.0.1", port)).map_err(|err| anyhow!("{err}"))?);
    let addr = format!("http://{}/", server.server_addr());
    // A paused large module transfer must not block CSS, fonts or the
    // module imports the browser needs to finish loading the document.
    for _ in 0..6 {
        let server = Arc::clone(&server);
        let root = root.clone();
        thread::spawn(move || {
            for req in server.incoming_requests() {
                if let Some((file, mime)) = file(&root, req.url()) {
                    let content_type = Header::from_bytes("Content-Type", mime).unwrap();
                    let _ = req.respond(Response::from_file(file).with_header(content_type));
                } else {
                    let _ = req.respond(Response::empty(404));
                }
            }
        });
    }
    Ok(addr)
}
