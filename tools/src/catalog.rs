use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{collections::BTreeSet, fs, path::Path};

const INDEX: &str = "docs/estimators.json";
const COMPOSED: [&str; 4] = [
    "LarsCV",
    "LassoLarsCV",
    "LassoLarsIC",
    "OrthogonalMatchingPursuitCV",
];

#[derive(Deserialize)]
pub struct Entry {
    pub module: String,
    pub name: String,
    source: String,
    #[serde(default)]
    pub python: bool,
}

pub fn entries() -> Result<Vec<Entry>> {
    let rows: Vec<Entry> = serde_json::from_slice(&fs::read(INDEX)?)?;
    let valid = |name: &str| {
        !name.is_empty() && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
    };
    ensure!(
        rows.len() == 207 && rows.iter().all(|r| valid(&r.module) && valid(&r.name)),
        "expected the pinned 207-estimator inventory"
    );
    ensure!(
        rows.windows(2)
            .all(|w| (&w[0].module, &w[0].name) < (&w[1].module, &w[1].name)),
        "inventory must contain sorted, unique paths"
    );
    Ok(rows)
}

fn definitions(path: &Path, names: &mut BTreeSet<String>) -> Result<()> {
    for file in fs::read_dir(path)? {
        let file = file?;
        let path = file.path();
        if file.file_type()?.is_dir() {
            definitions(&path, names)?;
        } else if path.extension().is_some_and(|s| s == "rs") {
            for line in fs::read_to_string(path)?.lines() {
                if let Some(decl) = line
                    .strip_prefix("pub struct ")
                    .or_else(|| line.strip_prefix("pub enum "))
                {
                    let name = decl
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .next()
                        .unwrap();
                    names.insert(name.to_owned());
                }
            }
        }
    }
    Ok(())
}

pub fn check(write: bool) -> Result<()> {
    let mut rows = entries()?;
    let mut native = BTreeSet::new();
    definitions(Path::new("src"), &mut native)?;
    let init = fs::read_to_string("python/sklearn_rust/__init__.py")?;
    let list = init
        .split_once("__all__ = [")
        .and_then(|(_, s)| s.split_once(']'))
        .context("expected a literal __all__ list")?
        .0;
    let exports: BTreeSet<_> = list
        .split(',')
        .map(|s| s.trim().trim_matches(['"', '\'']))
        .filter(|s| !s.is_empty())
        .collect();
    ensure!(
        exports
            .iter()
            .all(|&name| rows.iter().any(|r| r.name == name)),
        "unknown binding in __all__"
    );
    let mut changed = false;
    let mut lines = Vec::new();
    for entry in &mut rows {
        let name = &entry.name;
        let module = &entry.module;
        let source = if COMPOSED.contains(&name.as_str()) {
            "composed"
        } else if native.contains(name) {
            "core"
        } else {
            "ferrolearn"
        };
        let python = exports.contains(name.as_str());
        changed |= entry.source != source || entry.python != python;
        entry.source = source.into();
        let py = if python { r#", "python": true"# } else { "" };
        lines.push(format!(
            r#"  {{"module": "{module}", "name": "{name}", "source": "{source}"{py}}}"#
        ));
    }
    // Populate the registry cache with the locked versions on a fresh clone.
    super::run(super::cargo().args(["check", "--locked", "--quiet", "--features", "full"]))?;
    for full in [false, true] {
        let mut code = String::from("#![allow(unused_imports)]\n");
        let mut n = 0;
        for e in rows.iter().filter(|e| full || e.source == "core") {
            code.push_str(&format!("use sklearn_rust::{}::{};\n", e.module, e.name));
            n += 1;
        }
        super::external(&code, full, false)?;
        println!("Compiled {n} {} paths", if full { "full" } else { "core" });
    }
    if write {
        fs::write(INDEX, format!("[\n{}\n]\n", lines.join(",\n")))?;
    } else {
        ensure!(!changed, "stale inventory: run cargo xtask catalog --write");
    }
    Ok(())
}
