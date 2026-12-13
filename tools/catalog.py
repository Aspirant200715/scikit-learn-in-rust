"""Pin upstream discovery and verify every advertised path against rustc."""
import argparse
import ast
import json
import re
import subprocess
import tempfile
from pathlib import Path

import sklearn
from sklearn.utils import all_estimators

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs" / "estimators.json"
VERSION = "1.10.0"
COMPOSED = {"LarsCV", "LassoLarsCV", "LassoLarsIC", "OrthogonalMatchingPursuitCV"}


def catalog():
    if sklearn.__version__ != VERSION:
        raise SystemExit(f"Install scikit-learn=={VERSION} to audit this snapshot")
    native = set()
    for path in (ROOT / "src").rglob("*.rs"):
        native.update(re.findall(r"^pub (?:struct|enum) (\w+)", path.read_text(), re.M))
    # Read the Python exports without importing a platform-specific extension.
    module = ast.parse((ROOT / "python/sklearn_rust/__init__.py").read_text())
    exports = next(ast.literal_eval(node.value) for node in module.body
                   if isinstance(node, ast.Assign) and any(
                       isinstance(target, ast.Name) and target.id == "__all__"
                       for target in node.targets))
    rows = []
    for name, cls in all_estimators():
        group = cls.__module__.split(".")[1]
        source = "composed" if name in COMPOSED else "core" if name in native else "ferrolearn"
        row = dict(module=group, name=name, source=source)
        if name in exports:
            row["python"] = True
        rows.append(row)
    return sorted(rows, key=lambda row: (row["module"], row["name"]))


def compile_paths(rows, full):
    # Use the library as an external dependency: private items cannot pass.
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
        path = Path(directory)
        features = '["full"]' if full else "[]"
        (path / "Cargo.toml").write_text(
            '[workspace]\n[package]\nname="api-check"\nversion="0.0.0"\nedition="2024"\n'
            '[dependencies]\nsklearn_rust={package="scikit-learn-in-rust",'
            f'path="../..",features={features}}}\n[lib]\npath="lib.rs"\n'
        )
        (path / "Cargo.lock").write_bytes((ROOT / "Cargo.lock").read_bytes())
        imports = [
            f"use sklearn_rust::{r['module']}::{r['name']};"
            for r in rows if full or r["source"] == "core"
        ]
        (path / "lib.rs").write_text("#![allow(unused_imports)]\n" + "\n".join(imports))
        subprocess.run(["cargo", "check", "--offline", "--quiet", "--target-dir", str(ROOT / "target")],
                       cwd=path, check=True)
        print(f"Compiled {len(imports)} {'full' if full else 'core'} paths")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = catalog()
    (ROOT / "target").mkdir(exist_ok=True)
    for full in (False, True):
        compile_paths(rows, full)
    if args.write:
        INDEX.parent.mkdir(exist_ok=True)
        INDEX.write_text("[\n" + ",\n".join("  " + json.dumps(r) for r in rows) + "\n]\n")
    elif json.loads(INDEX.read_text()) != rows:
        raise SystemExit("Estimator snapshot is out of date")
