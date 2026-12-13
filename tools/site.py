"""Stage the playbook and Rust API together, checking all public estimator links."""
import json
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "target" / "site"
shutil.copytree(root / "docs", out, dirs_exist_ok=True)
three = root / "node_modules" / "three"
if not three.is_dir():
    raise SystemExit("Run npm ci --ignore-scripts first to install Three.js")
(out / "three").mkdir(exist_ok=True)
for name in ["three.module.min.js", "three.core.min.js"]:
    shutil.copy2(three / "build" / name, out / "three")
shutil.copy2(three / "LICENSE", out / "three")
for name, example in [("forest", "forest_surface"), ("kernel", "kernel_surfaces")]:
    surface = subprocess.run(
        ["cargo", "run", "--locked", "--quiet", "--example", example],
        cwd=root, check=True, timeout=300, stdout=subprocess.PIPE)
    (out / f"{name}-data.js").write_bytes(surface.stdout)
shutil.copytree(root / "target" / "doc", out / "api", dirs_exist_ok=True)
for row in json.loads((out / "estimators.json").read_text()):
    kind = "enum" if row["name"] == "GenericUnivariateSelect" else "struct"
    link = out / "api" / "sklearn_rust" / row["module"] / f"{kind}.{row['name']}.html"
    if not link.is_file():
        raise SystemExit(f"Missing documentation for {link}")
print(f"Site staged in {out}")
