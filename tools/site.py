"""Stage the playbook and Rust API together, checking all public estimator links."""
import json
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root / "target" / "site"
shutil.copytree(root / "docs", out, dirs_exist_ok=True)
shutil.copytree(root / "target" / "doc", out / "api", dirs_exist_ok=True)
for row in json.loads((out / "estimators.json").read_text()):
    kind = "enum" if row["name"] == "GenericUnivariateSelect" else "struct"
    link = out / "api" / "sklearn_rust" / row["module"] / f"{kind}.{row['name']}.html"
    if not link.is_file():
        raise SystemExit(f"Missing documentation for {link}")
print(f"Site staged in {out}")
