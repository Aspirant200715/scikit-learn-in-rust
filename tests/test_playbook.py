"""Independent Python compatibility checks; project commands run in Rust."""
import json
import re
from pathlib import Path

import pytest
from sklearn.utils import all_estimators

import sklearn_rust


DOCS = Path(__file__).resolve().parents[1] / "docs"
playbook = (DOCS / "playbook.js").read_text()
grid = re.search(r"const gridPython = `([^`]+)`", playbook).group(1)
examples = re.findall(r"python: `([^`]+)`", playbook)


def test_inventory_matches_upstream_and_importable_bindings():
    rows = json.loads((DOCS / "estimators.json").read_text())
    expected = sorted((cls.__module__.split(".")[1], name) for name, cls in all_estimators())
    assert [(r["module"], r["name"]) for r in rows] == expected
    assert {r["name"] for r in rows if r.get("python")} == set(sklearn_rust.__all__)
    for name in sklearn_rust.__all__:
        assert callable(getattr(sklearn_rust, name))
    assert len(examples) == playbook.count("rust: `")


@pytest.mark.parametrize("example", examples, ids=[f"lesson_{i+1}" for i in range(len(examples))])
def test_optional_binding_lesson(example):
    exec(example.replace("${gridPython}", grid), {})
