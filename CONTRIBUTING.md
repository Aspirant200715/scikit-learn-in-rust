# Contributing

Pick a model in the [inventory](docs/estimators.json). Start with a small
example where you know what should happen. Add a failure case or an independent
reference comparison. Keep commits focused on one feature.

## Local checks

Use stable Rust, Python 3.12 in a virtual environment, system OpenBLAS for
`full`, and [elan](https://github.com/leanprover/elan) for the pinned Lean toolchain.

```sh
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked
cargo test --locked --features full
python -m pip install . pytest scikit-learn==1.10.0
python -m pytest -q tests
python tools/catalog.py
lake build
```

`tools/catalog.py` checks both feature sets by compiling external imports.
Run it after building `full` to populate Cargo's offline cache. Use `--write`
when deliberately updating the snapshot, including after changing the Python
estimator exports in `__all__`. Move a composed estimator out of
`COMPOSED` if it becomes a core implementation. The playbook reads its filters
from that snapshot. Keep the README totals synchronized. A matching import is a first check; compare behavior
before claiming equivalence. For clusters, compare partitions rather than IDs.

## Preview the playbook

```sh
npm ci --ignore-scripts
cargo doc --locked --features full --no-deps
python tools/site.py
python -m http.server 8000 --directory target/site --bind 127.0.0.1
```

Visit `http://127.0.0.1:8000/`. After staging the site, `python tools/lessons.py`
uses Playwright and Chrome to check both layouts and execute the displayed
examples in both languages. `docs/models.js` defines the example surfaces and
`docs/viewer.js` renders them with Three.js. Staging copies the two browser
modules and their MIT license from the pinned npm dependency and runs
`examples/forest_surface.rs` to export tree splits and leaf values for the forest
and gradient boosting labs. `examples/kernel_surfaces.rs` exports RBF coefficients
for kernel ridge and kernel PCA at each slider setting. After staging,
`python tools/figures.py` uses Playwright, Chrome and Pillow to export the
default PNGs to `target/figures` and update the WebGL-free previews in
`docs/figures`. Stage again to preview them. `tools/terrain.py` generates
the initial SVG shown before JavaScript loads.
`tools/cover.py` exports the cover using Playwright and Chrome.
The bundled Space Grotesk and IBM Plex Mono fonts are distributed under the
[Space Grotesk](docs/space-OFL.txt) and [Plex](docs/plex-OFL.txt) OFL licenses.
