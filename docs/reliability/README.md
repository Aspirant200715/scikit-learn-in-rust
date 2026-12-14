# Reliability evidence inputs

`curated.json` is an explicit allowlist keyed by the same `module` and `name`
as `../estimators.json`. Each estimator may contain:

| Field | Meaning |
|---|---|
| `source` | Repository-relative source file paths. A path confirms only that a source reference exists. |
| `tests` | Repository-relative test file paths. A test-file link is not a test result. |
| `theorems` | Objects with a Lean `path` and exact declaration `name`. The validator checks the path and declaration text; theorem names do not establish implementation correctness. |
| `benchmarks` | Objects with the exact `case` identifier from a report. Optional `report` selects an archived `docs/reliability/runs/<name>.json`; when omitted it uses `../benchmarks/report.json`. The report's estimator name must match the inventory entry. |
| `checks` | Optional explicit outcomes. Each requires `status` (`passed` or `failed`), ISO date, tool/library `version`, positive `samples`, `options`, exact reproduction `command`, and a repository-relative raw `report` path. No outcome is inferred from source, test, theorem, or benchmark presence. |

All paths are checked offline and must resolve to files inside the checkout.
Archived reports are restricted to `docs/reliability/runs/`. Benchmark
metadata (run date, runtime/reference versions, train/test/features, seed,
threads, repeats, optional training prefix, batch size and averaging option)
comes from the referenced raw report; the dashboard links it directly. The
reported primary quality row is the first score in the report, with Rust,
upstream and optional dummy values shown alongside the output gap. A missing
dummy is labeled “Not reported,” never inferred. Reproduction commands are
derived from the job fields; `--average` is emitted only when averaging is
enabled, while false is the CLI default. Full method and limitations are
documented in [`../../BENCHMARKS.md`](../../BENCHMARKS.md).

`evidence.json` is generated from the curated map, estimator inventory, and
benchmark report. Run `cargo xtask reliability --write` after editing inputs.
Run `cargo xtask reliability` to check references and confirm generated data
is current. The status counts are deliberately exclusive: an uncurated path
is `unknown`; a curated path without an explicit result is `untested`; only a
recorded latest result may be `passed` or `failed`. “Imported” counts curated
paths, not positive results.
