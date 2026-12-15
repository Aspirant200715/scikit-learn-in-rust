use super::{drift, read_bounded, replay, soak, write_new};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::{fs, path::Path};

pub(super) fn complete_lines(bytes: &mut Vec<u8>) {
    bytes.truncate(bytes.iter().rposition(|b| *b == b'\n').map_or(0, |n| n + 1));
}

pub(super) fn preview(capture: &Path, paced: &Path, rate: u64, output: &Path) -> Result<()> {
    let mut events = replay::events(capture)?;
    let mut windows = read_bounded(&paced.join("windows.jsonl"), 2 * 1024 * 1024)?;
    complete_lines(&mut events);
    complete_lines(&mut windows);
    let reports = replay::preview(&mut events)?;
    let load = soak::preview(&windows, rate)?;
    let snapshot = serde_json::json!({
        "partial": true,
        "events_sha256": replay::digest(&events),
        "windows_sha256": replay::digest(&windows),
        "polls": events.iter().filter(|&&b| b == b'\n').count(),
        "load": load
    });
    fs::create_dir(output)?;
    fs::write(output.join("events.jsonl"), events)?;
    fs::write(output.join("windows.jsonl"), windows)?;
    write_new(&output.join("timeline.json"), &replay::timeline(&reports))?;
    write_new(&output.join("report.json"), &reports)?;
    write_new(&output.join("preview.json"), &snapshot)?;
    println!("{}", serde_json::to_string_pretty(&snapshot)?);
    Ok(())
}

// A saved prediction must be reproducible with a different target CPU. Never
// apply a relative tolerance to sample counts, timestamps or integral clocks.
pub(super) fn agrees(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if x.is_f64() && y.is_f64() => {
            (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() <= 1e-9
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).is_some_and(|u| agrees(v, u)))
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(v, u)| agrees(v, u))
        }
        _ => a == b,
    }
}

pub(super) fn archive(root: &Path) -> Result<()> {
    let capture = root.join("capture");
    let reports = replay::evaluate(&capture)?;
    let intervals = replay::intervals::evaluate(&capture, replay::intervals::FROM)?;
    ensure!(
        reports.iter().all(|r| !r.timeline.is_empty()),
        "need held-out forecasts for every feed"
    );
    for (path, result) in [
        (capture.join("report.json"), serde_json::to_value(&reports)?),
        (
            root.join("timeline.json"),
            serde_json::to_value(replay::timeline(&reports))?,
        ),
        (
            root.join("drift.json"),
            serde_json::to_value(drift::run()?)?,
        ),
        (
            root.join("drift-seeds.json"),
            serde_json::to_value(drift::replicates::study()?)?,
        ),
        (
            root.join("drift-batches.json"),
            serde_json::to_value(drift::batches::study()?)?,
        ),
        (
            root.join("drift-alarms.json"),
            serde_json::to_value(drift::alarms::study()?)?,
        ),
        (
            root.join("holdout.json"),
            serde_json::to_value(replay::holdout::archive(&capture)?)?,
        ),
        (
            root.join("traffic.json"),
            serde_json::to_value(replay::traffic::evaluate(&capture, replay::traffic::FROM)?)?,
        ),
        (
            root.join("horizon.json"),
            serde_json::to_value(replay::horizon::evaluate(&capture, replay::horizon::FROM)?)?,
        ),
        (
            root.join("intervals.json"),
            serde_json::to_value(&intervals)?,
        ),
        (
            root.join("endpoints.json"),
            serde_json::to_value(replay::intervals::endpoints::study(&intervals)?)?,
        ),
        (
            root.join("changes.json"),
            serde_json::to_value(replay::changes::evaluate(&capture, replay::changes::FROM)?)?,
        ),
        (
            root.join("recent.json"),
            serde_json::to_value(replay::changes::recent::evaluate(
                &capture,
                replay::changes::recent::FROM,
            )?)?,
        ),
        (
            root.join("gaussian.json"),
            serde_json::to_value(replay::changes::gaussian::evaluate(
                &capture,
                replay::changes::gaussian::FROM,
            )?)?,
        ),
    ] {
        let saved = serde_json::from_slice(&read_bounded(&path, 1024 * 1024)?)?;
        ensure!(
            agrees(&result, &saved),
            "stale stream results: {}",
            path.display()
        );
    }
    let comparison = soak::comparison::archive(root)?;
    super::series::check(&capture, &root.join("series"))?;
    let saved = serde_json::from_slice(&read_bounded(
        &root.join("load-comparison.json"),
        // Includes the individual whole-window matches and their bin bounds.
        256 * 1024,
    )?)?;
    ensure!(agrees(&comparison, &saved), "stale load comparison");
    soak::verify_unpaced(&root.join("unpaced"))?;
    soak::waits::archive(root)?;
    super::bench::paired::archive(root)?;
    soak::together::archive(root)?;
    soak::bursts::archive(root)?;
    super::sparse::archive(root)?;
    super::timings::verify(root)?;
    super::csv_scale::archive(root)?;
    println!(
        "Verified three forecast streams and CSV exports, rate selection, traffic lookback, five-minute warning, forecast bands, change classification, recent histories and Gaussian likelihoods, drift by seed, delivery and reset policy, three load reports, matched windows, simultaneous control, wait policies, bursts, dense and sparse optimization studies and online timing pairs"
    );
    Ok(())
}

#[test]
fn snapshot_stops_before_incomplete_minutes_and_windows() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let source = dir.path();
    let dest = source.join("snapshot");
    let mut events = String::new();
    for (minute, feed) in [(0, "weather"), (0, "traffic"), (0, "bikes"), (1, "traffic")] {
        let poll = serde_json::json!({
            "minute":minute, "feed":feed, "received_ms":1_700_000_000_000_i64 + minute * 60000,
            "fetch_us":500, "reading":{"Err":"network"}, "forecast":null, "rss_bytes":4096
        });
        events.push_str(&format!("{poll}\n"));
    }
    events.push_str("{\"minute\":1,");
    let window = serde_json::json!({
        "until_s":1, "elapsed_ns":1_000_000_000, "completed":0, "rows_per_second":0.,
        "dropped":1000, "late":0, "rss_samples":2, "peak_bytes":4096, "end_bytes":4096
    });
    fs::write(source.join("events.jsonl"), &events)?;
    fs::write(source.join("windows.jsonl"), format!("{window}\n{{"))?;
    assert!(preview(source, source, 500, &dest).is_err());
    preview(source, source, 1000, &dest)?;
    let report: Value = serde_json::from_slice(&fs::read(dest.join("preview.json"))?)?;
    assert_eq!(report["polls"], 3);
    assert_eq!(report["load"]["dropped"], 1000);
    assert_eq!(fs::read_to_string(source.join("events.jsonl"))?, events);
    assert!(!dest.join("manifest.json").exists());

    // A partial export rechecks both logs and never uses a stale chart.
    let file = source.join("offline.html");
    fs::write(dest.join("timeline.json"), b"stale chart")?;
    super::view::export(&dest, &file)?;
    let html = fs::read_to_string(&file)?;
    assert!(html.contains("Partial stream snapshot") && !html.contains("stale chart"));
    assert!(html.contains("\"dropped\":1000") && !html.contains("<script src="));
    assert!(super::view::export(&dest, &file).is_err());
    fs::write(dest.join("windows.jsonl"), b"")?;
    let bad = source.join("bad.html");
    let err = super::view::export(&dest, &bad).unwrap_err();
    assert!(err.to_string().contains("SHA-256") && !bad.exists());
    Ok(())
}
