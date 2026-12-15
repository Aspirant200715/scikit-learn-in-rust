//! A portable, chronological input for the separate CSV command. No fitted
//! values, future labels or model timings enter these files.
use super::{FEEDS, Feed, read_bounded, replay};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};

fn files(dir: &Path) -> Result<BTreeMap<&'static str, Vec<u8>>> {
    let (hash, minutes, polls) = replay::development_input(dir)?;
    // Replay checks the acceptance decision and original predictions
    // before using the forecast marker to select an observation.
    replay::summarize(minutes, &polls)?;
    let mut files = BTreeMap::new();
    let mut sources = json!({});
    for feed in FEEDS {
        let (name, column, credit) = match feed {
            Feed::Weather => (
                "weather.csv",
                "air_temperature_c",
                "NOAA / NOS / CO-OPS, The Battery 8518750. Preliminary US public domain observations, supplied as is. https://tidesandcurrents.noaa.gov/disclaimers.html",
            ),
            Feed::Traffic => (
                "traffic.csv",
                "vehicles_per_hour",
                "Fintraffic / digitraffic.fi, Espoo 20002 sensor 5116. Rolling five-minute flow. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/",
            ),
            Feed::Bikes => (
                "bikes.csv",
                "available_bikes",
                "Oslo City Bike. Sum across installed stations. Norwegian Licence for Open Government Data 2.0 https://data.norge.no/nlod/no/2.0",
            ),
        };
        let mut csv = csv::Writer::from_writer(Vec::new());
        csv.write_record(["minute", "measured_ms", "received_ms", "issued_ms", column])?;
        let mut count = 0;
        for poll in polls.iter().filter(|p| p.feed == feed) {
            let Some(issue) = poll.forecast else { continue };
            let reading = poll
                .reading
                .ok()
                .context("no reading for issued forecast")?;
            csv.serialize((
                poll.minute,
                reading.event_s * 1000,
                poll.received_ms,
                issue.issued_ms,
                reading.value,
            ))?;
            count += 1;
        }
        let bytes = csv.into_inner()?;
        sources[name] = json!({
            "source":feed.url(), "credit":credit, "column":column, "unit":feed.unit(),
            "observations":count, "sha256":replay::digest(&bytes)
        });
        files.insert(name, bytes);
    }
    let mut meta = serde_json::to_vec_pretty(&json!({
        "events_sha256":hash, "minutes":minutes, "partial":!dir.join("manifest.json").try_exists()?,
        "selection":"Accepted observations only. Minute is the zero-based scheduled slot. Measurement, receipt and issue times are Unix milliseconds. Receipt and issue clocks are our own.",
        "files":sources
    }))?;
    meta.push(b'\n');
    files.insert("sources.json", meta);
    Ok(files)
}

pub(super) fn export(dir: &Path, output: &Path) -> Result<()> {
    let generated = files(dir)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(output).context("choose a new directory for observations")?;
    for (name, bytes) in generated {
        fs::write(output.join(name), bytes)?;
    }
    println!(
        "Exported weather, traffic and bike observations · see {}",
        output.join("sources.json").display()
    );
    Ok(())
}

pub(super) fn check(dir: &Path, output: &Path) -> Result<()> {
    for (name, bytes) in files(dir)? {
        ensure!(
            read_bounded(&output.join(name), 256 * 1024)? == bytes,
            "stale series file: {name}"
        );
    }
    Ok(())
}

#[test]
fn accepted_rows_retain_clocks_and_ignore_changed_preview_charts() -> Result<()> {
    let input = tempfile::tempdir()?;
    let dir = input.path();
    let out = dir.join("series");
    let bytes = include_bytes!("../../fixtures/streams.jsonl");
    fs::write(dir.join("events.jsonl"), bytes)?;
    super::write_new(
        &dir.join("preview.json"),
        &json!({
            "partial":true,"polls":126,"events_sha256":super::bench::FIXTURE_SHA256
        }),
    )?;
    fs::write(dir.join("timeline.json"), "stale")?;
    export(dir, &out)?;
    assert!(export(dir, &out).is_err());
    check(dir, &out)?;
    let meta: serde_json::Value = serde_json::from_slice(&fs::read(out.join("sources.json"))?)?;
    assert_eq!(meta["partial"], true);
    for (name, count) in [("traffic.csv", 36), ("weather.csv", 10), ("bikes.csv", 54)] {
        assert_eq!(meta["files"][name]["observations"], count);
    }
    let traffic = out.join("traffic.csv");
    let saved = fs::read_to_string(&traffic)?;
    assert!(saved.starts_with("minute,measured_ms,received_ms,issued_ms,vehicles_per_hour\n0,1797282600000,1797282615858,1797282615858,192.0\n"));
    fs::write(traffic, saved.replacen(",192.0", ",193.0", 1))?;
    assert!(check(dir, &out).is_err());
    fs::write(dir.join("events.jsonl"), b"invalid")?;
    let bad = dir.join("bad");
    assert!(export(dir, &bad).is_err() && !bad.exists());
    Ok(())
}
