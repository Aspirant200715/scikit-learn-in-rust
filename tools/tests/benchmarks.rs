//! Run the public command against the actual reference, without speed gates.
use anyhow::{Result, ensure};
use serde_json::Value;
use std::{fs, process::Command};

#[test]
#[ignore = "requires uv and the pinned scikit-learn environment"]
fn paired_experiments() -> Result<()> {
    let out = tempfile::tempdir()?;
    let output = Command::new(env!("CARGO_BIN_EXE_xtask"))
        .args(["benchmark", "all", "--quick", "--repeats", "2", "--output"])
        .arg(out.path())
        .output()?;
    ensure!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let read = |file: &str| fs::read_to_string(out.path().join(file));
    let json = read("report.json")?;
    let report: Value = serde_json::from_str(&json)?;
    let cases = report["experiments"].as_array().unwrap();
    assert_eq!(cases.len(), 7);
    assert_eq!(report["quick"], true);
    assert_eq!(read("report.csv")?.lines().count(), 1 + 2 * cases.len());
    assert!(read("index.html")?.contains(&json.replace('<', "\\u003c")));
    for c in cases {
        for engine in ["rust", "python"] {
            for phase in ["fit", "inference"] {
                let m = &c[engine][phase];
                assert_eq!(m["trials_ms"].as_array().unwrap().len(), 2);
                assert!(m["rows_per_second"].as_f64().unwrap() > 0.);
                let baseline = m["baseline_mib"].as_f64().unwrap();
                assert!(baseline > 0. && m["peak_mib"].as_f64().unwrap() >= baseline);
            }
        }
        let value = c["comparison"]["value"].as_f64().unwrap();
        // Independently drawn forests need comparable predictive quality,
        // whereas the other cases should agree on the actual outputs.
        match c["case"].as_str().unwrap() {
            "ridge" | "scale" | "kde" => assert!(value < 1e-8),
            "logistic" => assert!(value < 1e-4),
            "digits" | "kmeans" => assert!(value > 0.98),
            "forest" => {
                let r2 = c["scores"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|s| s["name"] == "R²")
                    .unwrap();
                for engine in ["rust", "python"] {
                    assert!(r2[engine].as_f64().unwrap() > 0.7);
                }
            }
            name => panic!("no quality check for {name}"),
        }
    }
    Ok(())
}
