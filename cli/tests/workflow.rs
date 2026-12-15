use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

fn run(dir: &Path, args: &[&str], success: bool) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_sklearn-rust"))
        .args(args)
        .current_dir(dir)
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(output.status.success(), success, "{args:?}: {stderr}");
    if success {
        String::from_utf8(output.stdout).unwrap()
    } else {
        stderr
    }
}

fn report(dir: &Path, args: &[&str]) -> Value {
    serde_json::from_str(&run(dir, args, true)).unwrap()
}

#[test]
fn csv_forecasts_reproduce_the_original_traffic_questions() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    fs::copy("examples/traffic.csv", dir.join("input.csv")).unwrap();
    let result = report(
        dir,
        &[
            "forecast",
            "input.csv",
            "--target",
            "vehicles_per_hour",
            "--time",
            "event_s",
            "--max-gap",
            "180",
            "--level-scale",
            "6000",
            "--change-scale",
            "120",
            "--trace",
            "trace.csv",
        ],
    );
    let traffic = include_str!("../../benchmarks/fixtures/streams.jsonl")
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .filter(|p| p["feed"] == "traffic" && !p["forecast"].is_null())
        .collect::<Vec<_>>();
    assert_eq!(result["rows"], traffic.len());
    assert_eq!(result["scored"], 23);
    assert_eq!(result["warmup"], 12);
    assert_eq!(result["pending"], 1);
    let mut trace = csv::Reader::from_path(dir.join("trace.csv")).unwrap();
    let mut absolute = [0.; 3];
    let mut squared = [0.; 3];
    let mut answers = trace.deserialize::<(usize, usize, f64, f64, Option<f64>, f64)>();
    for (i, pair) in traffic.windows(2).enumerate() {
        let (issue, answer, y, online, frozen, last) = answers.next().unwrap().unwrap();
        assert_eq!((issue, answer), (i + 1, i + 2));
        let forecast = &pair[0]["forecast"];
        assert_eq!(pair[0]["reading"]["Ok"]["value"], last);
        assert_eq!(pair[1]["reading"]["Ok"]["value"], y);
        assert!((forecast["online"].as_f64().unwrap() - online).abs() < 1e-9);
        assert_eq!(forecast["frozen"].is_null(), frozen.is_none());
        if let Some(frozen) = frozen {
            assert!((forecast["frozen"].as_f64().unwrap() - frozen).abs() < 1e-9);
            for (k, p) in [online, frozen, last].into_iter().enumerate() {
                absolute[k] += (p - y).abs();
                squared[k] += (p - y).powi(2);
            }
        }
    }
    assert!(answers.next().is_none());
    for (k, name) in ["online", "frozen", "persistence"].into_iter().enumerate() {
        let score = &result["scores"][name];
        assert!((score["mae"].as_f64().unwrap() - absolute[k] / 23.).abs() < 1e-10);
        assert!((score["rmse"].as_f64().unwrap() - (squared[k] / 23.).sqrt()).abs() < 1e-10);
    }
}

#[test]
fn delayed_forecasts_keep_the_issued_model_and_reset_history_at_a_gap() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let args = [
        "forecast",
        "series.csv",
        "--time",
        "t",
        "--target",
        "v",
        "--max-gap",
        "1",
        "--steps",
        "2",
        "--warmup",
        "1",
        "--eta",
        "0.5",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
    ];
    let prefix = "v,t\n0,0\n1,1\n2,2\n1,3\n";
    fs::write(dir.join("series.csv"), prefix).unwrap();
    let early = report(dir, &args);
    // Two labels have arrived, but both issues preceded the frozen model.
    assert_eq!(early["updates"], 2);
    assert_eq!(early["scores"], Value::Null);
    assert_eq!(early["latest"]["online"], 1.5);
    assert_eq!(early["latest"]["frozen"], 2.);
    fs::write(
        dir.join("series.csv"),
        format!("{prefix}4,4\n2,10\n8,11\n4,12\n"),
    )
    .unwrap();
    let full = report(dir, &args);
    assert_eq!(full["scored"], 2);
    assert_eq!(full["warmup"], 2);
    assert_eq!(full["discarded"], 2);
    assert_eq!(full["pending"], 2);
    // Row 3 forecast 3 for row 5. After the gap the retained weights
    // (0.75, 0.75), intercept 1.75 and zero change give 4.5 for row 8.
    assert_eq!(full["scores"]["online"]["mae"], 0.75);
    assert_eq!(full["scores"]["online"]["rmse"], 0.625_f64.sqrt());
    assert_eq!(full["scores"]["frozen"]["mae"], 1.);
    assert_eq!(full["scores"]["persistence"]["mae"], 2.);
}

#[test]
fn issue_clocks_disqualify_answers_already_measured_when_the_forecast_was_made() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let args = [
        "forecast",
        "s.csv",
        "--time",
        "t",
        "--issued",
        "at",
        "--target",
        "v",
        "--steps",
        "2",
        "--warmup",
        "1",
        "--level-scale",
        "1",
        "--change-scale",
        "1",
    ];
    // The first two issues are answered at exactly the issue time and
    // one unit before it. Row 3 is issued at 49; its target is at 50.
    let rows = "t,at,v\n10,30,2\n20,41,3\n30,49,4\n40,49,7\n50,51,5\n60,60,9\n70,70,8\n";
    fs::write(dir.join("s.csv"), rows).unwrap();
    let result = report(dir, &args);
    assert_eq!(result["nonpositive_lead"], 2);
    assert_eq!(result["updates"], 3);
    assert_eq!(result["pending"], 2);
    assert_eq!(result["warmup"], 2);
    assert_eq!(result["scored"], 1);
    // The first eligible step is on [1,1], target +1. The next issue at
    // row 5 uses [1,-1], so its predicted change is just the 0.05 bias.
    assert!((result["scores"]["online"]["mae"].as_f64().unwrap() - 2.95).abs() < 1e-10);
    for bad in ["10,9,2\n", "10,30,2\n20,29,3\n", "10,bad,2\n"] {
        fs::write(dir.join("s.csv"), format!("t,at,v\n{bad}")).unwrap();
        assert!(run(dir, &args, false).contains("record"));
    }
}

#[test]
fn regular_series_restart_after_both_missing_and_short_ticks() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("s.csv"),
        "t,v\n0,2\n6,4\n9,5\n15,6\n27,9\n33,10\n39,12\n",
    )
    .unwrap();
    let result = report(
        dir,
        &[
            "forecast",
            "s.csv",
            "--time",
            "t",
            "--target",
            "v",
            "--interval",
            "6",
            "--steps",
            "2",
            "--level-scale",
            "10",
            "--change-scale",
            "1",
        ],
    );
    assert_eq!(result["discarded"], 4);
    assert_eq!(result["pending"], 2);
    assert_eq!(result["updates"], 1);
    assert_eq!(result["nonpositive_lead"], 0);
    assert_eq!(result["scores"], Value::Null);
}

#[test]
fn invalid_series_never_publish_a_partial_trace_or_overwrite_a_file() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let args = [
        "forecast",
        "s.csv",
        "--time",
        "t",
        "--target",
        "v",
        "--level-scale",
        "10",
        "--change-scale",
        "2",
        "--trace",
        "trace.csv",
    ];
    for suffix in ["2,7", "1,7", "3,inf", "3,", "3,NaN", "bad,3"] {
        fs::write(dir.join("s.csv"), format!("t,v\n1,1\n2,2\n{suffix}\n")).unwrap();
        assert!(run(dir, &args, false).contains("record 3"));
        assert!(!dir.join("trace.csv").exists());
    }
    fs::write(dir.join("s.csv"), "t,v\n1,1\n2,2\n").unwrap();
    fs::write(dir.join("trace.csv"), "previous trace").unwrap();
    run(dir, &args, false);
    assert_eq!(
        fs::read_to_string(dir.join("trace.csv")).unwrap(),
        "previous trace"
    );
}

#[test]
fn ridge_tutorial_scores_held_out_rows_and_resumes_across_processes() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    for file in ["trips.csv", "held-out.csv", "more-trips.csv"] {
        fs::copy(Path::new("examples").join(file), dir.join(file)).unwrap();
    }
    run(
        dir,
        &[
            "fit",
            "ridge",
            "trips.csv",
            "model.json",
            "--target",
            "minutes",
            "--batch-size",
            "2",
        ],
        true,
    );
    // Balanced design, means (2,1,8), cross products (8,4), Gram = 4I.
    // Alpha 1 gives slopes (1.6,0.8); test columns are in reverse order.
    let scores = report(
        dir,
        &["score", "model.json", "held-out.csv", "--batch-size", "1"],
    );
    assert_eq!(scores["rows"], 3);
    for (metric, expected) in [("mae", 2. / 3.), ("rmse", (2f64 / 3.).sqrt()), ("r2", 0.96)] {
        assert!((scores[metric].as_f64().unwrap() - expected).abs() < 1e-12);
    }
    run(dir, &["update", "model.json", "more-trips.csv"], true);
    let summary = report(dir, &["inspect", "model.json"]);
    assert_eq!(summary["rows"], 6);
    assert_eq!(summary["features"], json!(["km", "stops"]));
    fs::write(dir.join("query.csv"), "stops,km\n1,3\n").unwrap();
    let prediction = run(dir, &["predict", "model.json", "query.csv"], true);
    let mut lines = prediction.lines();
    assert_eq!(lines.next(), Some("prediction"));
    let y: f64 = lines.next().unwrap().parse().unwrap();
    assert!((y - (8. + 24. / 13.)).abs() < 1e-12);
}

#[test]
fn gaussian_nb_keeps_quoted_labels_and_appends_new_probability_columns() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    fs::write(
        dir.join("a.csv"),
        "type,x\n\"red, dark\",0\n\"red, dark\",1\nblue,8\nblue,9\n",
    )
    .unwrap();
    fs::write(dir.join("b.csv"), "x,type\n-9,green\n-8,green\n").unwrap();
    fs::write(
        dir.join("c.csv"),
        "x,type\n8.5,blue\n0.3,\"red, dark\"\n-8.7,green\n",
    )
    .unwrap();
    run(
        dir,
        &[
            "fit",
            "gaussian-nb",
            "a.csv",
            "m",
            "--target",
            "type",
            "--batch-size",
            "1",
        ],
        true,
    );
    run(dir, &["update", "m", "b.csv"], true);
    assert_eq!(
        report(dir, &["inspect", "m"])["classes"],
        json!(["red, dark", "blue", "green"])
    );
    assert_eq!(
        run(dir, &["predict", "m", "c.csv"], true),
        "prediction\nblue\n\"red, dark\"\ngreen\n"
    );
    let csv = run(dir, &["predict", "m", "c.csv", "--proba"], true);
    let mut reader = csv::Reader::from_reader(csv.as_bytes());
    assert_eq!(
        reader.headers().unwrap().iter().collect::<Vec<_>>(),
        ["p:red, dark", "p:blue", "p:green"]
    );
    let rows: Vec<Vec<f64>> = reader.deserialize().map(Result::unwrap).collect();
    assert_eq!(rows.len(), 3);
    for (row, j) in rows.iter().zip([1, 0, 2]) {
        assert!(row[j] > 0.99);
        assert!((row.iter().sum::<f64>() - 1.).abs() < 1e-12);
    }
    assert_eq!(
        report(dir, &["score", "m", "c.csv"]),
        json!({"rows":3,"accuracy":1.})
    );
}

#[test]
fn cluster_unlabeled_rows_and_resume_with_reordered_headers() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    for file in ["sessions.csv", "new-sessions.csv", "check-sessions.csv"] {
        fs::copy(Path::new("examples").join(file), dir.join(file)).unwrap();
    }
    let fit = [
        "fit",
        "mini-batch-kmeans",
        "sessions.csv",
        "m",
        "--clusters",
        "2",
        "--seed",
        "17",
    ];
    for bad in [
        ["--batch-size", "1"],
        ["--alpha", "1"],
        ["--target", "orders"],
    ] {
        run(dir, &[fit.as_slice(), bad.as_slice()].concat(), false);
        assert!(!dir.join("m").exists());
    }
    run(dir, &fit, true);
    let score = ["score", "m", "check-sessions.csv", "--batch-size", "1"];
    assert_eq!(
        report(dir, &score),
        json!({"rows":4,"inertia":3.,"mean_squared_distance":0.75})
    );
    let pred = run(dir, &["predict", "m", "check-sessions.csv"], true);
    let ids: Vec<_> = pred.lines().collect();
    assert_eq!(ids[0], "cluster");
    assert_eq!(ids[1], ids[3]);
    assert_eq!(ids[2], ids[4]);
    assert_ne!(ids[1], ids[2]);
    run(
        dir,
        &["predict", "m", "check-sessions.csv", "--proba"],
        false,
    );
    run(dir, &["update", "m", "new-sessions.csv"], true);
    assert_eq!(
        report(dir, &["inspect", "m"]),
        json!({"algorithm":"mini-batch-kmeans",
        "features":["visits","orders"],"clusters":2,"steps":2,"rows":6,"version":1,"target":null})
    );
    assert_eq!(
        report(dir, &score),
        json!({"rows":4,"inertia":5.,"mean_squared_distance":1.25})
    );
    let before = fs::read(dir.join("m")).unwrap();
    fs::write(dir.join("bad.csv"), "orders,visits\n2,4\n3,oops\n").unwrap();
    run(dir, &["update", "m", "bad.csv", "--batch-size", "1"], false);
    assert_eq!(fs::read(dir.join("m")).unwrap(), before);
}

#[test]
fn bad_rows_headers_or_checkpoint_versions_do_not_replace_the_last_fit() {
    let tmp = tempdir().unwrap();
    let dir = tmp.path();
    let model = dir.join("m");
    let fit = ["fit", "ridge", "data.csv", "m", "--target", "y"];
    fs::write(dir.join("data.csv"), "x,y\n1,2\n2,4\n").unwrap();
    run(dir, &fit, true);
    let saved = fs::read(&model).unwrap();
    fs::write(dir.join("data.csv"), "x,y\n1,3\n").unwrap();
    run(dir, &fit, false);
    for text in [
        "x,y\n3,6\nNaN,8\n",
        "x,x,y\n1,2,3\n",
        "x,y\n",
        "z,y\n1,2\n",
        "x,y,z\n1,2,3\n",
        "x,y\n1,inf\n",
    ] {
        fs::write(dir.join("data.csv"), text).unwrap();
        run(
            dir,
            &["update", "m", "data.csv", "--batch-size", "1"],
            false,
        );
        assert_eq!(fs::read(&model).unwrap(), saved);
    }
    let mut invalid: Value = serde_json::from_slice(&saved).unwrap();
    invalid["version"] = json!(37);
    fs::write(&model, invalid.to_string()).unwrap();
    assert!(run(dir, &["inspect", "m"], false).contains("unsupported checkpoint version"));
}
