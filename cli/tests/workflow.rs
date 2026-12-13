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
