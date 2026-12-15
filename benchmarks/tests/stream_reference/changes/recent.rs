//! Use all earlier eligible answers in the reference stream, then take a
//! fresh slice for each issue. The production code instead shifts a word.
use super::{PyDict, PyResult, Python, ToPyArray, Value, close};
use pyo3::prelude::*;
use sklearn_rust::metrics::native::DiscreteBinaryRanking;

pub(super) struct Query {
    pub minute: u32,
    pub issued: i64,
    pub current: f64,
    pub online: f64,
    pub status: &'static str,
    pub next: Option<(i64, i64, f64)>,
}

pub(super) fn check(py: Python<'_>, study: &Value, name: &str, queries: &[Query]) -> PyResult<()> {
    let result = &study["feeds"][name];
    let mut saved = result["forecasts"].as_array().unwrap().iter();
    let from = study["from_minute"].as_u64().unwrap() as u32;
    let minutes = study["minutes"].as_u64().unwrap() as u32;
    let mut counts = [0; 5];
    let mut scored = vec![];
    let mut levels = DiscreteBinaryRanking::new(33).unwrap();
    let mut past = Vec::<i64>::new();
    let mut last = None;
    for q in queries {
        let answer = if q.status == "answered" { q.next } else { None };
        if q.minute >= from {
            let sample = &past[past.len().saturating_sub(32)..];
            let frequency =
                |ys: &[i64]| (1 + ys.iter().sum::<i64>()) as f64 / (ys.len() + 2) as f64;
            let p = [frequency(sample), frequency(&past), q.online];
            let bucket = match q.status {
                "pending" => 0,
                "gap" => 1,
                "nonpositive_lead" => 2,
                "answered" if past.len() < 12 => 3,
                "answered" => 4,
                _ => unreachable!(),
            };
            counts[bucket] += 1;
            let row = saved.next().unwrap();
            assert_eq!(row["issue_minute"], q.minute);
            assert_eq!(row["issued_ms"], q.issued);
            assert_eq!(row["current"], q.current);
            assert_eq!(row["last_answer_ms"].as_i64(), last);
            assert_eq!(row["answers"], past.len());
            assert_eq!(row["changes"], past.iter().sum::<i64>());
            assert_eq!(row["recent_answers"], sample.len());
            let bits: u64 = sample
                .iter()
                .rev()
                .enumerate()
                .map(|(i, &y)| (y as u64) << i)
                .sum();
            assert_eq!(row["recent_bits"], bits);
            assert_eq!(row["recent_changes"], sample.iter().sum::<i64>());
            assert_eq!(row["status"], q.status);
            assert_eq!(row["scored"], bucket == 4);
            for (key, probability) in ["recent", "frequency", "online"].into_iter().zip(p) {
                close(row[key].as_f64().unwrap(), probability);
            }
            if let Some((event_s, receipt, y)) = answer {
                let changed = i64::from(q.current != y);
                assert_eq!(row["event_s"], event_s);
                assert_eq!(row["received_ms"], receipt);
                assert_eq!(row["observed"], y);
                assert_eq!(row["changed"], changed == 1);
                let losses = p.map(|x| (x - changed as f64).powi(2));
                for (key, value) in ["recent_loss", "frequency_loss", "online_loss"]
                    .into_iter()
                    .zip(losses)
                {
                    close(row[key].as_f64().unwrap(), value);
                }
                if bucket == 4 {
                    // The denominator is constant only after 32 answers.
                    // Never round an earlier probability to a nearby level.
                    if sample.len() == 32 {
                        let level = sample.iter().sum::<i64>() as usize;
                        levels.partial_fit_one(changed as usize, level).unwrap();
                    }
                    scored.push((q.minute, changed, p, losses[0] - losses[1]));
                }
            } else {
                assert!(row["recent_loss"].is_null());
            }
        }
        if let Some((_, receipt, y)) = answer {
            past.push(i64::from(q.current != y));
            last = Some(receipt);
        }
    }
    assert!(saved.next().is_none());
    assert_eq!(result["later"]["issued"], counts.iter().sum::<usize>());
    for (key, n) in ["pending", "gap", "nonpositive_lead", "warmup", "scored"]
        .into_iter()
        .zip(counts)
    {
        assert_eq!(result["later"][key], n);
    }
    let blocks = result["blocks"].as_array().unwrap();
    assert_eq!(blocks.len(), (minutes - from).div_ceil(30) as usize);
    for (i, block) in blocks.iter().enumerate() {
        let start = from + i as u32 * 30;
        assert_eq!(block["from_minute"], start);
        assert_eq!(block["until_minute"], (start + 30).min(minutes));
        let rows: Vec<_> = scored
            .iter()
            .filter(|r| (r.0 - from) / 30 == i as u32)
            .collect();
        assert_eq!(block["scored"], rows.len());
        assert_eq!(block["changes"], rows.iter().map(|r| r.1).sum::<i64>());
        if rows.is_empty() {
            assert!(block["mean_brier_delta"].is_null());
        } else {
            close(
                block["mean_brier_delta"].as_f64().unwrap(),
                rows.iter().map(|r| r.3).sum::<f64>() / rows.len() as f64,
            );
        }
    }
    let scores = &result["scores"];
    if scored.is_empty() {
        assert!(scores.is_null());
        return Ok(());
    }
    let y: Vec<i64> = scored.iter().map(|r| r.1).collect();
    let changes = y.iter().sum::<i64>();
    assert_eq!(scores["changes"], changes);
    let y = y.to_pyarray(py);
    close(
        scores["prevalence"].as_f64().unwrap(),
        y.call_method0("mean")?.extract()?,
    );
    let metrics = py.import("sklearn.metrics")?;
    let labels = PyDict::new(py);
    labels.set_item("labels", vec![0, 1])?;
    let positive = PyDict::new(py);
    positive.set_item("pos_label", 1)?;
    let mut brier = [0.; 3];
    for (i, key) in ["recent", "frequency", "online"].into_iter().enumerate() {
        let p = scored
            .iter()
            .map(|r| r.2[i])
            .collect::<Vec<_>>()
            .to_pyarray(py);
        let m = &scores[key];
        brier[i] = metrics
            .call_method("brier_score_loss", (&y, &p), Some(&positive))?
            .extract()?;
        let loss = metrics
            .call_method("log_loss", (&y, &p), Some(&labels))?
            .extract()?;
        close(m["brier"].as_f64().unwrap(), brier[i]);
        close(m["log_loss"].as_f64().unwrap(), loss);
        // Check the histogram against the original, unrounded probabilities.
        // The extra AUC check is a consistency test, not a selection rule.
        if key == "recent" && levels.count() == scored.len() {
            close(
                levels.average_precision_score().unwrap(),
                m["average_precision"].as_f64().unwrap_or(0.),
            );
            if changes > 0 && changes < scored.len() as i64 {
                let auc = metrics.call_method1("roc_auc_score", (&y, &p))?.extract()?;
                close(levels.roc_auc_score().unwrap(), auc);
            } else {
                assert!(levels.roc_auc_score().is_err());
            }
        }
        if changes == 0 {
            assert!(m["average_precision"].is_null());
        } else {
            let ap = metrics
                .call_method1("average_precision_score", (&y, &p))?
                .extract()?;
            close(m["average_precision"].as_f64().unwrap(), ap);
        }
    }
    close(
        scores["mean_brier_delta"].as_f64().unwrap(),
        brier[0] - brier[1],
    );
    Ok(())
}
