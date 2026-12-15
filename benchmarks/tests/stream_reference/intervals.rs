//! Reconstruct the bands from scikit-learn SGDRegressor results. Search
//! by receipt time for each question and score in integer millionths.
use super::{Example, close};
use serde_json::Value;

pub(super) struct Answer {
    minute: u32,
    issued: i64,
    received: i64,
    observed: f64,
    centers: [f64; 2],
}

impl Answer {
    pub(super) fn new(issue: &Example, received: i64, observed: f64) -> Self {
        Self {
            minute: issue.minute,
            issued: issue.issued,
            received,
            observed,
            centers: [issue.online, issue.level],
        }
    }

    fn miss(&self, model: usize) -> i64 {
        ((self.centers[model] - self.observed).abs() * 1_000_000.).round() as i64
    }
}

pub(super) fn check(feed: &str, answers: &[Answer], report: &Value, published: bool) {
    let from = report["from_minute"].as_u64().unwrap() as u32;
    if published {
        assert_eq!(from, 300);
        assert_eq!(report["minutes"], 600);
    }
    assert_eq!(report["history"], 19);
    assert_eq!(report["rank"], 18);
    assert_eq!(report["nominal_percent"], 90);
    assert_eq!(report["eta"], 0.05);
    let summary = &report["feeds"][feed];
    let rows = summary["forecasts"].as_array().unwrap();
    let mut saved = rows.iter();
    let mut shared = 0;
    let mut totals = [[[0_i64; 3]; 2]; 2];
    let methods = ["online", "persistence"];
    let modes = ["fixed", "rolling"];
    for answer in answers.iter().filter(|a| a.minute >= from) {
        shared += 1;
        let known: Vec<_> = answers
            .iter()
            .filter(|a| a.received <= answer.issued)
            .collect();
        if known.len() < 19 {
            continue;
        }
        let row = saved.next().unwrap();
        assert_eq!(row["issue_minute"], answer.minute);
        assert_eq!(row["issued_ms"], answer.issued);
        assert_eq!(row["received_ms"], answer.received);
        assert_eq!(row["available"], known.len());
        assert_eq!(row["last_answer_ms"], known.last().unwrap().received);
        close(row["observed"].as_f64().unwrap(), answer.observed);
        for (i, name) in methods.into_iter().enumerate() {
            let point = &row[name];
            let error = answer.miss(i);
            close(point["center"].as_f64().unwrap(), answer.centers[i]);
            close(point["error"].as_f64().unwrap(), error as f64 / 1e6);
            for (j, mode) in modes.into_iter().enumerate() {
                let start = if j == 0 { 0 } else { known.len() - 19 };
                let mut sample: Vec<_> =
                    known[start..start + 19].iter().map(|a| a.miss(i)).collect();
                sample.sort_unstable();
                let r = sample[17];
                close(point[mode].as_f64().unwrap(), r as f64 / 1e6);
                let [covered, width, score] = &mut totals[i][j];
                *covered += i64::from(error <= r);
                *width += 2 * r;
                *score += if error > r {
                    20 * error - 18 * r
                } else {
                    2 * r
                };
            }
        }
    }
    assert!(saved.next().is_none());
    assert_eq!(summary["shared"], shared);
    assert_eq!(summary["insufficient_history"], shared - rows.len());
    for (i, name) in methods.into_iter().enumerate() {
        let result = &summary[name];
        if rows.is_empty() {
            assert!(result.is_null());
            continue;
        }
        let mean = |v: i64| v as f64 / 1e6 / rows.len() as f64;
        for (j, mode) in modes.into_iter().enumerate() {
            let [count, width, score] = totals[i][j];
            assert_eq!(result[mode]["covered"], count);
            close(result[mode]["mean_width"].as_f64().unwrap(), mean(width));
            close(result[mode]["mean_score"].as_f64().unwrap(), mean(score));
        }
        close(
            result["mean_score_delta"].as_f64().unwrap(),
            mean(totals[i][1][2] - totals[i][0][2]),
        );
    }
}
