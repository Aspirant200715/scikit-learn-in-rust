//! Whole-window comparisons of independent paced processes. Schedules are
//! anchored to UTC once, then advance on each process's monotonic clock.
use super::{Latency, Run, Window, load, write_new};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::path::Path;

fn bounds(run: &Run) -> (i64, i64) {
    let start = run.report.start_ms;
    (start, start + run.report.total.until_s as i64 * 1000)
}

// Keep only full windows wholly inside the shared schedule. Choose the
// nearest equal-duration windows, never counting a window more than once.
// A tie at exactly half a window goes to the earlier pair.
fn matched(a: &Run, b: &Run) -> Option<Value> {
    let (a0, a1) = bounds(a);
    let (b0, b1) = bounds(b);
    let start = a0.max(b0);
    let stop = a1.min(b1);
    let span = a.report.window_seconds as i64 * 1000;
    let first = |origin: i64| origin + (start - origin + span - 1) / span * span;
    let (mut left, mut right) = (first(a0), first(b0));
    if left * 2 + span < right * 2 {
        left += span;
    } else if right * 2 + span < left * 2 {
        right += span;
    }
    let count = (stop - left.max(right)) / span;
    if count <= 0 {
        return None;
    }
    let group = |run: &Run, from: i64| {
        let i = ((from - run.report.start_ms) / span) as usize;
        let rows = &run.windows[i..i + count as usize];
        let sum = |f: fn(&Window) -> u64| rows.iter().map(f).sum::<u64>();
        let times = |select: fn(&Window) -> &Option<Latency>| {
            let mut v: Vec<_> = rows
                .iter()
                .filter_map(|w| select(w).as_ref().map(|q| q.p99))
                .collect();
            v.sort_unstable();
            let n = v.len();
            let median = (n > 0).then(|| (v[(n - 1) / 2] as f64 + v[n / 2] as f64) / 2.);
            json!({"samples": n, "median_ns": median, "worst_ns": v.last()})
        };
        let completed = sum(|w| w.completed);
        let late = sum(|w| w.late);
        let dropped = sum(|w| w.dropped);
        json!({
            "from_ms": from, "until_ms": from + count * span,
            "completed": completed, "late": late, "dropped": dropped,
            "on_time_fraction": (completed - late) as f64 / (completed + dropped) as f64,
            "rows_per_second": completed as f64 * 1e9 / sum(|w| w.elapsed_ns) as f64,
            "peak_bytes": rows.iter().map(|w| w.peak_bytes).max(),
            "end_bytes": rows.last().unwrap().end_bytes,
            "window_p99": {
                "predict": times(|w| &w.predict_ns),
                "update": times(|w| &w.update_ns),
                "response": times(|w| &w.response_ns)
            }
        })
    };
    Some(json!({
        "pairs": count, "offset_ms": right - left,
        "shared_ms_per_pair": span - (right - left).abs(),
        "baseline": group(a, left), "candidate": group(b, right)
    }))
}

fn compare(a: &Run, b: &Run) -> Result<Value> {
    ensure!(
        a.report.target_rows_per_second > 0 && b.report.target_rows_per_second > 0,
        "expected two paced runs"
    );
    ensure!(
        a.report.system == b.report.system
            && a.report.target_rows_per_second == b.report.target_rows_per_second
            && a.report.window_seconds == b.report.window_seconds,
        "different environment, offered rate or window length"
    );
    // A sleep or a wall-clock adjustment can decouple nominal UTC schedules.
    // Do not infer simultaneous windows from a run with a large discrepancy.
    let clocks_agree = [a, b]
        .iter()
        .all(|run| run.report.end_ms.abs_diff(bounds(run).1) <= 1000);
    Ok(json!({
        "baseline": a.report, "candidate": b.report,
        "clocks_agree": clocks_agree,
        "matched": if clocks_agree { matched(a, b) } else { None }
    }))
}

pub(in crate::streams) fn archive(root: &Path) -> Result<Value> {
    let a = load(&root.join("paced"))?;
    let b = load(&root.join("optimized"))?;
    ensure!(
        a.report.total.until_s >= 7200 && b.report.total.until_s >= 7200,
        "expected multi-hour runs"
    );
    let result = compare(&a, &b)?;
    ensure!(!result["matched"].is_null(), "no matching load windows");
    Ok(result)
}

pub(in crate::streams) fn run(
    baseline: &Path,
    candidate: &Path,
    output: Option<&Path>,
) -> Result<()> {
    let a = load(baseline)?;
    let b = load(candidate)?;
    let result = compare(&a, &b)?;
    println!(
        "Whole runs    rows/s     late   dropped   predict ns   update ns   response ms   peak MiB"
    );
    for (label, w) in [
        ("Baseline", &a.report.total),
        ("Candidate", &b.report.total),
    ] {
        println!(
            "{label:<10} {:>9.2} {:>8} {:>9} {:>12} {:>11} {:>13.3} {:>10.2}",
            w.rows_per_second,
            w.late,
            w.dropped,
            w.predict_ns.as_ref().unwrap().p99,
            w.update_ns.as_ref().unwrap().p99,
            w.response_ns.as_ref().unwrap().p99 as f64 / 1e6,
            w.peak_bytes as f64 / 1048576.
        );
    }
    println!("Whole-run latencies are pooled p99. Dropped rows have no latency.");
    if result["matched"].is_null() {
        println!(
            "No comparable simultaneous windows. Check start times, duration and clock alignment."
        );
    } else {
        println!(
            "Matched windows · p99 summaries across windows, not pooled:\n{}",
            serde_json::to_string_pretty(&result["matched"])?
        );
    }
    if let Some(path) = output {
        write_new(path, &result)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example(start_ms: i64, seconds: u64) -> Run {
        let make = |until| {
            serde_json::from_value::<Window>(json!({
                "until_s": until, "elapsed_ns": 10_000_000_000_u64,
                "completed": 9900, "late": 20, "dropped": 100, "rows_per_second": 990.,
                "rss_samples": 10, "peak_bytes": until, "end_bytes": until,
                "update_ns": {"p50":1, "p95":2, "p99":until, "max":500}
            }))
            .unwrap()
        };
        Run {
            report: serde_json::from_value(json!({
                "system":"test", "start_ms":start_ms, "end_ms":start_ms + seconds as i64 * 1000,
                "seed":42, "learning_rate":0.05, "flip_every":1024, "warmup":512,
                "target_rows_per_second":1000, "period_ms":20, "window_seconds":10,
                "baseline_bytes":1, "windows_sha256":"test", "total":make(seconds)
            }))
            .unwrap(),
            windows: (10..=seconds).step_by(10).map(make).collect(),
        }
    }

    #[test]
    fn use_whole_matched_windows_and_keep_the_two_clocks_separate() -> Result<()> {
        let a = example(1000, 100);
        let mut b = example(24000, 58);
        let pair = compare(&a, &b)?;
        let m = &pair["matched"];
        assert_eq!(m["pairs"], 4);
        assert_eq!(m["offset_ms"], 3000);
        assert_eq!(m["shared_ms_per_pair"], 7000);
        assert_eq!(m["baseline"]["from_ms"], 31000);
        assert_eq!(m["candidate"]["from_ms"], 34000);
        assert_eq!(m["baseline"]["window_p99"]["update"]["median_ns"], 55.);
        assert_eq!(m["candidate"]["window_p99"]["update"]["median_ns"], 35.);
        assert_eq!(m["candidate"]["on_time_fraction"], 0.988);
        assert_eq!(compare(&b, &a)?["matched"]["offset_ms"], -3000);
        assert!(compare(&a, &example(101000, 80))?["matched"].is_null());
        b.report.end_ms += 12000;
        assert!(compare(&a, &b)?["matched"].is_null());
        b.report.target_rows_per_second = 2000;
        assert!(compare(&a, &b).is_err());
        Ok(())
    }
}
