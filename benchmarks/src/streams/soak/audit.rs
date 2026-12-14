//! Reconstruct the numerical trajectory, not the original clock readings.
//! The only shared inputs are the seeded draws and completed rows per window.
use super::{RATE, Signal, WARMUP, Window, load};
use anyhow::{Result, ensure};
use std::path::Path;

const TOLERANCE: f64 = 1e-9;

pub(super) fn check_errors(windows: &[Window], total: &Window) -> Result<(f64, f64)> {
    // Bound the work even for a hand-edited unpaced report. This is the
    // largest offered row count supported by the paced harness.
    ensure!(
        total.completed <= 86_400 * 100_000,
        "too many rows for replay"
    );
    let mut stream = Signal::default();
    let (mut a, mut b, mut c) = (0., 0., 0.);
    let mut step = || {
        let ([x, y], target) = stream.draw();
        let residual = target - (a * x + b * y + c);
        let update = RATE * residual;
        a += update * x;
        b += update * y;
        c += update;
        residual * residual
    };
    for _ in 0..WARMUP {
        step();
    }
    let mut total_sse = 0.;
    let mut worst = 0_f64;
    for w in windows {
        // The recorder processes late rows, but never draws a dropped row.
        let Some(saved) = w.online_rmse else { continue };
        let sse = (0..w.completed).map(|_| step()).sum::<f64>();
        let delta = ((sse / w.completed as f64).sqrt() - saved).abs();
        ensure!(
            delta <= TOLERANCE,
            "RMSE differs by {delta:e} at {}s",
            w.until_s
        );
        worst = worst.max(delta);
        total_sse += sse;
    }
    let gap = ((total_sse / total.completed as f64).sqrt() - total.online_rmse.unwrap()).abs();
    ensure!(gap <= TOLERANCE, "overall RMSE differs by {gap:e}");
    Ok((worst, gap))
}

fn median_mib(windows: &[Window]) -> f64 {
    let mut rss: Vec<_> = windows.iter().map(|w| w.end_bytes).collect();
    rss.sort_unstable();
    let n = rss.len();
    (rss[(n - 1) / 2] as f64 + rss[n / 2] as f64) / (2. * 1048576.)
}

pub(in crate::streams) fn run(dir: &Path) -> Result<()> {
    let run = load(dir)?;
    let total = &run.report.total;
    let (worst, gap) = check_errors(&run.windows, total)?;
    let n = run.windows.len();
    let scored = run.windows.iter().filter(|w| w.completed > 0).count();
    println!(
        "{} warm-up + {} completed ({} late) · {} dropped · {scored}/{n} windows with scores",
        WARMUP, total.completed, total.late, total.dropped
    );
    println!("Absolute RMSE difference · worst window {worst:e} · whole run {gap:e}");
    let k = n / 4;
    if k > 0 {
        println!(
            "Median window-end RSS · first {k}: {:.3} MiB · last {k}: {:.3} MiB",
            median_mib(&run.windows[..k]),
            median_mib(&run.windows[n - k..])
        );
    }
    Ok(())
}

#[test]
fn dropped_work_does_not_advance_the_generator_and_swapped_errors_fail() -> Result<()> {
    use super::{Counters, Experiment};
    use std::time::{Duration, Instant};

    let mut model = Experiment::default();
    let mut warm = Counters::default();
    for _ in 0..WARMUP {
        model.process(&mut warm, None)?;
    }
    let mut total = Counters::default();
    let mut windows = vec![];
    let late = Instant::now() - Duration::from_secs(1);
    // The second nonempty window straddles the first reversal.
    for (i, rows) in [500, 0, 500, 1000].into_iter().enumerate() {
        let mut stats = Counters {
            dropped: 1000 - rows,
            ..Default::default()
        };
        for _ in 0..rows {
            model.process(&mut stats, Some(late))?;
        }
        total.merge(&stats);
        windows.push(stats.summary(i as u64 + 1, Duration::from_secs(1)));
    }
    let all = total.summary(4, Duration::from_secs(4));
    assert_eq!((all.completed, all.late, all.dropped), (2000, 2000, 2000));
    check_errors(&windows, &all)?;
    // Equal-sized blocks: swapping their RMSEs preserves the weighted total.
    let [first, _, third, _] = windows.as_mut_slice() else {
        unreachable!()
    };
    std::mem::swap(&mut first.online_rmse, &mut third.online_rmse);
    assert!(
        check_errors(&windows, &all)
            .unwrap_err()
            .to_string()
            .contains("at 1s")
    );
    Ok(())
}
