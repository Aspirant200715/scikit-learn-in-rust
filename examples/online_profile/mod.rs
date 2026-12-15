//! Small, opt-in measurements of an already prepared stream. Each invocation
//! returns nanoseconds per row. Both the order and the control are balanced.
use sklearn_rust::Result;

fn median(mut values: [f64; 8]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    (values[3] + values[4]) / 2.
}

pub fn paired(
    baseline: &str,
    candidate: &str,
    mut measure: impl FnMut(bool) -> Result<f64>,
) -> Result<()> {
    let mut recorded = [[[0.; 2]; 2]; 8];
    for (round, trials) in recorded.iter_mut().enumerate() {
        let control_first = round % 4 < 2;
        let first = round % 2;
        for control in [control_first, !control_first] {
            let pair = &mut trials[usize::from(control)];
            for side in [first, 1 - first] {
                let ns = measure(control || side == 1)?;
                if !ns.is_finite() || ns <= 0. {
                    return Err("increase the workload to resolve the timing");
                }
                pair[side] = ns;
            }
        }
    }
    // Print only after all trials, so recording a slow terminal or file
    // cannot insert extra pauses between the two sides of any pair.
    if std::env::var("SKLEARN_PROFILE_PAIRS").as_deref() == Ok("1") {
        println!("round,first_pair,first_side,a_ns,b_ns,control_1_ns,control_2_ns");
        for (i, [[a, b], [c, d]]) in recorded.iter().enumerate() {
            let pair = if i % 4 < 2 { "control" } else { "comparison" };
            let side = if i % 2 == 0 { "left" } else { "right" };
            println!("{},{pair},{side},{a},{b},{c},{d}", i + 1);
        }
    }
    for (index, name) in [baseline, candidate].into_iter().enumerate() {
        let pairs = recorded.map(|round| round[index]);
        let a = median(pairs.map(|pair| pair[0]));
        let b = median(pairs.map(|pair| pair[1]));
        let mut ratios = pairs.map(|[x, y]| x / y);
        ratios.sort_unstable_by(f64::total_cmp);
        let lower = (ratios[1] + ratios[2]) / 2.;
        let upper = (ratios[5] + ratios[6]) / 2.;
        let faster = ratios.iter().filter(|&&r| r > 1.).count();
        println!(
            "{name} / {candidate}: {a:.2} / {b:.2} ns/row · paired throughput {:.3}× [{lower:.3}, {upper:.3}] · faster {faster}/8",
            median(ratios)
        );
    }
    Ok(())
}
