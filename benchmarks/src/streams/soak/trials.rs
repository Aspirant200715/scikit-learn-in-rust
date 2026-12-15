//! Shared order and summaries for repeated deadline experiments.
use super::Window;
use crate::streams::bench::paired::quartiles;

pub(super) const PAIRS: usize = 8;

// One control and one comparison in each round. Balance both which pair
// runs first and which member of a pair runs first.
pub(super) fn design() -> impl Iterator<Item = (bool, bool)> {
    (0..PAIRS).flat_map(|round| {
        let first = round % 2 == 0;
        let control_first = round % 4 < 2;
        [(control_first, first), (!control_first, first)]
    })
}

// The input windows have all passed the checks for nonempty paced trials.
pub(super) fn print(label: &str, pairs: &[[&Window; 2]], sleeps: Option<[u64; 2]>) {
    let response = |w: &Window| w.response_ns.as_ref().unwrap().p99 as f64 / 1e6;
    let changes: Vec<_> = pairs
        .iter()
        .map(|[a, b]| response(b) - response(a))
        .collect();
    let wins = changes.iter().filter(|&&v| v < 0.).count();
    let [q1, median, q3] = quartiles(changes);
    println!(
        "{label} · Δ response p99 {median:+.3} ms [{q1:+.3}, {q3:+.3}] · lower in {wins}/{PAIRS} pairs"
    );
    for (i, side) in ["A", "B"].iter().enumerate() {
        let median = |f: fn(&Window) -> f64| quartiles(pairs.iter().map(|p| f(p[i])).collect())[1];
        let sum = |f: fn(&Window) -> u64| pairs.iter().map(|p| f(p[i])).sum::<u64>();
        let late = sum(|w| w.late);
        let dropped = sum(|w| w.dropped);
        let offered = sum(|w| w.completed) + dropped;
        let on_time = 100. * (offered - late - dropped) as f64 / offered as f64;
        let extra = sleeps.map_or_else(String::new, |s| format!(" · {} sleeps", s[i]));
        println!(
            "  {side} · median p99: predict {:.0} ns, update {:.0} ns, response {:.3} ms · {on_time:.3}% on time · {late} late · {dropped} dropped{extra}",
            median(|w| w.predict_ns.as_ref().unwrap().p99 as f64),
            median(|w| w.update_ns.as_ref().unwrap().p99 as f64),
            median(response),
        );
    }
}
