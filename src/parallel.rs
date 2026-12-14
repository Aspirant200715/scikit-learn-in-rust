//! Bounded training workspaces, independent of the Rayon pool size.
use crate::Result;
use rayon::prelude::*;

/// Run jobs in fixed batches with at most `width` jobs in flight.
/// Consume each batch serially in index order before starting the next,
/// so large outputs need not be retained for all jobs at once. Nested Rayon
/// work still uses the caller's pool. An error prevents later batches.
pub(crate) fn for_each_bounded<T: Send>(
    n: usize,
    width: usize,
    job: impl Fn(usize) -> Result<T> + Sync,
    mut consume: impl FnMut(usize, T),
) -> Result<()> {
    if width == 0 {
        return Err("parallel width must be positive");
    }
    if n == 0 {
        return Ok(());
    }
    let width = width.min(n);
    for start in (0..n).step_by(width) {
        let end = start + width.min(n - start);
        let results = (start..end)
            .into_par_iter()
            .map(&job)
            .collect::<Result<Vec<_>>>()?;
        for (offset, value) in results.into_iter().enumerate() {
            consume(start + offset, value);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        Barrier,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn bounds_work_and_consumes_in_order() -> Result<()> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| {
            let active = AtomicUsize::new(0);
            let peak = AtomicUsize::new(0);
            let barrier = Barrier::new(2);
            let mut output = Vec::new();
            for_each_bounded(
                7,
                2,
                |i| {
                    let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(count, Ordering::SeqCst);
                    if i < 6 {
                        barrier.wait();
                    }
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok(i * i)
                },
                |i, value| {
                    assert_eq!(active.load(Ordering::SeqCst), 0);
                    output.push((i, value));
                },
            )?;
            assert_eq!(peak.load(Ordering::SeqCst), 2);
            assert_eq!(output, (0..7).map(|i| (i, i * i)).collect::<Vec<_>>());
            Ok(())
        })
    }

    #[test]
    fn empty_zero_serial_and_oversized_limits() -> Result<()> {
        assert!(for_each_bounded(0, 0, |_| Ok(()), |_, _| {}).is_err());
        for_each_bounded(0, 1, |_| -> Result<()> { panic!("empty jobs") }, |_, _| {})?;
        for width in [1, 3, usize::MAX] {
            let mut output = Vec::new();
            for_each_bounded(5, width, Ok, |i, value| output.push((i, value)))?;
            assert_eq!(output, (0..5).map(|i| (i, i)).collect::<Vec<_>>());
        }
        Ok(())
    }

    #[test]
    fn failure_stops_before_later_batches() {
        let mut output = Vec::new();
        let result = for_each_bounded(
            6,
            2,
            |i| {
                assert!(i < 4);
                if i == 2 { Err("failed fit") } else { Ok(i) }
            },
            |_, value| output.push(value),
        );
        assert_eq!(result, Err("failed fit"));
        assert_eq!(output, vec![0, 1]);
    }
}
