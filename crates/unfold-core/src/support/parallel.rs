// Copyright 2027 Everett Labs Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Bounded scoped worker pool for independent indexed jobs.

use std::panic;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;
use std::thread;

/// Order in which workers claim indices from `0..n`.
///
/// Results are always returned in ascending index order `0..n`.
#[derive(Clone, Copy)]
pub(crate) enum ScheduleOrder {
    /// Claim `0, 1, ..., n - 1`.
    Forward,
    /// Claim `n - 1, n - 2, ..., 0` so heavier tail jobs start first.
    Reverse,
}

impl ScheduleOrder {
    fn index(self, n: usize, step: usize) -> usize {
        match self {
            Self::Forward => step,
            Self::Reverse => n - 1 - step,
        }
    }
}

/// Number of host workers to use for at most `max_jobs` independent tasks.
///
/// Returns `0` when `max_jobs == 0`, at most `1` on WebAssembly, and otherwise
/// `available_parallelism().min(max_jobs)` (falling back to `1`).
pub(crate) fn available_workers(max_jobs: usize) -> usize {
    if max_jobs <= 1 || cfg!(target_family = "wasm") {
        return max_jobs.min(1);
    }
    thread::available_parallelism()
        .map_or(1, usize::from)
        .min(max_jobs)
}

/// Map `0..n` across up to `workers` scoped threads and return results in
/// ascending index order.
///
/// Runs sequentially when `n <= 1`, `workers <= 1`, or on WebAssembly. If the
/// host refuses to spawn extra threads, the calling thread drains the queue so
/// no work is skipped.
pub(crate) fn map_indices<T: Send>(
    n: usize,
    workers: usize,
    order: ScheduleOrder,
    f: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    if n <= 1 || workers <= 1 || cfg!(target_family = "wasm") {
        return (0..n).map(f).collect();
    }
    let workers = workers.min(n);
    let next = AtomicUsize::new(0);
    let run = || {
        let mut batch = Vec::new();
        loop {
            let step = next.fetch_add(1, Ordering::Relaxed);
            if step >= n {
                return batch;
            }
            let idx = order.index(n, step);
            batch.push((idx, f(idx)));
        }
    };
    let mut rows = thread::scope(|scope| {
        // The caller drains the same queue even when the host limits
        // thread creation. No work is skipped or reordered on output.
        let handles = (1..workers)
            .map_while(|_| thread::Builder::new().spawn_scoped(scope, run).ok())
            .collect::<Vec<_>>();
        let mut rows = run();
        for handle in handles {
            match handle.join() {
                Ok(batch) => rows.extend(batch),
                Err(payload) => panic::resume_unwind(payload),
            }
        }
        rows
    });
    rows.sort_unstable_by_key(|entry| entry.0);
    rows.into_iter().map(|(_, value)| value).collect()
}

/// Fallible counterpart to [`map_indices`].
///
/// Output values and the first error are both reported in ascending input
/// order `0..n`. Single-threaded execution stops at the first error.
pub(crate) fn try_map_indices<T: Send, E: Send>(
    n: usize,
    workers: usize,
    order: ScheduleOrder,
    f: impl Fn(usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    if n <= 1 || workers <= 1 || cfg!(target_family = "wasm") {
        return (0..n).map(f).collect();
    }
    map_indices(n, workers, order, f).into_iter().collect()
}

/// Map each item of `items` using up to [`available_workers`] scoped threads,
/// preserving input order.
pub(crate) fn map_slice<J: Sync, T: Send>(items: &[J], f: impl Fn(&J) -> T + Sync) -> Vec<T> {
    map_indices(
        items.len(),
        available_workers(items.len()),
        ScheduleOrder::Forward,
        |idx| f(&items[idx]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_indices_preserves_ascending_order_across_sizes_workers_and_schedules() {
        for n in [0, 1, 2, 7, 17] {
            let expected = (0..n).map(|i| i * 3 + 1).collect::<Vec<_>>();
            for workers in [0, 1, 2, 4, 8] {
                for order in [ScheduleOrder::Forward, ScheduleOrder::Reverse] {
                    let visits = (0..n).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();
                    let actual = map_indices(n, workers, order, |idx| {
                        visits[idx].fetch_add(1, Ordering::Relaxed);
                        idx * 3 + 1
                    });
                    assert_eq!(actual, expected);
                    assert!(
                        visits
                            .iter()
                            .all(|count| count.load(Ordering::Relaxed) == 1),
                        "every index must be evaluated exactly once for n={n}, workers={workers}"
                    );
                }
            }
        }
    }

    #[test]
    fn try_map_indices_returns_first_error_in_input_order() {
        for workers in [1, 4] {
            for order in [ScheduleOrder::Forward, ScheduleOrder::Reverse] {
                let ok = try_map_indices::<usize, usize>(6, workers, order, |idx| Ok(idx + 10));
                assert_eq!(ok, Ok(vec![10, 11, 12, 13, 14, 15]));

                let visits = (0..8).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();
                let err = try_map_indices(8, workers, order, |idx| {
                    visits[idx].fetch_add(1, Ordering::Relaxed);
                    if idx == 2 || idx == 5 {
                        Err(idx)
                    } else {
                        Ok(idx)
                    }
                });
                assert_eq!(err, Err(2));
                if workers == 1 {
                    let counts = visits
                        .iter()
                        .map(|count| count.load(Ordering::Relaxed))
                        .collect::<Vec<_>>();
                    assert_eq!(counts, vec![1, 1, 1, 0, 0, 0, 0, 0]);
                }
            }
        }
    }

    #[test]
    fn map_slice_preserves_input_order_for_empty_single_and_multi_item_slices() {
        assert!(map_slice::<i32, i32>(&[], |x| *x * 2).is_empty());
        assert_eq!(map_slice(&[7], |x| *x * 2), vec![14]);
        let items = [10, 20, 30, 40, 50, 60];
        assert_eq!(map_slice(&items, |x| *x + 1), vec![11, 21, 31, 41, 51, 61]);
    }

    #[test]
    fn available_workers_caps_to_job_count_and_zero() {
        assert_eq!(available_workers(0), 0);
        assert_eq!(available_workers(1), 1);
        let four = available_workers(4);
        assert!((1..=4).contains(&four));
        if cfg!(target_family = "wasm") {
            assert_eq!(four, 1);
        }
    }
}
