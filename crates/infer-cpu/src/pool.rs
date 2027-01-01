//! Safe, zero-dependency row-partitioned parallel execution for CPU matvecs.

use core::num::NonZeroUsize;

/// Minimum multiply-add work (`rows * cols`) before spawning worker threads.
const PARALLEL_WORK_THRESHOLD: usize = 32_768;
/// Minimum output rows required to split across threads.
const PARALLEL_MIN_ROWS: usize = 32;

/// Default worker thread count capped for memory-bandwidth-bound decode.
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1)
        .min(8)
}

/// Runs `f(start_row, out_chunk)` over disjoint contiguous slices of `out`.
///
/// Falls back to inline single-threaded execution for small matrices.
pub fn parallel_for_chunks<F>(out: &mut [f32], cols: usize, num_threads: usize, f: F)
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let rows = out.len();
    if num_threads <= 1
        || rows < PARALLEL_MIN_ROWS
        || rows.saturating_mul(cols) < PARALLEL_WORK_THRESHOLD
    {
        f(0, out);
        return;
    }

    let n_threads = num_threads.min(rows);
    let chunk_rows = rows.div_ceil(n_threads);
    let mut chunks = out.chunks_mut(chunk_rows);
    let Some(first) = chunks.next() else {
        return;
    };

    std::thread::scope(|scope| {
        let f_ref = &f;
        let mut start_row = first.len();
        for chunk in chunks {
            let chunk_start = start_row;
            start_row += chunk.len();
            scope.spawn(move || f_ref(chunk_start, chunk));
        }
        f_ref(0, first);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_chunks_matches_serial_indices() {
        let mut out = vec![0.0f32; 257];
        parallel_for_chunks(&mut out, 256, 4, |start, chunk| {
            for (i, slot) in chunk.iter_mut().enumerate() {
                *slot = (start + i) as f32;
            }
        });
        for (idx, &val) in out.iter().enumerate() {
            assert_eq!(val, idx as f32);
        }
    }
}
