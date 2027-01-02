//! Persistent, zero-allocation work-stealing thread pool for CPU matvecs,
//! batched prefill, and multi-head GQA attention, with dynamic OS CPU topology detection.

use core::cell::UnsafeCell;
use core::fmt;
use core::num::NonZeroUsize;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

/// Minimum multiply-add work (`rows * cols * stride`) before waking workers for matvecs.
const PARALLEL_WORK_THRESHOLD: usize = 32_768;
/// Minimum work before waking workers for fine-grained tasks (like attention heads).
const FINE_WORK_THRESHOLD: usize = 65_536;
/// Minimum output rows required to split matvecs across threads.
const PARALLEL_MIN_ROWS: usize = 32;
/// Spin iterations before a worker parks on the condvar.
const WORKER_SPIN_ITERS: usize = 4_096;

/// Detected physical and logical CPU core layout for the current machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuTopology {
    /// Online physical cores available to the process (after container/quota caps).
    pub physical_cores: usize,
    /// Highest-efficiency-class (performance) physical cores, if reported by the OS.
    pub perf_cores: usize,
    /// Remaining lower-efficiency physical cores (0 on homogeneous CPUs).
    pub efficiency_cores: usize,
    /// Logical hardware threads reported by the OS.
    pub logical_cores: usize,
}

/// Default worker thread count adapted dynamically to the host CPU and quota limits.
pub fn default_threads() -> usize {
    detect_cpu_topology().physical_cores.max(1)
}

fn fallback_logical_cores() -> usize {
    thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1)
}

/// Queries physical core counts (and P/E split where available) using OS APIs only.
#[cfg(target_os = "windows")]
#[allow(unsafe_code)]
pub fn detect_cpu_topology() -> CpuTopology {
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship_type: u32,
            buffer: *mut u8,
            returned_length: *mut u32,
        ) -> i32;
        fn GetLastError() -> u32;
    }

    let logical = fallback_logical_cores();
    let query_classes = || -> Option<Vec<u8>> {
        let mut len: u32 = 0;
        // SAFETY: Null buffer with `len = 0` queries the required byte size.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                core::ptr::null_mut(),
                &mut len,
            )
        };
        if ok != 0 || len == 0 {
            return None;
        }
        // SAFETY: `GetLastError` reads the calling thread's last Win32 error code.
        if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER {
            return None;
        }

        // Back buffer with `u64` to guarantee 8-byte alignment across records.
        let words = (len as usize).div_ceil(8);
        let mut buf = vec![0u64; words];
        let mut returned_len = u32::try_from(buf.len() * 8).ok()?;
        // SAFETY: `buf` is 8-byte aligned and writable for `returned_len` bytes.
        let ok = unsafe {
            GetLogicalProcessorInformationEx(
                RELATION_PROCESSOR_CORE,
                buf.as_mut_ptr().cast::<u8>(),
                &mut returned_len,
            )
        };
        if ok == 0 {
            return None;
        }

        let total = (returned_len as usize).min(buf.len() * 8);
        // SAFETY: `buf` is initialized and valid to inspect as raw bytes.
        let bytes = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), total) };

        let mut offset = 0usize;
        let mut classes = Vec::new();
        while offset + 8 <= bytes.len() {
            let relationship = u32::from_le_bytes([
                bytes[offset],
                bytes[offset + 1],
                bytes[offset + 2],
                bytes[offset + 3],
            ]);
            let size = u32::from_le_bytes([
                bytes[offset + 4],
                bytes[offset + 5],
                bytes[offset + 6],
                bytes[offset + 7],
            ]) as usize;
            if size < 8 || offset.saturating_add(size) > bytes.len() {
                break;
            }
            if relationship == RELATION_PROCESSOR_CORE && size >= 10 {
                // Byte 8 = Flags, byte 9 = EfficiencyClass (higher = faster core).
                classes.push(bytes[offset + 9]);
            }
            offset += size;
        }
        (!classes.is_empty()).then_some(classes)
    };

    if let Some(classes) = query_classes() {
        let physical = classes.len();
        let max_eff = classes.iter().copied().max().unwrap_or(0);
        let perf = classes.iter().filter(|&&c| c == max_eff).count();
        let eff = physical - perf;
        CpuTopology {
            physical_cores: physical,
            perf_cores: perf,
            efficiency_cores: eff,
            logical_cores: logical.max(physical),
        }
    } else {
        CpuTopology {
            physical_cores: logical,
            perf_cores: logical,
            efficiency_cores: 0,
            logical_cores: logical,
        }
    }
}

/// Queries online physical cores from sysfs and respects Linux cgroup v2 `cpu.max` quotas.
#[cfg(target_os = "linux")]
pub fn detect_cpu_topology() -> CpuTopology {
    use std::collections::HashSet;
    use std::fs;
    use std::path::{Path, PathBuf};

    let parse_cpu_list = |s: &str| -> Vec<usize> {
        let mut ids = Vec::new();
        for part in s.trim().split(',') {
            let part = part.trim();
            if part.is_empty() {
                continue;
            }
            if let Some((a, b)) = part.split_once('-') {
                if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>())
                    && start <= end
                    && end - start < 4096
                {
                    ids.extend(start..=end);
                }
            } else if let Ok(id) = part.parse::<usize>() {
                ids.push(id);
            }
        }
        ids
    };

    let cgroup_quota = (|| -> Option<usize> {
        let cg = fs::read_to_string("/proc/self/cgroup").ok()?;
        let rel = cg.lines().find_map(|l| l.strip_prefix("0::"))?.trim();
        let mut dir = PathBuf::from("/sys/fs/cgroup");
        for comp in rel.trim_start_matches('/').split('/') {
            if !comp.is_empty() {
                dir.push(comp);
            }
        }
        let mut min_cores: Option<usize> = None;
        loop {
            if let Ok(content) = fs::read_to_string(dir.join("cpu.max")) {
                let mut parts = content.split_whitespace();
                if let (Some(max_s), Some(period_s)) = (parts.next(), parts.next())
                    && max_s != "max"
                    && let (Ok(quota), Ok(period)) = (max_s.parse::<u64>(), period_s.parse::<u64>())
                    && period > 0
                {
                    let cores = usize::try_from((quota / period).max(1)).unwrap_or(usize::MAX);
                    min_cores = Some(min_cores.map_or(cores, |m| m.min(cores)));
                }
            }
            if dir == Path::new("/sys/fs/cgroup") || !dir.pop() {
                break;
            }
        }
        min_cores
    })();

    let logical = fallback_logical_cores();
    let online_physical = fs::read_to_string("/sys/devices/system/cpu/online")
        .ok()
        .map(|raw| {
            let mut unique_cores = HashSet::new();
            for id in parse_cpu_list(&raw) {
                let base = format!("/sys/devices/system/cpu/cpu{id}/topology");
                let siblings = fs::read_to_string(format!("{base}/core_cpus_list"))
                    .or_else(|_| fs::read_to_string(format!("{base}/thread_siblings_list")));
                if let Ok(sig) = siblings {
                    unique_cores.insert(sig.trim().to_owned());
                }
            }
            unique_cores.len()
        })
        .filter(|&n| n > 0);

    let mut usable = online_physical.unwrap_or(logical).min(logical);
    if let Some(quota) = cgroup_quota {
        usable = usable.min(quota);
    }
    let usable = usable.max(1);

    CpuTopology {
        physical_cores: usable,
        perf_cores: usable,
        efficiency_cores: 0,
        logical_cores: logical.max(usable),
    }
}

/// Queries physical and performance-core counts via `sysctlbyname` on macOS.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub fn detect_cpu_topology() -> CpuTopology {
    use core::ffi::{CStr, c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    let query = |name: &CStr| -> Option<usize> {
        let mut val: c_int = 0;
        let mut size = core::mem::size_of::<c_int>();
        // SAFETY: `name` is NUL-terminated; `val` is writable for `size` bytes.
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&raw mut val).cast::<c_void>(),
                &mut size,
                core::ptr::null_mut(),
                0,
            )
        };
        (rc == 0 && val > 0).then_some(val as usize)
    };

    let logical = query(c"hw.logicalcpu").unwrap_or_else(fallback_logical_cores);
    let physical = query(c"hw.physicalcpu").unwrap_or(logical).max(1);
    let perf = query(c"hw.perflevel0.physicalcpu")
        .unwrap_or(physical)
        .min(physical);
    CpuTopology {
        physical_cores: physical,
        perf_cores: perf,
        efficiency_cores: physical.saturating_sub(perf),
        logical_cores: logical.max(physical),
    }
}

/// Portable fallback for other operating systems.
#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
pub fn detect_cpu_topology() -> CpuTopology {
    let logical = fallback_logical_cores().max(1);
    CpuTopology {
        physical_cores: logical,
        perf_cores: logical,
        efficiency_cores: 0,
        logical_cores: logical,
    }
}

#[derive(Clone, Copy)]
struct Job {
    call: unsafe fn(*const (), usize, *mut f32, usize, usize),
    closure: *const (),
    out_ptr: *mut f32,
    total_rows: usize,
    stride: usize,
    tile_rows: usize,
}

fn noop_call(_: *const (), _: usize, _: *mut f32, _: usize, _: usize) {}

impl Job {
    const EMPTY: Self = Self {
        call: noop_call,
        closure: core::ptr::null(),
        out_ptr: core::ptr::null_mut(),
        total_rows: 0,
        stride: 1,
        tile_rows: 1,
    };
}

struct SyncJob(UnsafeCell<Job>);

#[allow(unsafe_code)]
// SAFETY: `SyncJob` is written solely by the main thread before bumping `generation`
// (SeqCst) and read solely by workers after observing the new `generation` and before
// incrementing `done_workers` (Release), while the main thread waits for all workers
// to finish before returning.
unsafe impl Sync for SyncJob {}

#[allow(unsafe_code)]
// SAFETY: `Arc<PoolShared>` transfers ownership of `SyncJob` across threads under
// the synchronization protocol documented on `Sync`.
unsafe impl Send for SyncJob {}

struct PoolShared {
    generation: AtomicUsize,
    shutdown: AtomicBool,
    next_row: AtomicUsize,
    done_workers: AtomicUsize,
    sleeping_workers: AtomicUsize,
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
    job: SyncJob,
}

struct WorkerDoneGuard<'a>(&'a AtomicUsize);

impl Drop for WorkerDoneGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

struct MainWaitGuard<'a> {
    done: &'a AtomicUsize,
    expected: usize,
}

impl Drop for MainWaitGuard<'_> {
    fn drop(&mut self) {
        while self.done.load(Ordering::Acquire) < self.expected {
            core::hint::spin_loop();
        }
    }
}

/// Persistent worker pool executing row-partitioned closures with zero per-call allocation.
pub struct ThreadPool {
    num_threads: usize,
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("num_threads", &self.num_threads)
            .field("workers", &self.workers.len())
            .finish()
    }
}

impl ThreadPool {
    /// Creates a pool with `num_threads` total threads (1 main + `num_threads - 1` workers).
    pub fn new(num_threads: usize) -> Self {
        let num_threads = num_threads.max(1);
        let shared = Arc::new(PoolShared {
            generation: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            next_row: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
            job: SyncJob(UnsafeCell::new(Job::EMPTY)),
        });

        let mut workers = Vec::with_capacity(num_threads - 1);
        for idx in 1..num_threads {
            let shared_clone = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("ruslan-cpu-{idx}"))
                .spawn(move || worker_loop(&shared_clone))
                .expect("failed to spawn RUSLAN worker thread");
            workers.push(handle);
        }

        Self {
            num_threads,
            shared,
            workers,
        }
    }

    pub const fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Runs `f(start_row, out_chunk)` over disjoint contiguous slices of `out` (`stride = 1`).
    pub fn parallel_for_chunks<F>(&mut self, out: &mut [f32], cols: usize, f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        self.parallel_for_strided(out, 1, cols, f);
    }

    /// Runs `f(start_row, out_chunk)` over disjoint row blocks where each row has `stride` `f32`s.
    pub fn parallel_for_strided<F>(&mut self, out: &mut [f32], stride: usize, cols: usize, f: F)
    where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        assert!(
            stride > 0 && out.len().is_multiple_of(stride),
            "out length ({}) must be a multiple of non-zero stride ({stride})",
            out.len()
        );
        let rows = out.len() / stride;
        let work = rows.saturating_mul(cols).saturating_mul(stride);
        if self.workers.is_empty() || rows < PARALLEL_MIN_ROWS || work < PARALLEL_WORK_THRESHOLD {
            f(0, out);
            return;
        }

        let target_tiles = self.num_threads * 4;
        let tile_rows = rows.div_ceil(target_tiles).clamp(16, 128);
        self.dispatch_strided(out, stride, rows, tile_rows, f);
    }

    /// Runs `f(start_item, out_chunk)` over disjoint item blocks of width `stride`
    /// with fine-grained tiles (`1..=4` items), suited for multi-head GQA attention.
    pub fn parallel_for_fine<F>(
        &mut self,
        out: &mut [f32],
        stride: usize,
        work_per_item: usize,
        f: F,
    ) where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        assert!(
            stride > 0 && out.len().is_multiple_of(stride),
            "out length ({}) must be a multiple of non-zero stride ({stride})",
            out.len()
        );
        let items = out.len() / stride;
        let total_work = items.saturating_mul(work_per_item);
        if self.workers.is_empty() || items <= 1 || total_work < FINE_WORK_THRESHOLD {
            f(0, out);
            return;
        }

        let target_tiles = self.num_threads * 4;
        let tile_rows = items.div_ceil(target_tiles).clamp(1, 4);
        self.dispatch_strided(out, stride, items, tile_rows, f);
    }

    #[allow(unsafe_code)]
    fn dispatch_strided<F>(
        &mut self,
        out: &mut [f32],
        stride: usize,
        rows: usize,
        tile_rows: usize,
        f: F,
    ) where
        F: Fn(usize, &mut [f32]) + Sync,
    {
        unsafe fn trampoline<F: Fn(usize, &mut [f32]) + Sync>(
            closure: *const (),
            start_row: usize,
            out_ptr: *mut f32,
            row_len: usize,
            stride: usize,
        ) {
            // SAFETY: `closure` points to a live `F` on the caller stack for the
            // duration of the dispatch, and `[start_row..start_row + row_len)` was
            // exclusively claimed via `next_row.fetch_add`.
            let f_ref = unsafe { &*closure.cast::<F>() };
            let chunk = unsafe {
                core::slice::from_raw_parts_mut(out_ptr.add(start_row * stride), row_len * stride)
            };
            f_ref(start_row, chunk);
        }

        let job = Job {
            call: trampoline::<F>,
            closure: (&raw const f).cast::<()>(),
            out_ptr: out.as_mut_ptr(),
            total_rows: rows,
            stride,
            tile_rows,
        };

        // SAFETY: `&mut self` ensures no other dispatch is running and all workers
        // completed the previous generation before the prior call returned.
        unsafe {
            *self.shared.job.0.get() = job;
        }
        self.shared.next_row.store(0, Ordering::Relaxed);
        self.shared.done_workers.store(0, Ordering::Relaxed);

        let next_gen = self
            .shared
            .generation
            .load(Ordering::Relaxed)
            .wrapping_add(1);
        self.shared.generation.store(next_gen, Ordering::SeqCst);
        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.shared.wake_cv.notify_all();
        }

        let _wait = MainWaitGuard {
            done: &self.shared.done_workers,
            expected: self.workers.len(),
        };
        run_tiles(&self.shared, job);
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self
                .shared
                .wake_mu
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            self.shared.wake_cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[allow(unsafe_code)]
fn worker_loop(shared: &PoolShared) {
    let mut seen_gen = 0usize;
    loop {
        let mut cur_gen = shared.generation.load(Ordering::Acquire);
        if cur_gen == seen_gen {
            for _ in 0..WORKER_SPIN_ITERS {
                if shared.shutdown.load(Ordering::Relaxed) {
                    return;
                }
                cur_gen = shared.generation.load(Ordering::Acquire);
                if cur_gen != seen_gen {
                    break;
                }
                core::hint::spin_loop();
            }
        }

        if cur_gen == seen_gen {
            shared.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            let mut guard = shared
                .wake_mu
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            loop {
                if shared.shutdown.load(Ordering::SeqCst) {
                    drop(guard);
                    shared.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
                    return;
                }
                cur_gen = shared.generation.load(Ordering::SeqCst);
                if cur_gen != seen_gen {
                    break;
                }
                guard = shared
                    .wake_cv
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            drop(guard);
            shared.sleeping_workers.fetch_sub(1, Ordering::Relaxed);
        }

        if shared.shutdown.load(Ordering::Acquire) {
            return;
        }

        seen_gen = cur_gen;
        let _done = WorkerDoneGuard(&shared.done_workers);
        // SAFETY: `generation` Acquire synchronizes with the main thread's SeqCst
        // store after writing `job`, and `MainWaitGuard` keeps `job` valid until
        // `_done` increments `done_workers`.
        let job = unsafe { *shared.job.0.get() };
        run_tiles(shared, job);
    }
}

#[allow(unsafe_code)]
fn run_tiles(shared: &PoolShared, job: Job) {
    loop {
        let start = shared.next_row.fetch_add(job.tile_rows, Ordering::Relaxed);
        if start >= job.total_rows {
            break;
        }
        let len = (job.total_rows - start).min(job.tile_rows);
        // SAFETY: Each `fetch_add` yields a strictly disjoint `[start..start + len)`
        // interval within `0..job.total_rows`.
        unsafe {
            (job.call)(job.closure, start, job.out_ptr, len, job.stride);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_topology_is_sane() {
        let topo = detect_cpu_topology();
        assert!(topo.physical_cores >= 1);
        assert!(topo.perf_cores >= 1);
        assert_eq!(topo.perf_cores + topo.efficiency_cores, topo.physical_cores);
        assert!(topo.physical_cores <= topo.logical_cores);
    }

    #[test]
    fn persistent_pool_matches_serial_indices_across_dispatches() {
        let mut pool = ThreadPool::new(4);
        let mut out = vec![0.0f32; 513];
        for round in 1..=5 {
            pool.parallel_for_chunks(&mut out, 256, |start, chunk| {
                for (i, slot) in chunk.iter_mut().enumerate() {
                    *slot = ((start + i) * round) as f32;
                }
            });
            for (idx, &val) in out.iter().enumerate() {
                assert_eq!(val, (idx * round) as f32);
            }
        }
    }

    #[test]
    fn strided_pool_partitions_whole_rows() {
        let mut pool = ThreadPool::new(4);
        let rows = 130usize;
        let stride = 7usize;
        let mut out = vec![0.0f32; rows * stride];
        pool.parallel_for_strided(&mut out, stride, 256, |start_row, chunk| {
            for (local_r, row_slice) in chunk.chunks_exact_mut(stride).enumerate() {
                let r = start_row + local_r;
                for (b, slot) in row_slice.iter_mut().enumerate() {
                    *slot = (r * 10 + b) as f32;
                }
            }
        });
        for r in 0..rows {
            for b in 0..stride {
                assert_eq!(out[r * stride + b], (r * 10 + b) as f32);
            }
        }
    }

    #[test]
    fn fine_pool_handles_small_head_counts() {
        let mut pool = ThreadPool::new(4);
        let heads = 14usize;
        let head_dim = 64usize;
        let mut out = vec![0.0f32; heads * head_dim];
        pool.parallel_for_fine(&mut out, head_dim, 32_768, |start_h, chunk| {
            for (local_h, slice) in chunk.chunks_exact_mut(head_dim).enumerate() {
                let h = start_h + local_h;
                for (d, slot) in slice.iter_mut().enumerate() {
                    *slot = (h * 100 + d) as f32;
                }
            }
        });
        for h in 0..heads {
            for d in 0..head_dim {
                assert_eq!(out[h * head_dim + d], (h * 100 + d) as f32);
            }
        }
    }
}
