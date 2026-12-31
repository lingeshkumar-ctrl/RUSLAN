//! Safe, zero-allocation bump arena for activation buffers and scratchpads.
//!
//! Pre-allocates a single contiguous `Vec<T>` up front with `try_reserve_exact`
//! so out-of-memory conditions return `InferError::OutOfMemory`. During inference,
//! `ArenaFrame` hands out multiple disjoint `&mut [T]` slices simultaneously by
//! splitting its remaining slice—no `unsafe`, no per-token heap allocations, and
//! deterministic stride alignment between buffers.

use crate::InferError;

/// Default stride alignment for `f32` activation buffers (16 * 4 = 64 bytes).
pub const DEFAULT_F32_ALIGN: usize = 16;
/// Default stride alignment for raw byte scratchpads (64 bytes).
pub const DEFAULT_BYTE_ALIGN: usize = 64;

/// Pre-allocated contiguous storage backing one or more inference frames.
#[derive(Debug)]
pub struct Arena<T> {
    data: Vec<T>,
    align: usize,
}

impl<T: Clone + Default> Arena<T> {
    /// Allocates an arena holding `capacity` elements with power-of-two `align`
    /// element stride between allocations inside a frame.
    pub fn new(capacity: usize, align: usize) -> Result<Self, InferError> {
        if !align.is_power_of_two() {
            return Err(InferError::InvalidFormat(format!(
                "arena alignment ({align}) must be a non-zero power of two"
            )));
        }
        let mut data = Vec::new();
        data.try_reserve_exact(capacity)
            .map_err(|_| InferError::OutOfMemory)?;
        data.resize(capacity, T::default());
        Ok(Self { data, align })
    }

    /// Total number of `T` elements held by the arena.
    pub fn capacity(&self) -> usize {
        self.data.len()
    }

    /// Element-stride alignment enforced between frame allocations.
    pub fn align(&self) -> usize {
        self.align
    }

    /// Read-only view of the backing storage (useful for diagnostics and tests).
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// Starts a fresh frame at offset 0. All allocations made from the frame are
    /// reclaimed in O(1) when the frame is dropped.
    pub fn frame(&mut self) -> ArenaFrame<'_, T> {
        ArenaFrame {
            buf: &mut self.data[..],
            cursor: 0,
            align: self.align,
        }
    }
}

/// Scoped bump allocator borrowing a region of an [`Arena`].
///
/// Multiple returned `&'a mut [T]` slices can coexist simultaneously because each
/// allocation splits the remaining unallocated tail away from `self.buf`.
#[derive(Debug)]
pub struct ArenaFrame<'a, T> {
    buf: &'a mut [T],
    cursor: usize,
    align: usize,
}

impl<'a, T> ArenaFrame<'a, T> {
    /// Elements consumed from the start of the backing arena, including alignment padding.
    pub fn used(&self) -> usize {
        self.cursor
    }

    /// Elements still available in this frame.
    pub fn remaining(&self) -> usize {
        self.buf.len()
    }

    /// Total capacity of the backing arena reachable through this frame.
    pub fn capacity(&self) -> usize {
        self.cursor + self.buf.len()
    }

    /// Allocates an aligned slice of `len` elements without clearing prior contents.
    ///
    /// Prefer this when the caller will overwrite every element (e.g., matrix outputs).
    /// On error, the frame cursor and remaining buffer are left unchanged.
    pub fn alloc(&mut self, len: usize) -> Result<&'a mut [T], InferError> {
        let start = aligned_offset(self.cursor, self.align)?;
        let pad = start - self.cursor;
        let needed = pad.checked_add(len).ok_or(InferError::ArithmeticOverflow)?;
        if needed > self.buf.len() {
            return Err(InferError::OutOfMemory);
        }
        let end = start
            .checked_add(len)
            .ok_or(InferError::ArithmeticOverflow)?;

        // Move `self.buf` out so the returned slice carries lifetime `'a` instead
        // of borrowing `&mut self`.
        let full = core::mem::take(&mut self.buf);
        let (_padding, after_pad) = full.split_at_mut(pad);
        let (slice, rest) = after_pad.split_at_mut(len);
        self.buf = rest;
        self.cursor = end;
        Ok(slice)
    }

    /// Opens a nested scratch frame over the remaining tail.
    ///
    /// Allocations made inside the subframe are reclaimed automatically as soon
    /// as it drops, leaving outer slices valid and untouched.
    pub fn subframe(&mut self) -> ArenaFrame<'_, T> {
        ArenaFrame {
            buf: self.buf,
            cursor: self.cursor,
            align: self.align,
        }
    }
}

impl<'a, T: Clone + Default> ArenaFrame<'a, T> {
    /// Allocates an aligned slice of `len` elements filled with `T::default()`.
    ///
    /// Use this for accumulators or buffers that must start clean across token steps.
    pub fn alloc_zeroed(&mut self, len: usize) -> Result<&'a mut [T], InferError> {
        let slice = self.alloc(len)?;
        slice.fill(T::default());
        Ok(slice)
    }
}

fn aligned_offset(cursor: usize, align: usize) -> Result<usize, InferError> {
    debug_assert!(align > 0);
    let rem = cursor % align;
    if rem == 0 {
        Ok(cursor)
    } else {
        cursor
            .checked_add(align - rem)
            .ok_or(InferError::ArithmeticOverflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_invalid_alignment() {
        assert!(matches!(
            Arena::<f32>::new(64, 0),
            Err(InferError::InvalidFormat(_))
        ));
        assert!(matches!(
            Arena::<f32>::new(64, 12),
            Err(InferError::InvalidFormat(_))
        ));
    }

    #[test]
    fn allocates_disjoint_aligned_slices_simultaneously() {
        let mut arena = Arena::<f32>::new(64, DEFAULT_F32_ALIGN).expect("arena init");
        let mut frame = arena.frame();

        let a = frame.alloc(3).expect("alloc a");
        assert_eq!(frame.used(), 3);

        // Next allocation starts at offset 16 (next multiple of 16 after 3).
        let b = frame.alloc(5).expect("alloc b");
        assert_eq!(frame.used(), 21);

        // Next allocation starts at offset 32 (next multiple of 16 after 21).
        let c = frame.alloc(4).expect("alloc c");
        assert_eq!(frame.used(), 36);

        // All three mutable slices coexist simultaneously without overlapping.
        a.fill(1.0);
        b.fill(2.0);
        c.fill(3.0);

        assert!(a.iter().all(|&v| v == 1.0));
        assert!(b.iter().all(|&v| v == 2.0));
        assert!(c.iter().all(|&v| v == 3.0));
        assert_eq!(frame.remaining(), 28);
        assert_eq!(frame.capacity(), 64);
    }

    #[test]
    fn oom_leaves_frame_unchanged() {
        let mut arena = Arena::<f32>::new(32, DEFAULT_F32_ALIGN).expect("arena init");
        let mut frame = arena.frame();

        let first = frame.alloc(4).expect("alloc first");
        first.fill(7.0);
        let used_before = frame.used();
        let rem_before = frame.remaining();

        assert!(matches!(frame.alloc(32), Err(InferError::OutOfMemory)));
        assert_eq!(frame.used(), used_before);
        assert_eq!(frame.remaining(), rem_before);

        // Smaller allocation still succeeds after the failed one.
        let second = frame.alloc(8).expect("alloc second");
        assert_eq!(second.len(), 8);
        assert_eq!(frame.used(), 24);
    }

    #[test]
    fn subframe_reclaims_scratch_and_alloc_zeroed_clears() {
        let mut arena = Arena::<f32>::new(64, DEFAULT_F32_ALIGN).expect("arena init");
        let mut frame = arena.frame();

        let outer = frame.alloc(2).expect("alloc outer");
        outer.fill(9.0);
        let outer_used = frame.used();

        {
            let mut sub = frame.subframe();
            let tmp = sub.alloc(16).expect("alloc tmp");
            tmp.fill(42.0);
            assert_eq!(sub.used(), 32);
        }

        // Subframe dropped: cursor returns cleanly to outer_used.
        assert_eq!(frame.used(), outer_used);

        // Re-allocating with alloc_zeroed clears stale bytes from the subframe.
        let clean = frame.alloc_zeroed(16).expect("alloc clean");
        assert!(clean.iter().all(|&v| v == 0.0));
        assert!(outer.iter().all(|&v| v == 9.0));
    }

    #[test]
    fn frame_drop_resets_arena_for_next_token() {
        let mut arena = Arena::<u8>::new(128, DEFAULT_BYTE_ALIGN).expect("byte arena");

        for step in 0..5u8 {
            let mut frame = arena.frame();
            let buf = frame.alloc(64).expect("step alloc");
            buf.fill(step);
            assert_eq!(frame.used(), 64);
        }

        assert_eq!(arena.as_slice()[0], 4);
        assert_eq!(arena.frame().used(), 0);
        assert_eq!(arena.frame().remaining(), 128);
    }
}
