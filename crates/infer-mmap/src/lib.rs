//! Minimal, zero-dependency read-only memory mapping for Windows, Linux, macOS, and iOS.
//!
//! Isolates all OS FFI outside `infer-core` so the core parser and graph remain
//! `#![forbid(unsafe_code)]`.

use std::fs::File;
use std::io;
use std::ops::Deref;
use std::path::Path;

/// Read-only memory-mapped view of a file.
///
/// Once created, the mapping remains valid even if the originating [`File`] is
/// dropped. Zero-length files create no OS mapping and deref to an empty slice.
pub struct Mmap {
    inner: Option<sys::Mapping>,
    ptr: *const u8,
    len: usize,
}

#[allow(unsafe_code)]
// SAFETY: A read-only mapping (`PROT_READ`/`MAP_PRIVATE` or `PAGE_READONLY`/`FILE_MAP_READ`)
// can be shared across threads as long as the caller upholds the constructor's contract
// that the backing file is not concurrently mutated or truncated.
unsafe impl Send for Mmap {}
#[allow(unsafe_code)]
// SAFETY: Same immutability guarantee as `Send`; `&self` only hands out `&[u8]`.
unsafe impl Sync for Mmap {}

impl Mmap {
    /// Opens `path` read-only and maps its entire contents into memory.
    ///
    /// # Safety
    /// The underlying file must not be modified, replaced in place, or truncated
    /// by this process or another process while the returned [`Mmap`] is alive.
    #[allow(unsafe_code)]
    pub unsafe fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Caller upholds the file immutability contract for the lifetime of `Mmap`.
        unsafe { Self::map_file(&file) }
    }

    /// Maps the entire contents of an already-opened read-only [`File`].
    ///
    /// # Safety
    /// The underlying file must not be modified, replaced in place, or truncated
    /// by this process or another process while the returned [`Mmap`] is alive.
    #[allow(unsafe_code)]
    pub unsafe fn map_file(file: &File) -> io::Result<Self> {
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Ok(Self {
                inner: None,
                ptr: core::ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
            });
        }

        let len = usize::try_from(file_len).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "file exceeds address space")
        })?;

        // SAFETY: `len > 0` and caller guarantees backing file immutability.
        let mapping = unsafe { sys::Mapping::new(file, len)? };
        let ptr = mapping.as_ptr();
        Ok(Self {
            inner: Some(mapping),
            ptr,
            len,
        })
    }

    /// Returns the mapped file contents as a byte slice.
    #[allow(unsafe_code)]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: When `self.len == 0`, `self.ptr` is non-null and aligned (dangling).
        // When `self.len > 0`, `self.inner` keeps a valid read-only mapping of `self.len`
        // bytes alive for at least `&self`.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// Returns the length of the mapping in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the mapping covers zero bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for Mmap {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

impl AsRef<[u8]> for Mmap {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl Drop for Mmap {
    fn drop(&mut self) {
        // Explicitly release the OS mapping when `inner` drops.
        let _ = self.inner.take();
    }
}

#[cfg(unix)]
#[allow(unsafe_code)]
mod sys {
    use core::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    const PROT_READ: i32 = 0x01;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_FAILED: *mut c_void = (-1isize) as *mut c_void;

    #[cfg(not(target_pointer_width = "64"))]
    compile_error!("infer-mmap Unix backend currently targets 64-bit platforms");

    extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    pub struct Mapping {
        ptr: *mut c_void,
        len: usize,
    }

    impl Mapping {
        pub unsafe fn new(file: &File, len: usize) -> io::Result<Self> {
            // SAFETY: Valid open fd, `len > 0`, null address hint, read-only private view.
            let ptr = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == MAP_FAILED || ptr.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { ptr, len })
        }

        pub fn as_ptr(&self) -> *const u8 {
            self.ptr.cast::<u8>()
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.len` come from a successful `mmap` call.
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
mod sys {
    use core::ffi::c_void;
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileMappingW(
            h_file: *mut c_void,
            lp_file_mapping_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            h_file_mapping_object: *mut c_void,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    pub struct Mapping {
        handle: *mut c_void,
        ptr: *mut c_void,
    }

    impl Mapping {
        pub unsafe fn new(file: &File, len: usize) -> io::Result<Self> {
            // SAFETY: `file` holds a valid handle to a non-empty file; `0, 0` maps full length.
            let handle = unsafe {
                CreateFileMappingW(
                    file.as_raw_handle(),
                    core::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    core::ptr::null(),
                )
            };
            if handle.is_null() {
                return Err(io::Error::last_os_error());
            }

            // SAFETY: `handle` is non-null and valid; `len` matches the file size.
            let ptr = unsafe { MapViewOfFile(handle, FILE_MAP_READ, 0, 0, len) };
            if ptr.is_null() {
                let err = io::Error::last_os_error();
                // SAFETY: `handle` is owned by this function and failed before returning `Self`.
                unsafe {
                    let _ = CloseHandle(handle);
                }
                return Err(err);
            }

            Ok(Self { handle, ptr })
        }

        pub fn as_ptr(&self) -> *const u8 {
            self.ptr.cast::<u8>()
        }
    }

    impl Drop for Mapping {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.handle` come from successful Win32 calls.
            unsafe {
                let _ = UnmapViewOfFile(self.ptr);
                let _ = CloseHandle(self.handle);
            }
        }
    }
}

#[cfg(not(any(unix, windows)))]
mod sys {
    use std::fs::File;
    use std::io;

    pub struct Mapping;

    impl Mapping {
        pub unsafe fn new(_file: &File, _len: usize) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "memory mapping is not supported on this target",
            ))
        }

        pub fn as_ptr(&self) -> *const u8 {
            core::ptr::NonNull::<u8>::dangling().as_ptr()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("ruslan-mmap-{}-{name}", std::process::id()))
    }

    #[test]
    #[allow(unsafe_code)]
    fn maps_and_reads_file_contents() {
        let path = temp_path("basic.bin");
        let payload = b"GGUF\x03\x00\x00\x00ruslan-mmap-test";
        fs::write(&path, payload).expect("write temp file");

        // SAFETY: Test owns this unique temp file and does not modify it while mapped.
        let mmap = unsafe { Mmap::open(&path) }.expect("mmap open");
        assert_eq!(mmap.len(), payload.len());
        assert!(!mmap.is_empty());
        assert_eq!(mmap.as_bytes(), payload);
        assert_eq!(&*mmap, payload);

        // Drop mapping before deleting (required on Windows to avoid sharing violations).
        drop(mmap);
        let _ = fs::remove_file(&path);
    }

    #[test]
    #[allow(unsafe_code)]
    fn handles_empty_file_without_os_call() {
        let path = temp_path("empty.bin");
        fs::write(&path, b"").expect("write empty file");

        // SAFETY: Test owns this unique temp file and does not modify it while mapped.
        let mmap = unsafe { Mmap::open(&path) }.expect("mmap empty");
        assert_eq!(mmap.len(), 0);
        assert!(mmap.is_empty());
        assert!(mmap.as_bytes().is_empty());

        drop(mmap);
        let _ = fs::remove_file(&path);
    }

    #[test]
    #[allow(unsafe_code)]
    fn mapping_stays_valid_after_file_dropped() {
        let path = temp_path("drop-file.bin");
        let payload = b"persists-after-file-close";
        fs::write(&path, payload).expect("write temp file");

        let file = File::open(&path).expect("open temp file");
        // SAFETY: Test owns this unique temp file and does not modify it while mapped.
        let mmap = unsafe { Mmap::map_file(&file) }.expect("map_file");
        drop(file);

        assert_eq!(mmap.as_bytes(), payload);

        drop(mmap);
        let _ = fs::remove_file(&path);
    }

    #[test]
    #[allow(unsafe_code)]
    fn fails_on_missing_file() {
        let path = temp_path("does-not-exist.bin");
        let _ = fs::remove_file(&path);

        // SAFETY: Path does not exist; no mapping is created.
        let err = unsafe { Mmap::open(&path) }.err().expect("expected error");
        assert_eq!(err.kind(), io::ErrorKind::NotFound);
    }
}
