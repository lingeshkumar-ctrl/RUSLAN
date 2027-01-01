//! Zero-dependency core types, safe GGUF loader, and backend trait.

#![forbid(unsafe_code)]
pub mod arena;
pub mod config;
pub mod gguf;
pub mod tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cpu,
    Vulkan,
    Cuda,
    Metal,
}

#[derive(Debug, PartialEq, Eq)]
pub enum InferError {
    InvalidFormat(String),
    ArithmeticOverflow,
    OutOfMemory,
    BackendUnavailable(BackendKind),
}

pub trait ComputeBackend {
    fn kind(&self) -> BackendKind;
    fn device_name(&self) -> &str;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyBackend;

    impl ComputeBackend for DummyBackend {
        fn kind(&self) -> BackendKind {
            BackendKind::Cpu
        }

        fn device_name(&self) -> &str {
            "reference-cpu"
        }
    }

    #[test]
    fn backend_reports_kind() {
        let backend = DummyBackend;
        assert_eq!(backend.kind(), BackendKind::Cpu);
        assert_eq!(backend.device_name(), "reference-cpu");
    }
}
