//! Reading the machine: cards, the NVML-to-CUDA index map, free VRAM, GPU
//! processes, available RAM, per-pid memory and pid liveness — a trait plus the
//! NVML/procfs implementations and a fake (`docs/plan.md` §3).

#![forbid(unsafe_code)]

pub mod card_stats;
pub mod fake;
pub mod hardware;
#[cfg(feature = "nvml")]
pub mod nvml;
#[cfg(feature = "nvml")]
mod nvml_read;
pub mod procfs;
