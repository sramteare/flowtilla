//! The Basalt adapter (`docs/plan.md` §6, phase 2): the wire codec, the sampling keys, and the
//! engine binary's flag probes and argv.

pub mod argv;
pub mod backend;
pub mod metrics_agg;
pub mod pack;
pub mod probe;
pub mod render;
pub mod sampling;
pub mod served;
pub mod session;
pub mod suspend;
pub mod suspend_cuda;
pub mod vision;
pub mod wire;
pub mod wire_profile;
