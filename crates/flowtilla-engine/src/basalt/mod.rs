//! The Basalt adapter (`docs/plan.md` §6, phase 2): the wire codec, the sampling keys, and the
//! engine binary's flag probes and argv.

pub mod argv;
pub mod backend;
pub mod metrics_agg;
pub mod probe;
pub mod sampling;
pub mod served;
pub mod session;
pub mod suspend;
pub mod wire;
