//! HTTP conformance harness (`docs/design.md` section 6): runs the scenarios in
//! `conformance/scenarios/*.json` against a server it spawns on a free port,
//! records normalized results, and compares two result directories. `run`
//! records one run, `record` stores the Python results as goldens, and
//! `compare` diffs two recorded result sets.
#![forbid(unsafe_code)]

pub mod compare;
mod live;
mod normalize;
pub mod runner;
mod scenario;
mod sse;
mod target;
