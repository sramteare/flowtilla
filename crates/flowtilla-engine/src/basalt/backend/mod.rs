//! Glue around the Basalt engine process: line routing for engine stdout.
//!
//! Owned by LA4. Kept as a directory so further backend pieces (process
//! supervision, stdin writer) can join without touching sibling modules.

pub mod life;
pub mod lines;
pub mod owner;
pub mod reader;
pub mod ready;
pub mod start;
pub mod state;
