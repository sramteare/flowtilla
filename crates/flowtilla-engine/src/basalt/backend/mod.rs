//! Glue around the Basalt engine process: line routing for engine stdout.
//!
//! Owned by LA4. Kept as a directory so further backend pieces (process
//! supervision, stdin writer) can join without touching sibling modules.

mod cache_clear;
pub mod conv;
mod conv_read;
mod drop;
pub mod encode;
pub mod facts;
pub mod folders;
pub mod life;
pub mod lines;
mod not_understood;
pub mod owner;
mod owner_send;
pub mod reader;
pub mod ready;
mod session_map;
mod session_run;
mod session_run_bounds;
mod session_run_ctl;
mod session_run_enc;
mod session_run_forced;
mod session_run_live;
mod session_run_mark;
mod session_run_media;
mod session_run_passes;
mod session_run_side;
mod session_run_side_cmd;
mod session_run_steps;
mod session_run_steps_clock;
mod session_run_steps_settle;
mod session_run_teardown;
mod session_run_watch;
pub mod session_task;
mod session_wiring;
#[cfg(test)]
mod side_test;
pub mod sleep;
mod sleep_book;
mod sleep_claim;
mod sleep_end;
mod sleep_park;
pub mod start;
mod start_fail;
pub mod state;
mod trace_dump;
pub(crate) mod wire_tap;
