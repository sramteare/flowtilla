//! Per-test process markers for the boot tests: the profile of a test's
//! engine child carries [`mark_pair`] in its `env`, so every process the
//! child execs inherits `FLOWTILLA_TEST_MARK=<test name>-<test pid>-<port>`,
//! and [`our_procs`] / [`our_socats`] find exactly those processes - argv AND
//! the exact environment entry must match. A port alone is never enough: the
//! fake's port is ephemeral, and another run's process may name the same
//! number, so a foreign process is never reported as this test's leak nor
//! signalled by its guards.
//!
//! The test name is the word after `--exact` in this process's arguments
//! (nextest runs one test per process as `<binary> --exact <name> ...`);
//! the pid makes the marker unique among live processes either way.
//!
//! Shared through `#[path = "support/proc_marker.rs"] mod proc_marker;`; it
//! carries no `unwrap`/`expect` of its own.

use std::fs;

/// The env var the marker travels in.
const MARK_VAR: &str = "FLOWTILLA_TEST_MARK";

/// The running test's name: the word after `--exact`, else `unnamed`.
fn test_name() -> String {
    let args: Vec<String> = std::env::args().collect();
    args.iter()
        .position(|arg| arg == "--exact")
        .and_then(|at| args.get(at + 1))
        .cloned()
        .unwrap_or_else(|| "unnamed".to_string())
}

/// This test's marker for `port`: `<test name>-<test pid>-<port>`.
fn test_mark(port: u16) -> String {
    format!("{}-{}-{port}", test_name(), std::process::id())
}

/// The profile `env` pair that hands the marker for `port` to the engine
/// child, as `[name, value]` (the shape a config's `"env"` list takes).
pub fn mark_pair(port: u16) -> [String; 2] {
    [MARK_VAR.to_string(), test_mark(port)]
}

/// Every live process whose argv satisfies `argv_pred` and whose environment
/// holds this test's exact marker for `port`. A process that ends mid-scan,
/// or whose files cannot be read, is skipped.
pub fn our_procs(port: u16, argv_pred: impl Fn(&[&[u8]]) -> bool) -> Vec<u32> {
    let entry = format!("{MARK_VAR}={}", test_mark(port)).into_bytes();
    let mut found = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return found;
    };
    for dir in entries.flatten() {
        let Ok(pid) = dir.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Ok(cmdline) = fs::read(format!("/proc/{pid}/cmdline")) else {
            continue;
        };
        let argv: Vec<&[u8]> = cmdline.split(|b| *b == 0).filter(|word| !word.is_empty()).collect();
        if !argv_pred(&argv) {
            continue;
        }
        let Ok(environ) = fs::read(format!("/proc/{pid}/environ")) else {
            continue;
        };
        if environ.split(|b| *b == 0).any(|word| word == entry.as_slice()) {
            found.push(pid);
        }
    }
    found
}

/// Every live `socat` (argv[0] ends in `socat`) carrying this test's marker
/// for `port`.
pub fn our_socats(port: u16) -> Vec<u32> {
    our_procs(port, |argv| argv.first().is_some_and(|word| word.ends_with(b"socat")))
}
