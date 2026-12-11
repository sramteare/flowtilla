//! Record-then-signal guards: discover while the target is alive, signal
//! later only what still matches the record.

use std::fs;
use std::process::Command;

use flowtilla_hw::procfs::parse_stat_start_time_ticks;

/// A pid and its `/proc/<pid>/stat` start time (field 22): the pair names one
/// incarnation of the pid, so a later signal can prove the pid was not reused.
pub struct Recorded {
    pub pid: u32,
    pub start: u64,
}

/// Record `pid`'s current start time while it is alive: `None` when the pid
/// has no readable `/proc/<pid>/stat`.
pub fn record(pid: u32) -> Option<Recorded> {
    let raw = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let start = parse_stat_start_time_ticks(&raw)?;
    Some(Recorded { pid, start })
}

/// Record the children of the LIVE parent `pid` that pass `keep`, read right
/// now from `/proc` (the parent's aliveness is what makes the child list
/// unambiguously its own).
pub fn record_children(parent: u32, keep: impl Fn(u32) -> bool) -> Vec<Recorded> {
    let mut recorded = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return recorded;
    };
    for entry in entries.flatten() {
        let Ok(candidate) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(format!("/proc/{candidate}/stat")) else {
            continue;
        };
        let Some(close) = stat.rfind(')') else { continue };
        let Some(parent_field) = stat[close + 1..].split_whitespace().nth(1) else {
            continue;
        };
        if parent_field.parse::<u32>() != Ok(parent) || !keep(candidate) {
            continue;
        }
        if let Some(rec) = record(candidate) {
            recorded.push(rec);
        }
    }
    recorded
}

/// Send `sig` to `rec.pid` by the `kill` command ONLY when its start time
/// still equals `rec.start` (the pid was not reused); answer whether it
/// signalled.
pub fn signal_if_same(rec: &Recorded, sig: &str) -> bool {
    let Some(now) = record(rec.pid) else {
        return false;
    };
    if now.start != rec.start {
        return false;
    }
    let _ = Command::new("kill").args([sig, &rec.pid.to_string()]).status();
    true
}
