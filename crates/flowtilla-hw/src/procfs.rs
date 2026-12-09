//! The procfs `Hardware` implementation: `/proc` reads for available RAM,
//! per-pid anonymous memory and pid liveness with start time against pid reuse
//! (`docs/plan.md` §3, task 3).
//!
//! The measurements are Basalt's: `MemAvailable` from `/proc/meminfo` in MiB
//! (service.py `meminfo_mib`), `RssAnon` + `RssShmem` from `/proc/<pid>/status`
//! in MiB (process.py `held_mib`), and the start time from `/proc/<pid>/stat`
//! field 22, parsed after the last `)` so a comm with spaces and `)` in it
//! cannot shift the fields. A pid whose entry cannot be read - it does not
//! exist, or it exits between the open and the read - is gone: Basalt's
//! `held_mib` answers None for any unreadable entry (process.py:702-711). The
//! card methods answer [`HwError::Unsupported`]: cards are NVML's, not procfs's.

use std::fs;
use std::path::PathBuf;

use crate::hardware::{CardReading, Hardware, HwError, PidIdentity};

/// The procfs reader: RAM and pid readings from a `/proc` tree, no cards.
/// [`ProcFs::new`] reads the real one; [`ProcFs::with_root`] reads a private
/// tree, which is how the tests reach the gone and unreadable paths.
#[derive(Debug, Clone)]
pub struct ProcFs {
    root: PathBuf,
}

impl Default for ProcFs {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcFs {
    /// The reader over the real `/proc`.
    #[must_use]
    pub fn new() -> Self {
        Self::with_root("/proc")
    }

    /// The reader over a private `/proc` tree at `root`.
    #[must_use]
    pub fn with_root(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
}

/// One field of `/proc/meminfo` in MiB (kB shifted by 10, as Basalt's
/// `meminfo_mib` does); `None` where the field is absent or its value is not a
/// number.
#[must_use]
pub fn parse_meminfo_mib(text: &str, field: &str) -> Option<u64> {
    let prefix = format!("{field}:");
    for line in text.lines() {
        if let Some(value) = line.strip_prefix(&prefix) {
            let kilobytes: u64 = value.split_whitespace().next()?.parse().ok()?;
            return Some(kilobytes >> 10);
        }
    }
    None
}

/// The RAM `/proc/<pid>/status` reports a process holds besides file-backed
/// pages - `RssAnon` + `RssShmem`, in MiB (kB shifted by 10) - as Basalt's
/// `held_mib` measures it; `None` where either field is absent or its value is
/// not a number.
#[must_use]
pub fn parse_status_held_mib(text: &str) -> Option<u64> {
    let mut anon_kib: Option<u64> = None;
    let mut shmem_kib: Option<u64> = None;
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if key != "RssAnon" && key != "RssShmem" {
            continue;
        }
        let kilobytes: u64 = value.split_whitespace().next()?.parse().ok()?;
        if key == "RssAnon" {
            anon_kib = Some(kilobytes);
        } else {
            shmem_kib = Some(kilobytes);
        }
    }
    if let (Some(anon), Some(shmem)) = (anon_kib, shmem_kib) {
        Some((anon + shmem) >> 10)
    } else {
        None
    }
}

/// The start time of `/proc/<pid>/stat` (field 22) in clock ticks, parsed after
/// the last `)` so a comm with spaces and `)` in it cannot shift the fields;
/// `None` where the line is too short or the field is not a number.
#[must_use]
pub fn parse_stat_start_time_ticks(text: &str) -> Option<u64> {
    let after_comm = text.rfind(')')?;
    // Field 3 (state) is the first token after the comm, so field 22
    // (starttime) is the twentieth.
    let tokens: Vec<&str> = text[after_comm + 1..].split_whitespace().collect();
    tokens.get(19)?.parse().ok()
}

impl Hardware for ProcFs {
    fn card_count(&self) -> Result<u32, HwError> {
        Err(HwError::Unsupported)
    }

    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        Err(HwError::Unsupported)
    }

    fn available_ram_mib(&self) -> Result<u64, HwError> {
        let path = self.root.join("meminfo");
        let text = fs::read_to_string(&path).map_err(|e| HwError::Failed(format!("{}: {e}", path.display())))?;
        parse_meminfo_mib(&text, "MemAvailable")
            .ok_or_else(|| HwError::Failed(format!("{}: no MemAvailable", path.display())))
    }

    fn pid_memory_mib(&self, pid: u32) -> Result<Option<u64>, HwError> {
        let path = self.root.join(pid.to_string()).join("status");
        match fs::read_to_string(&path) {
            Ok(text) => Ok(parse_status_held_mib(&text)),
            // A pid that does not exist, or exits between the open and the
            // read, is gone; Basalt answers None for any unreadable entry, so
            // no read failure here is an error.
            Err(_) => Ok(None),
        }
    }

    fn pid_identity(&self, pid: u32) -> Result<Option<PidIdentity>, HwError> {
        let path = self.root.join(pid.to_string()).join("stat");
        match fs::read_to_string(&path) {
            // Empty text: the process exited between the open and the read.
            Ok(text) if text.is_empty() => Ok(None),
            Ok(text) => match parse_stat_start_time_ticks(&text) {
                Some(start_time_ticks) => Ok(Some(PidIdentity { pid, start_time_ticks })),
                None => Err(HwError::Failed(format!("{}: no start time", path.display()))),
            },
            // The entry cannot be read: gone, as for the memory reading.
            Err(_) => Ok(None),
        }
    }
}
