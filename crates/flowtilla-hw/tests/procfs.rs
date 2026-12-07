//! `ProcFs`: the /proc parsers against fixtures - `/proc/meminfo`'s
//! `MemAvailable`, `/proc/<pid>/status`'s `RssAnon` + `RssShmem` (Basalt's
//! `held_mib`, process.py:702) and `/proc/<pid>/stat`'s field 22 - plus the
//! test process's own live `/proc` entries and the gone/unreadable paths.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::hardware::{Hardware, HwError};
use flowtilla_hw::procfs::{parse_meminfo_mib, parse_stat_start_time_ticks, parse_status_held_mib, ProcFs};

const MEMINFO: &str = "MemTotal:       16384000 kB\n\
                      MemFree:         2048000 kB\n\
                      MemAvailable:    8192000 kB\n\
                      Buffers:          512000 kB\n";

const STATUS: &str = "Name:	python3\n\
                     Umask:	0022\n\
                     State:	S (sleeping)\n\
                     Tgid:	1234\n\
                     Pid:	1234\n\
                    VmPeak:	2097152 kB\n\
                     RssAnon:	    2048 kB\n\
                     RssFile:	    5120 kB\n\
                     RssShmem:	    1024 kB\n\
                    VmSwap:	       0 kB\n";

/// A stat line whose comm holds spaces and a ')': field 22 can only be found
/// after the last ')'.
const STAT_WITH_ODD_COMM: &str =
    "1234 (weird ) comm (here) S 1 1234 0 0 -1 4194560 100 0 0 0 0 0 0 0 20 0 18 0 987654 2147483648 1234 18446744073709551615";

/// adapted: Basalt's `meminfo_mib` (service.py:37) reads a `/proc/meminfo`
/// field in MiB (`int(...) >> 10`); no Python test parses the text itself, so
/// this pins the parser against a fixture instead.
#[test]
fn meminfo_parses_a_field_in_mib() {
    assert_eq!(parse_meminfo_mib(MEMINFO, "MemAvailable"), Some(8000));
    assert_eq!(parse_meminfo_mib(MEMINFO, "MemTotal"), Some(16000));
    assert_eq!(parse_meminfo_mib(MEMINFO, "MemFree"), Some(2000));
}

/// adapted: as for `meminfo_parses_a_field_in_mib` - an absent field, a field
/// whose value is not a number, and no text at all are all `None` (Basalt's
/// `meminfo_mib` returns None where there is no such file).
#[test]
fn meminfo_missing_or_bad_is_none() {
    assert_eq!(parse_meminfo_mib(MEMINFO, "SwapTotal"), None);
    assert_eq!(parse_meminfo_mib("MemAvailable:       lots kB\n", "MemAvailable"), None);
    assert_eq!(parse_meminfo_mib("", "MemAvailable"), None);
}

/// adapted: Basalt's `held_mib` (process.py:702) sums `RssAnon` + `RssShmem`
/// from `/proc/<pid>/status` in kB and shifts by 10; no Python test parses the
/// text itself, so this pins the parser against a fixture.
#[test]
fn status_sums_rssanon_and_rssshmem() {
    assert_eq!(parse_status_held_mib(STATUS), Some(3));
}

/// adapted: the MiB shift follows the sum - Basalt adds the kB first and then
/// shifts once (process.py:710, `sum(kb.values()) >> 10`); this fixture gives a
/// different answer when each field is shifted first, pinning the order (fix
/// round 1, item 6).
#[test]
fn the_mib_shift_follows_the_sum() {
    // 2047 + 1 = 2048 kB -> 2 MiB; shifting each field first would give 1 + 0 = 1.
    assert_eq!(
        parse_status_held_mib("RssAnon:\t   2047 kB\nRssShmem:\t   1 kB\n"),
        Some(2)
    );
}

/// adapted: as for `status_sums_rssanon_and_rssshmem` - Basalt requires both
/// fields (its `len(kb) == 2` check) and treats an unreadable value as None.
#[test]
fn status_needs_both_fields_and_parses_theirs() {
    assert_eq!(parse_status_held_mib("RssAnon:	    2048 kB\n"), None, "no RssShmem");
    assert_eq!(parse_status_held_mib("RssShmem:	    1024 kB\n"), None, "no RssAnon");
    assert_eq!(
        parse_status_held_mib("Name:	python3\nState:	S (sleeping)\n"),
        None,
        "neither"
    );
    assert_eq!(
        parse_status_held_mib("RssAnon:	    2048 kB\nRssShmem:	  many kB\n"),
        None,
        "a value that is not a number"
    );
}

/// adapted: the pid-reuse identity is `/proc/<pid>/stat` field 22 (starttime),
/// parsed after the last ')' so a comm with spaces and ')' in it cannot shift
/// the fields (plan §3 task 3); no Python test parses stat, so a fixture pins
/// it.
#[test]
fn stat_start_time_is_field_22_after_the_last_paren() {
    assert_eq!(
        parse_stat_start_time_ticks(STAT_WITH_ODD_COMM),
        Some(987_654),
        "the comm holds spaces and a ')'; field 22 is still 987654"
    );
    assert_eq!(
        parse_stat_start_time_ticks("1234 (comm) S"),
        None,
        "too short for field 22"
    );
    assert_eq!(parse_stat_start_time_ticks(""), None);
}

/// adapted: Basalt's `held_mib` answers None for any unreadable /proc entry
/// (process.py:702-711); a pid that does not exist, a status that cannot be
/// read at all, and a stat that reads empty (the process exited between the
/// open and the read) must all answer `Ok(None)` - gone - never an error (fix
/// round 1, item 6).
#[test]
fn an_unreadable_pid_answers_gone_not_an_error() {
    let hw = ProcFs::new();
    assert_eq!(hw.pid_memory_mib(u32::MAX).expect("a pid that cannot exist"), None);

    // A private /proc root: 999999's status is a directory, so reading it
    // fails with an error that is not NotFound; 888888's stat reads empty, as
    // it would when the process exits between the open and the read.
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/procfs-gone-fixture");
    std::fs::create_dir_all(root.join("999999").join("status")).expect("fixture: a status that is a directory");
    std::fs::create_dir_all(root.join("888888")).expect("fixture: a pid directory");
    std::fs::write(root.join("888888").join("stat"), "").expect("fixture: an empty stat");

    let private = ProcFs::with_root(&root);
    assert_eq!(private.pid_memory_mib(999_999).expect("unreadable status"), None);
    assert_eq!(private.pid_identity(888_888).expect("empty stat"), None);
    assert_eq!(private.pid_memory_mib(888_888).expect("no status file"), None);

    std::fs::remove_dir_all(&root).expect("fixture cleanup");
}

/// adapted: Basalt reads the live /proc (`meminfo_mib`, service.py:49); this
/// reads the test process's own entries so the live path is pinned against the
/// parsing fixtures above.
#[test]
fn the_test_process_own_proc_entries_read() {
    let hw = ProcFs::new();
    let pid = std::process::id();

    assert!(hw.available_ram_mib().expect("MemAvailable") > 0, "the machine has RAM");

    let held = hw.pid_memory_mib(pid).expect("own status").expect("RssAnon + RssShmem");
    let from_text =
        parse_status_held_mib(&std::fs::read_to_string(format!("/proc/{pid}/status")).expect("own status file"));
    assert_eq!(Some(held), from_text, "the live read agrees with the fixture parser");

    let identity = hw.pid_identity(pid).expect("own stat").expect("own identity");
    assert_eq!(identity.pid, pid);
    assert!(identity.start_time_ticks > 0, "a running process started after boot");

    assert_eq!(
        hw.pid_identity(u32::MAX).expect("impossible pid"),
        None,
        "a pid that cannot exist reads as gone"
    );
}

/// adapted: procfs has no cards; the card methods answer `Unsupported` (plan
/// §3 task 3: NVML owns the cards).
#[test]
fn the_card_methods_are_unsupported() {
    let hw = ProcFs::new();
    assert_eq!(hw.card_count(), Err(HwError::Unsupported));
    assert_eq!(hw.cards(), Err(HwError::Unsupported));
}
