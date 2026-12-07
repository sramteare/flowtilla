//! Pid identity against pid reuse: the pid plus its start time in clock ticks
//! (`/proc/<pid>/stat` field 22); a pid whose start time differs from the
//! recorded identity is a different process, and `None` means gone.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{Hardware, PidIdentity};
use flowtilla_hw::procfs::ProcFs;

/// adapted: no Python twin exists for pid-reuse detection; the brief defines
/// the rule (None means gone; a start time that differs from the recorded
/// identity means a different process), pinned here through `FakeHardware`.
#[test]
fn a_reused_pid_is_a_different_process() {
    let mut fake = FakeHardware::new();
    fake.set_pid_identity(4242, 100);
    let recorded = fake.pid_identity(4242).expect("read").expect("identity");
    assert_eq!(
        recorded,
        PidIdentity {
            pid: 4242,
            start_time_ticks: 100
        }
    );

    // the pid is reused: same number, new start time - a different process
    fake.set_pid_identity(4242, 200);
    let now = fake.pid_identity(4242).expect("read").expect("identity");
    assert_ne!(recorded, now);

    // and it is gone
    fake.remove_pid(4242);
    assert_eq!(fake.pid_identity(4242).expect("read"), None);
}

/// adapted: the same rule against the live /proc: the test process's own
/// identity is stable across reads, and a pid that cannot exist reads as gone.
#[test]
fn the_live_identity_is_stable_and_gone_pids_are_none() {
    let hw = ProcFs;
    let pid = std::process::id();

    let first = hw.pid_identity(pid).expect("read").expect("own identity");
    let second = hw.pid_identity(pid).expect("read").expect("own identity");
    assert_eq!(first, second, "the same process keeps its start time");
    assert_eq!(first.pid, pid);
    assert!(first.start_time_ticks > 0, "a running process started after boot");

    assert_eq!(hw.pid_identity(u32::MAX).expect("impossible pid"), None);
}
