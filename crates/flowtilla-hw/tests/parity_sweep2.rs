//! The task 15c parity sweep of the `test_vram.py::ProcessMemory` rows
//! `docs/parity/router.csv` still marked missing. The Python reads a process's
//! GPU memory off the NVML compute-process list (`serve/vram.py`'s `processes`,
//! `process_by_gpu`, `process_mib`, `holders`); the port carries the same list
//! on the seam (`CardReading::processes` of `GpuProcess`es, an unreadable amount
//! `None` and never zero), which is where the row of the unlisted process is
//! pinned. The unreadable-amount row was ported in `tests/fake.rs`.
//!
//! ## Deferred, with the reason
//!
//! - `tests/test_vram.py::ProcessMemory::test_a_listed_process_sums_its_cards` -
//!   phase 2 (the shared process supervisor P1): `process_by_gpu` sums one
//!   pid's rows over the cards it names, and `process_mib` sums that; nothing
//!   in the port sums them - the router keeps the rows per card and judges the
//!   first one (rule R1.1, `crate::choice::outside_processes`). The summed
//!   figure is what P1's pid tree of forked, VRAM-holding workers will ask.
//! - `tests/test_vram.py::ProcessMemory::test_holders_say_when_a_size_is_unreadable` -
//!   phase 2 (the shared process supervisor P1): `holders` is the human report
//!   of the card's holders (`pid 7 (cmd7) an unreadable amount on GPU 0`) the
//!   refusal names; no such report is built here, and the command line it
//!   prints is the one P1's process bookkeeping reads when it spawns a child.
//! - `tests/test_vram.py::ProcessMemory::test_the_not_available_marker_reads_as_unknown` -
//!   phase 2 (the real-GPU smoke runs of LC5): the `2**64 - 1` marker is NVML's
//!   own value for a memory figure it cannot read; the port reads the typed
//!   answer (`UsedGpuMemory::Unavailable`) in `Nvml::cards`, which needs a
//!   device - LC5's GPU-QUEUE window is the first one the plan gives it.

#![allow(clippy::doc_markdown, clippy::unwrap_used, clippy::expect_used)]

use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CardReading, GpuProcess, Hardware};

fn card(nvml_index: u32, processes: Vec<GpuProcess>) -> CardReading {
    CardReading {
        nvml_index,
        cuda_index: Some(nvml_index),
        total_mib: Some(40 * 1024),
        free_mib: Some(20 * 1024),
        processes: Some(processes),
    }
}

/// Python: adapted: `tests/test_vram.py::ProcessMemory::test_an_unlisted_process_is_unknown_not_zero`
/// (adapted: the Python asks `vram.process_mib(7, [0])` of a card listing only
/// pid 10, and of an empty card, and gets `None` both times. The port's list is
/// the reader's `CardReading::processes`: what the card does not name is simply
/// not there - no row, and no row of 0.)
#[test]
fn a_process_the_card_does_not_list_is_not_there() {
    let fake = FakeHardware::new();
    fake.set_cards(vec![card(
        0,
        vec![GpuProcess {
            pid: 10,
            used_mib: Some(3072),
        }],
    )]);
    let listed = fake
        .cards()
        .expect("cards")
        .remove(0)
        .processes
        .expect("the card lists its processes");
    assert!(
        listed.iter().any(|row| row.pid == 10 && row.used_mib == Some(3072)),
        "the listed process stands with its figure: {listed:?}"
    );
    assert!(
        listed.iter().all(|row| row.pid != 7),
        "a process the card does not name has no row, and no row of 0: {listed:?}"
    );

    fake.set_cards(vec![card(0, Vec::new())]);
    let listed = fake
        .cards()
        .expect("cards")
        .remove(0)
        .processes
        .expect("the card lists its processes");
    assert!(listed.is_empty(), "an empty card names nobody: {listed:?}");
}
