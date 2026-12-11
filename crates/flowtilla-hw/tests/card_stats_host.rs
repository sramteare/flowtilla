//! `HostReader` and `static_host` against procfs fixture trees: the CPU, RAM
//! and disk readings the telemetry sampler shows, at parity with the live
//! psutil path Basalt's server takes (its venv has psutil 7.2.2, so
//! `Telemetry.sample` always reads psutil, never the `_CpuRamFallback`):
//! `psutil.cpu_percent` (psutil 7.2.2 psutil/__init__.py 1789-1860),
//! `psutil.virtual_memory` (psutil 7.2.2 psutil/_pslinux.py 306-380) and
//! `psutil.disk_io_counters` (psutil 7.2.2 psutil/_pslinux.py 1028-1130), under
//! `Telemetry.sample`'s field order and error paths (basalt @ 0db0a4faa
//! serve/util/telemetry.py 332-346).
//!
//! The fixtures under `tests/data/card_stats/host/` are:
//!
//! - `proc/` a real snapshot of this machine's `/proc/stat`, `/proc/meminfo`
//!   and `/proc/diskstats` (32 logical CPUs; `sda`, `nvme0n1`, `sdb`, their
//!   partitions, `sr0` and the loop devices).
//! - `sys/block/` and `sys/devices/` the real `/sys` half of the same machine:
//!   one empty file per storage device (the whole disks, `sr0` and the loops,
//!   no partitions) for `is_storage_device`, and the CPU topology for
//!   `cpu_count_cores`.
//! - `second/` hand-made snapshots that differ from the real one by known
//!   amounts, stated per test.
//!
//! A reader holds one root, so the tests copy the real snapshot into a scratch
//! tree under cargo's `CARGO_TARGET_TMPDIR`, as `tests/procfs.rs` does for its
//! gone-pid fixture, and replace its files between the two reads. Synthetic
//! `/proc/stat` and `/proc/diskstats` for the formula tests are string
//! constants here, as `tests/procfs.rs` keeps its meminfo and status.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flowtilla_hw::card_stats::{cpu_count_cores, static_host, HostReader};

const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/card_stats/host");

/// A scratch tree under cargo's `CARGO_TARGET_TMPDIR`, one per test: the
/// reader needs a root whose `/proc` files the test can replace between reads.
fn scratch(tag: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("card_stats-{tag}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("proc")).expect("the scratch dir");
    dir
}

/// Write `content` to `<dir>/<rel>`, creating the parent directories.
fn write_file(dir: &Path, rel: &str, content: &str) {
    let path = dir.join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).expect("the parent dir");
    }
    fs::write(&path, content).expect("the write");
}

/// Copy `src` into `dst` recursively: the `sys/` fixture tree is many small
/// files, and the reader checks each by existence.
fn copy_tree(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).expect("the fixture dir");
    for entry in fs::read_dir(src).expect("the fixture tree").flatten() {
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            copy_tree(&from, &to);
        } else {
            fs::copy(&from, &to).expect("the fixture file");
        }
    }
}

/// The real snapshot into the scratch tree: the three `/proc` files plus the
/// `sys/` half. The real `/proc` files are read-only and `fs::copy` keeps the
/// source's mode, so the copies are made writable - the tests replace them
/// between reads.
fn first_snapshot(dir: &Path) {
    for file in ["stat", "meminfo", "diskstats"] {
        let dest = dir.join("proc").join(file);
        let _ = fs::remove_file(&dest);
        fs::copy(format!("{DATA}/proc/{file}"), &dest).expect("the real snapshot");
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o644)).expect("the mode");
    }
    copy_tree(&Path::new(DATA).join("sys"), &dir.join("sys"));
}

/// A hand-made snapshot over the real one, as `proc/<to>`.
fn replace(dir: &Path, from: &str, to: &str) {
    fs::copy(format!("{DATA}/second/{from}"), dir.join("proc").join(to)).expect("the hand-made snapshot");
}

// ------------------------------------------------------------------------------------------------ CPU
// Synthetic `/proc/stat` texts: ten fields per line (user nice system idle
// iowait irq softirq steal guest guest_nice), the aggregate `cpu` line first.

/// All counters zero: a first read of it, or a second read of it, moves nothing.
const STAT_ZERO: &str = "cpu  0 0 0 0 0 0 0 0 0 0\n\
                         cpu0 0 0 0 0 0 0 0 0 0 0\n\
                         cpu1 0 0 0 0 0 0 0 0 0 0\n";

/// The guest/iowait fixture. Between the two reads the aggregate line moves
/// user +100, idle +100, iowait +50, guest +50, `guest_nice` +25, and nothing
/// else. psutil's formula (psutil 7.2.2 psutil/__init__.py 1733-1764,
/// 1831-1840):
///   total delta = sum of the field deltas (325) - guest (50) - `guest_nice` (25) = 250
///   busy  delta = 250 - idle (100) - iowait (50) = 100
///   percent = 100 / 250 * 100 = 40.0
/// The round-1 formula (1 - (idle+iowait)/sum) gave 100 * (1 - 150/325) =
/// 53.8, and a formula that counted iowait as busy would give 100 * 150/250 =
/// 60.0, so this fixture tells the three apart.
const STAT_GI_FIRST: &str = "cpu  0 0 0 0 0 0 0 0 0 0\n\
                             cpu0 0 0 0 0 0 0 0 0 0 0\n";
const STAT_GI_SECOND: &str = "cpu  100 0 0 100 50 0 0 0 50 25\n\
                              cpu0 0 0 0 0 0 0 0 0 0 0\n";

/// The rounding fixture: the aggregate line moves user +1 and idle +2 only.
///   total delta = 3, busy delta = 3 - 2 = 1
///   percent = 1 / 3 * 100 = 33.333... -> round to 1 decimal = 33.3
/// (psutil 7.2.2 psutil/__init__.py 1840 `round(busy_perc, 1)`.)
const STAT_ROUND_FIRST: &str = "cpu  0 0 0 0 0 0 0 0 0 0\n\
                                cpu0 0 0 0 0 0 0 0 0 0 0\n";
const STAT_ROUND_SECOND: &str = "cpu  1 0 0 2 0 0 0 0 0 0\n\
                                 cpu0 0 0 0 0 0 0 0 0 0 0\n";

/// The first read has no previous sample. Basalt's sampler thread is not the
/// import thread, so psutil's first `cpu_percent` finds no stored times and
/// takes `t1 = cpu_times()` and `t2 = cpu_times()` back to back
/// (psutil 7.2.2 psutil/__init__.py 1719, 1844-1850): a zero delta, which
/// `calculate`'s `ZeroDivisionError` turns into 0.0 (psutil 7.2.2
/// psutil/__init__.py 1836-1837). So the first `read()` answers `Some(0.0)`
/// for the CPU and one 0.0 per core - never `None`.
///
/// Python: `Telemetry.sample`'s first `ps.cpu_percent` call (basalt @ 0db0a4faa
/// serve/util/telemetry.py 336-337) adapted: the reader has no previous sample
/// on its first read, the same zero delta psutil's first call sees.
#[test]
fn the_first_read_gives_cpu_zero_and_one_zero_per_core() {
    let dir = scratch("first_zero");
    write_file(&dir, "proc/stat", STAT_ZERO);
    let mut reader = HostReader::with_root(&dir);
    let stats = reader.read(Instant::now());
    assert_eq!(stats.cpu, Some(0.0), "the first read is a zero delta, which is 0.0");
    assert_eq!(stats.cpu_cores, Some(vec![0.0, 0.0]), "one 0.0 per core");
}

/// The guest/iowait handling: guest and `guest_nice` come out of the total and
/// iowait out of the busy time, so a fixture where they move gives a different
/// figure than the round-1 formula (hand-computed in `STAT_GI_SECOND`'s doc:
/// 40.0, where round 1 gave 53.8 and iowait-as-busy would give 60.0).
///
/// Python: `psutil._cpu_tot_time` / `_cpu_busy_time` (psutil 7.2.2
/// psutil/__init__.py 1733-1764) via `cpu_percent`'s `calculate`
/// (psutil 7.2.2 psutil/__init__.py 1831-1840).
#[test]
fn cpu_excludes_guest_and_iowait_from_busy() {
    let dir = scratch("cpu_guest_iowait");
    write_file(&dir, "proc/stat", STAT_GI_FIRST);
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let _first = reader.read(now);
    write_file(&dir, "proc/stat", STAT_GI_SECOND);
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.cpu, Some(40.0));
    assert_eq!(stats.cpu_cores, Some(vec![0.0]), "the one core did not move");
}

/// Rounding to one decimal: 1/3*100 = 33.333... answers 33.3, as psutil's
/// `round(busy_perc, 1)` does (psutil 7.2.2 psutil/__init__.py 1840).
///
/// Python: `cpu_percent`'s `calculate` (psutil 7.2.2 psutil/__init__.py 1831-1840).
#[test]
fn cpu_is_rounded_to_one_decimal() {
    let dir = scratch("cpu_round");
    write_file(&dir, "proc/stat", STAT_ROUND_FIRST);
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let _first = reader.read(now);
    write_file(&dir, "proc/stat", STAT_ROUND_SECOND);
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.cpu, Some(33.3), "33.333... rounds to 33.3");
}

/// The eleventh field of a `/proc/stat` line: psutil's `cpu_times` reads only
/// the first ten numeric fields (`values[1 : len(ntp.scputimes._fields) + 1]`,
/// psutil 7.2.2 psutil/_pslinux.py 501-514, `scputimes` having ten), so a
/// newer kernel's extra field cannot change the percent. Between the two
/// reads the aggregate line moves user +100 and idle +100 - total 200, busy
/// 100, 50.0 - and its eleventh field 999 -> 5000, which must not count: a
/// sum that took the eleventh field would answer 4101 / 4201 * 100 = 97.6.
const STAT_ELEVENTH_FIRST: &str = "cpu  0 0 0 0 0 0 0 0 0 0 999\n";
const STAT_ELEVENTH_SECOND: &str = "cpu  100 0 0 100 0 0 0 0 0 0 5000\n";

/// An eleventh `/proc/stat` field does not change the percent: only the first
/// ten fields are the CPU times psutil's `cpu_times` returns.
///
/// Python: `cpu_times` (psutil 7.2.2 psutil/_pslinux.py 501-514).
#[test]
fn an_eleventh_stat_field_does_not_change_the_percent() {
    let dir = scratch("cpu_eleventh");
    write_file(&dir, "proc/stat", STAT_ELEVENTH_FIRST);
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let _first = reader.read(now);
    write_file(&dir, "proc/stat", STAT_ELEVENTH_SECOND);
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.cpu, Some(50.0), "only the first ten fields count");
}

/// A zero delta gives 0.0, not `None`: psutil's `calculate` catches the
/// `ZeroDivisionError` a zero total raises and answers 0.0 (psutil 7.2.2
/// psutil/__init__.py 1836-1837). Reading one snapshot twice is a zero delta.
///
/// Python: `cpu_percent`'s `calculate` (psutil 7.2.2 psutil/__init__.py 1831-1840).
#[test]
fn cpu_is_zero_when_the_totals_did_not_move() {
    let dir = scratch("cpu_still");
    write_file(&dir, "proc/stat", STAT_ZERO);
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let _first = reader.read(now);
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.cpu, Some(0.0), "a zero total is 0.0, never None");
    assert_eq!(stats.cpu_cores, Some(vec![0.0, 0.0]));
}

/// A field that moved backwards counts as zero: psutil trims each negative
/// field delta to zero before summing (psutil 7.2.2 psutil/__init__.py
/// 1766-1786 `_cpu_times_deltas`). Snapshot `stat_clamp` moves the aggregate
/// line's user by -1000 and its idle by +5000, so the user delta trims to 0,
/// the total is 5000 and the busy time (5000 - idle 5000 - iowait 0) is 0:
/// 0.0. There is no 0..100 clamp on the figure itself - psutil has none - but
/// the per-field trim keeps it at 0.0 here.
///
/// Python: `_cpu_times_deltas` (psutil 7.2.2 psutil/__init__.py 1766-1786).
#[test]
fn a_field_that_moved_backwards_counts_as_zero() {
    let dir = scratch("cpu_backwards");
    first_snapshot(&dir);
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let _first = reader.read(now);
    replace(&dir, "stat_clamp", "stat");
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.cpu, Some(0.0));
}

/// The big-base float cases: psutil converts every `/proc/stat` field to
/// `float(x) / CLOCK_TICKS` BEFORE the delta (psutil 7.2.2 psutil/_pslinux.py
/// 509-512) and differences the converted values (psutil 7.2.2
/// psutil/__init__.py 1790-1840), so at a base of 98765430 the float delta is
/// not the exact tick delta and `round(x, 1)` lands on the other side of a tie:
/// busy 1 / idle 399 is 0.3 where exact integer ticks give 0.25 -> 0.2, and
/// busy 3 / idle 397 is 0.7 where they give 0.75 -> 0.8. The expected percents
/// are psutil's own, recorded by `gen.py` into `host/cpu_percent_golden.tsv`
/// from the same fixture texts (primed on the first sample, measured on the
/// second, as the sampler's two reads). The fixture's `cpu0` line does not
/// move, so every per-core figure is 0.0.
///
/// Python: `psutil.cpu_percent` (psutil 7.2.2 psutil/__init__.py 1789-1860)
/// over `cpu_times` (psutil 7.2.2 psutil/_pslinux.py 501-514).
#[test]
fn cpu_percent_matches_psutil_on_the_big_base_cases() {
    let golden = fs::read_to_string(format!("{DATA}/cpu_percent_golden.tsv")).expect("the golden");
    let mut cases = 0;
    for line in golden.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 4, "four columns per case: {line}");
        let (case, first_stat, second_stat, percent) = (fields[0], fields[1], fields[2], fields[3]);

        let dir = scratch(&format!("cpu_{case}"));
        let first_file = first_stat.rsplit('/').next().unwrap_or(first_stat);
        let second_file = second_stat.rsplit('/').next().unwrap_or(second_stat);
        let first_text = fs::read_to_string(format!("{DATA}/second/{first_file}")).expect("the first fixture");
        let second_text = fs::read_to_string(format!("{DATA}/second/{second_file}")).expect("the second fixture");
        write_file(&dir, "proc/stat", &first_text);
        let mut reader = HostReader::with_root(&dir);
        let now = Instant::now();
        let _priming = reader.read(now);
        write_file(&dir, "proc/stat", &second_text);
        let stats = reader.read(now + Duration::from_secs(1));
        assert_eq!(
            stats.cpu,
            Some(percent.parse().expect("the golden's percent")),
            "case {case}: the float delta of a large base is psutil's, not the integer ticks'"
        );
        assert_eq!(stats.cpu_cores, Some(vec![0.0]), "case {case}: cpu0 did not move");
        cases += 1;
    }
    assert!(cases >= 2, "the golden must cover both float cases, found {cases}");
}

/// The CPU and disk rates from two reads of the real snapshot, against
/// hand-computed figures.
///
/// Snapshot `stat` moves the aggregate line's user by +300 and its idle by
/// +100 (total +400, no guest, no iowait): busy = 400 - 100 = 300, 300/400*100
/// = 75.0. Every `cpuN` line moves user +75 and idle +25 (total +100): 75.0 per
/// core, 32 cores. Snapshot `diskstats` moves, sector for sector -
///   counted (in `sys/block`): `sda` +20480, `nvme0n1` +10240 (the whole sd
///   and nvme disks), `loop0` +8192 and `sr0` +4096 (block devices too, as
///   psutil counts them);
///   not counted (no `sys/block` entry): `sda1` +1000000 and `nvme0n1p1`
///   +5120 (partitions of both disk families - a filter that excluded only
///   `sd*` partitions would count `nvme0n1p1` and answer 11.75);
///   every other line (`sdb`, `sdb1`, `sdb2`, `nvme0n1p2`, the loops) stays.
/// (20480 + 10240 + 8192 + 4096) sectors x 512 bytes over 2 s = 22020096 / 2 /
/// 2^20 = 10.5 MB/s.
///
/// Python: `Telemetry.sample`'s psutil branch (basalt @ 0db0a4faa
/// serve/util/telemetry.py 336-337) and `_disk` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 308-322).
#[test]
fn cpu_and_disk_rates_come_from_two_reads() {
    let dir = scratch("two_reads");
    first_snapshot(&dir);
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let first = reader.read(now);
    assert_eq!(first.cpu, Some(0.0), "the first read is psutil's zero delta");
    replace(&dir, "stat", "stat");
    replace(&dir, "diskstats", "diskstats");
    let stats = reader.read(now + Duration::from_secs(2));
    assert_eq!(stats.cpu, Some(75.0));
    assert_eq!(stats.cpu_cores, Some(vec![75.0; 32]));
    assert_eq!(stats.disk_read_mb, Some(10.5));
}

// ------------------------------------------------------------------------------------------------ RAM

/// The first read already has the RAM (one snapshot, no previous needed), and
/// the real snapshot's figures: `MemTotal` 258800472 kB, `MemAvailable`
/// 165623752 kB, `Cached` 106915548 kB + `SReclaimable` 7002424 kB.
///
/// Python: `psutil.virtual_memory` (psutil 7.2.2 psutil/_pslinux.py 306-380)
/// via `Telemetry.sample` (basalt @ 0db0a4faa serve/util/telemetry.py 338-340).
#[test]
fn the_first_read_has_the_ram_yet() {
    let dir = scratch("first_ram");
    first_snapshot(&dir);
    let mut reader = HostReader::with_root(&dir);
    let stats = reader.read(Instant::now());
    // ram_total = MemTotal = 258800472 kB x 1024.
    assert_eq!(stats.ram_total, Some(258_800_472u64 * 1024));
    // ram_used = MemTotal - MemAvailable = (258800472 - 165623752) kB x 1024.
    assert_eq!(stats.ram_used, Some((258_800_472u64 - 165_623_752u64) * 1024));
    // ram_cached = Cached + SReclaimable = (106915548 + 7002424) kB x 1024.
    assert_eq!(stats.ram_cached, Some((106_915_548u64 + 7_002_424u64) * 1024));
}

/// `ram_cached` includes `SReclaimable`: psutil's `virtual_memory` sums them
/// ("free" sums reclaimable to cached, psutil 7.2.2 psutil/_pslinux.py 332-343).
/// The real snapshot has `Cached` 106915548 kB and `SReclaimable` 7002424 kB,
/// so the page cache is 113917972 kB; a reader that took `Cached` alone would
/// answer 106915548 kB and differ.
///
/// Python: `virtual_memory`'s `cached += mems.get(b"SReclaimable:", 0)`
/// (psutil 7.2.2 psutil/_pslinux.py 343).
#[test]
fn ram_cached_includes_sreclaimable() {
    let dir = scratch("ram_cached");
    first_snapshot(&dir);
    let mut reader = HostReader::with_root(&dir);
    let stats = reader.read(Instant::now());
    assert_eq!(stats.ram_cached, Some(113_917_972u64 * 1024));
}

/// `ram_used` is `MemTotal` - `MemAvailable`, not `MemFree`: the hand-made
/// meminfo has `MemTotal` 16000000 kB, `MemAvailable` 8000000 kB and `MemFree`
/// 4000000 kB, so a `MemFree`-based figure (12288000000 B) differs from the
/// right one (8192000000 B). `SReclaimable` is absent, so `ram_cached` is
/// `Cached` alone.
///
/// Python: `virtual_memory` (psutil 7.2.2 psutil/_pslinux.py 385-408).
#[test]
fn ram_used_is_total_minus_available_not_free() {
    let dir = scratch("ram");
    first_snapshot(&dir);
    replace(&dir, "meminfo", "meminfo");
    let mut reader = HostReader::with_root(&dir);
    let stats = reader.read(Instant::now());
    assert_eq!(stats.ram_used, Some(8_000_000u64 * 1024));
    assert_eq!(stats.ram_total, Some(16_000_000u64 * 1024));
    assert_eq!(stats.ram_cached, Some(2_000_000u64 * 1024));
}

/// A `/proc/meminfo` without `MemAvailable` falls back to psutil's
/// `calculate_avail_vmem` estimate (psutil 7.2.2 psutil/_pslinux.py 243-301,
/// 385-388), never to `None`. The hand-made `meminfo_noavail` has no
/// `Active(file)`/`Inactive(file)`/`SReclaimable`, so the estimate is its
/// fallback `MemFree + Cached` (psutil 7.2.2 psutil/_pslinux.py 273-283):
///   available = 4000000 + 2000000 = 6000000 kB
///   `ram_used`  = `MemTotal` - available = 16000000 - 6000000 = 10000000 kB
/// A reader that answered `None` without `MemAvailable` (round 1) fails here.
///
/// Python: `calculate_avail_vmem` (psutil 7.2.2 psutil/_pslinux.py 243-301).
#[test]
fn meminfo_without_mem_available_gives_the_estimate() {
    let dir = scratch("no_avail");
    first_snapshot(&dir);
    replace(&dir, "meminfo_noavail", "meminfo");
    let mut reader = HostReader::with_root(&dir);
    let stats = reader.read(Instant::now());
    assert_eq!(stats.ram_total, Some(16_000_000u64 * 1024));
    assert_eq!(stats.ram_used, Some(10_000_000u64 * 1024));
    assert_eq!(
        stats.ram_cached,
        Some(2_000_000u64 * 1024),
        "no SReclaimable: Cached alone"
    );
}

/// `calculate_avail_vmem` ported exactly (psutil 7.2.2 psutil/_pslinux.py
/// 243-303): `avail = free - watermark_low` stays negative until the end, the
/// pagecache and slab deductions follow, and the clamp to 0 happens only in
/// `virtual_memory` (psutil 7.2.2 psutil/_pslinux.py 397-398). The expected
/// figures are psutil's own, recorded by `gen.py` into
/// `host/avail_vmem_golden.tsv` over the same fixture texts (PAGESIZE 4096 on
/// both sides); every case is a `/proc/meminfo` without `MemAvailable`, with
/// or without a `zoneinfo`. `slab_counts_on_the_watermark` (round 5) is the
/// watermark-path case with `SReclaimable` > 0: its answer carries psutil's
/// slab adjustment (psutil 7.2.2 psutil/_pslinux.py 302), which the
/// `SReclaimable: 0` cases do not see. Round 2 clamped `free - watermark_low` early with
/// `saturating_sub`: for `pagecache_beats_negative_free` (free 100 MiB,
/// watermark 200 MiB, pagecache 1000 MiB, slab 0) it answered 800 MiB where
/// psutil answers 700 MiB.
#[test]
fn avail_vmem_matches_psutil_on_every_fixture_case() {
    let golden = fs::read_to_string(format!("{DATA}/avail_vmem_golden.tsv")).expect("the golden");
    let mut cases = 0;
    for line in golden.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split('\t').collect();
        assert_eq!(fields.len(), 8, "eight columns per case: {line}");
        let (case, meminfo, zoneinfo, used, total, cached) =
            (fields[0], fields[1], fields[2], fields[5], fields[6], fields[7]);

        let dir = scratch(&format!("avail_{case}"));
        write_file(&dir, "proc/stat", STAT_ZERO);
        let meminfo_file = meminfo.rsplit('/').next().unwrap_or(meminfo);
        replace(&dir, meminfo_file, "meminfo");
        if zoneinfo != "-" {
            replace(&dir, "zoneinfo", "zoneinfo");
        }

        let mut reader = HostReader::with_root(&dir);
        let stats = reader.read(Instant::now());
        assert_eq!(
            stats.ram_used,
            Some(used.parse().expect("the golden's used")),
            "case {case}: ram_used = MemTotal - available, available clamped"
        );
        assert_eq!(
            stats.ram_total,
            Some(total.parse().expect("the golden's total")),
            "case {case}"
        );
        assert_eq!(
            stats.ram_cached,
            Some(cached.parse().expect("the golden's cached")),
            "case {case}: Cached + SReclaimable, SReclaimable 0 when absent"
        );
        cases += 1;
    }
    assert!(cases >= 5, "the golden must cover every case, found {cases}");
}

// ------------------------------------------------------------------------------------------------ disk
// Synthetic `/proc/diskstats` texts. A line is "major minor name reads merges
// sectors_read ..."; the reader counts `sectors_read` (field 5) x 512 for every
// device whose name has a `<root>/sys/block/<name>` entry.

/// `sda` and the partition `sda1` both read; only `sda` is in `sys/block`.
const DISK_PART_FIRST: &str = "\
8 0 sda 0 0 1000 0 0 0 0 0 0 0 0 0 0
8 1 sda1 0 0 500 0 0 0 0 0 0 0 0 0 0
";
/// `sda` moves +2048 sectors (counted); `sda1` moves +999999 (a partition, not
/// in `sys/block`, must not count). 2048 x 512 = 1048576 bytes over 1 s =
/// 2^20 / 2^20 = 1.0 MB/s.
const DISK_PART_SECOND: &str = "\
8 0 sda 0 0 3048 0 0 0 0 0 0 0 0 0 0 0
8 1 sda1 0 0 1000499 0 0 0 0 0 0 0 0 0 0
";

/// `loop0` and `sr0` read; both are in `sys/block` (they are block devices,
/// not partitions). `sda` is present but does not move.
const DISK_LOOP_FIRST: &str = "\
7 0 loop0 0 0 100 0 0 0 0 0 0 0 0 0 0
11 0 sr0 0 0 200 0 0 0 0 0 0 0 0 0 0
8 0 sda 0 0 300 0 0 0 0 0 0 0 0 0 0
";
/// `loop0` +1024 and `sr0` +1024 sectors, `sda` unmoved. (1024 + 1024) x 512 =
/// 2^20 bytes over 1 s = 1.0 MB/s. A name-guessing filter that kept only
/// sd/nvme/xvd would answer 0.0 here.
const DISK_LOOP_SECOND: &str = "\
7 0 loop0 0 0 1124 0 0 0 0 0 0 0 0 0 0 0
11 0 sr0 0 0 1224 0 0 0 0 0 0 0 0 0 0 0
8 0 sda 0 0 300 0 0 0 0 0 0 0 0 0 0
";

/// `sda`'s sectors read go down between the two samples (100000 -> 2048): a
/// wrapped counter. psutil's nowrap adds the old value to that disk's offset
/// (psutil 7.2.2 psutil/_common.py 610-627, via `disk_io_counters`'
/// `nowrap=True`, psutil 7.2.2 psutil/__init__.py 2096, 2131-2133), so the
/// adjusted read is 2048 + 100000 = 102048 sectors and the delta is 2048
/// sectors = 1.0 MB/s. Without the correction the delta would be negative and
/// floor to 0.0. The third sample (`DISK_WRAP_THIRD`, 2048 -> 4096) then needs
/// the offset to have been KEPT: adjusted 4096 + 100000 = 104096, delta from
/// the previous adjusted 102048 is again 2048 sectors = 1.0 MB/s.
const DISK_WRAP_FIRST: &str = "\
8 0 sda 0 0 100000 0 0 0 0 0 0 0 0 0 0 0
";
const DISK_WRAP_SECOND: &str = "\
8 0 sda 0 0 2048 0 0 0 0 0 0 0 0 0 0 0
";
const DISK_WRAP_THIRD: &str = "\
8 0 sda 0 0 4096 0 0 0 0 0 0 0 0 0 0 0
";

/// The disk filter is `sys/block` membership, not the device name: a partition
/// (`sda1`, no `sys/block` entry) does not count even though it moves, and the
/// whole disk (`sda`) does.
///
/// Python: `is_storage_device` (psutil 7.2.2 psutil/_pslinux.py 182-198) via
/// `disk_io_counters`' `perdisk=False` filter (psutil 7.2.2
/// psutil/_pslinux.py 1113-1123).
#[test]
fn disk_counts_storage_devices_not_partitions() {
    let dir = scratch("disk_part");
    write_file(&dir, "proc/diskstats", DISK_PART_FIRST);
    write_file(&dir, "sys/block/sda", "");
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    assert_eq!(reader.read(now).disk_read_mb, None, "the first disk read is None");
    write_file(&dir, "proc/diskstats", DISK_PART_SECOND);
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.disk_read_mb, Some(1.0), "only sda's +2048 sectors count");
}

/// A non-sd/nvme storage device that is in `sys/block` counts: `loop0` and
/// `sr0` are block devices too, and psutil's filter is `sys/block` membership,
/// whatever the name (psutil 7.2.2 psutil/_pslinux.py 182-198).
///
/// Python: `is_storage_device` (psutil 7.2.2 psutil/_pslinux.py 182-198).
#[test]
fn disk_counts_loop_and_sr_devices() {
    let dir = scratch("disk_loop");
    write_file(&dir, "proc/diskstats", DISK_LOOP_FIRST);
    write_file(&dir, "sys/block/loop0", "");
    write_file(&dir, "sys/block/sr0", "");
    write_file(&dir, "sys/block/sda", "");
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let _first = reader.read(now);
    write_file(&dir, "proc/diskstats", DISK_LOOP_SECOND);
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.disk_read_mb, Some(1.0), "loop0 +1024 and sr0 +1024 count");
}

/// A counter that goes down is wrap-corrected: psutil's `nowrap` adds the old
/// value to that disk's offset (psutil 7.2.2 psutil/_common.py 610-627), and
/// the offset is kept for the samples after: the third read (2048 -> 4096, no
/// decrease) still adds it. A correction that is not persisted - state that
/// keeps no offset after the wrap - passes a two-read test and fails here:
/// its third read adjusts 4096 alone, the delta 4096 - 102048 floors to 0.0.
///
/// Python: `_WrapNumbers.run` (psutil 7.2.2 psutil/_common.py 594-627).
#[test]
fn disk_a_counter_that_goes_down_is_wrap_corrected() {
    let dir = scratch("disk_wrap");
    write_file(&dir, "proc/diskstats", DISK_WRAP_FIRST);
    write_file(&dir, "sys/block/sda", "");
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let _first = reader.read(now);
    write_file(&dir, "proc/diskstats", DISK_WRAP_SECOND);
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.disk_read_mb, Some(1.0), "2048 + 100000 - 100000 = 2048 sectors");
    write_file(&dir, "proc/diskstats", DISK_WRAP_THIRD);
    let stats = reader.read(now + Duration::from_secs(2));
    assert_eq!(
        stats.disk_read_mb,
        Some(1.0),
        "the wrap's offset is kept: 4096 + 100000 - 102048 = 2048 sectors"
    );
}

// ------------------------------------------------------------------------------------------------ errors

/// The error paths mirror `Telemetry.sample` (basalt @ 0db0a4faa
/// serve/util/telemetry.py 332-340): the fields are set in the order cpu,
/// `cpu_cores`, `ram_used` and `ram_total`, `ram_cached`, and a read that fails leaves
/// that field and every later one `None` while the earlier ones keep their
/// values. A missing `/proc/meminfo` fails the RAM read: the CPU (read first,
/// from `/proc/stat`) keeps its figures and the three RAM fields are `None`.
#[test]
fn a_missing_meminfo_leaves_the_ram_fields_none_and_the_cpu() {
    let dir = scratch("err_meminfo");
    write_file(&dir, "proc/stat", STAT_ZERO);
    // No meminfo, no diskstats: only /proc/stat is present.
    let mut reader = HostReader::with_root(&dir);
    let now = Instant::now();
    let _first = reader.read(now);
    let stats = reader.read(now + Duration::from_secs(1));
    assert_eq!(stats.cpu, Some(0.0), "the CPU was read before the RAM");
    assert_eq!(stats.cpu_cores, Some(vec![0.0, 0.0]));
    assert_eq!(stats.ram_used, None);
    assert_eq!(stats.ram_total, None);
    assert_eq!(stats.ram_cached, None);
    assert_eq!(stats.disk_read_mb, None, "no diskstats either");
}

// ------------------------------------------------------------------------------------------------ static

/// The static block's CPU part: the first "model name" line wins and `threads`
/// counts the `processor` lines (basalt @ 0db0a4faa serve/util/telemetry.py
/// 212-221, 293), while `cores` is psutil's `cpu_count_cores` (psutil 7.2.2
/// psutil/_pslinux.py 564-581), which reads the CPU topology first. The
/// hand-made `cpuinfo` has two processors with two different model names, and
/// the `sys/devices` fixture has four logical CPUs in two unique
/// `core_cpus_list` groups, so `cores` is 2 and a reader that took the last
/// name, a different field, or the logical count for `cores` fails.
///
/// Python: `_cpu_name`, `cpu_count_cores` and `Telemetry.__init__`'s static
/// dict (basalt @ 0db0a4faa serve/util/telemetry.py 212-221, 292-293).
#[test]
fn static_host_takes_the_first_model_name_counts_processors_and_cores() {
    let dir = scratch("static");
    replace(&dir, "cpuinfo", "cpuinfo");
    copy_tree(&Path::new(DATA).join("sys/devices"), &dir.join("sys/devices"));
    let (cpu_name, cores, threads) = static_host(&dir);
    assert_eq!(cpu_name.as_deref(), Some("Test CPU First"));
    assert_eq!(cores, Some(2), "two unique core_cpus_list groups");
    assert_eq!(threads, Some(2), "two processor lines");
    // cpu_count_cores on its own answers the same figure.
    assert_eq!(cpu_count_cores(&dir), Some(2));
}

/// `cpu_count_cores`' fallback: with no topology under `sys/devices`, it counts
/// the `cpu cores` per `physical id` in `/proc/cpuinfo` (psutil 7.2.2
/// psutil/_pslinux.py 583-602). The hand-made `cpuinfo_cores` has two sections
/// closed by blank lines - physical id 0 with 8 cores and physical id 1 with 8
/// cores - so the mapping is {0: 8, 1: 8} and the sum is 16. A reader that
/// summed every section's `cpu cores` without keying by physical id would
/// double-count a busy socket and differ.
///
/// Python: `cpu_count_cores` method #2 (psutil 7.2.2 psutil/_pslinux.py 583-602).
#[test]
fn cpu_count_cores_falls_back_to_cpuinfo() {
    let dir = scratch("cores_fallback");
    replace(&dir, "cpuinfo_cores", "cpuinfo");
    // No sys/devices tree: method #1 finds nothing, method #2 reads cpuinfo.
    assert_eq!(cpu_count_cores(&dir), Some(16), "8 + 8 cores over the two physical ids");
}
