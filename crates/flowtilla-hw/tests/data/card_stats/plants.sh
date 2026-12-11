#!/usr/bin/env bash
# Plants for TM1's card statistics (lane F): one per assertion group, each
# breaking what one or more tests guard. One script: copy card_stats.rs to
# target/plants/tm1/ first, plant, run the tests, restore with cp, verify the md5
# at the end. No git. The runs inside are plain cargo - the whole script is
# meant to be run through the run guard from outside, which is why no guard
# path, home path or logs path appears in it.
#
# Plant judging (integrator, 2026-12-11): one judge function decides every run.
# A run that did not compile, ran no tests, or failed without naming a failing
# test is a SCRIPT ERROR (exit 2); a run whose tests passed is NOT CAUGHT and
# makes the script exit 1 at the end; only a run with a named FAIL line counts
# as caught. An anchor that does not match exactly once - or a replacement that
# leaves the file's md5 unchanged - is a SCRIPT ERROR too. The baseline (no
# plant) runs first and must pass with N > 0 tests.
set -euo pipefail
cd "$(dirname "$0")/../../../../.."

CS=crates/flowtilla-hw/src/card_stats.rs
ORIG=target/plants/tm1/card_stats.rs.orig
mkdir -p target/plants/tm1
# Snapshot rule: this run's snapshot is fresh from the working file; a snapshot
# left by an earlier run is older than the working file, so it is never restored
# from - it must be compared with the source and deleted.
if [ -e "$ORIG" ]; then
    echo "SCRIPT ERROR: stale snapshot $ORIG; compare it with the source and delete it"
    exit 2
fi
cp "$CS" "$ORIG"
BASE_MD5=$(md5sum "$ORIG" | cut -d' ' -f1)
NOT_CAUGHT=""

restore() {
    if [ -f "$ORIG" ]; then
        cp "$ORIG" "$CS"
        # cp keeps the snapshot's mtime; touch so cargo rebuilds the restored file.
        touch "$CS"
    fi
}
# An interrupted run must never leave card_stats.rs planted.
trap restore EXIT

# judge <plant> <log> <cargo exit code>: the one judging rule.
judge() { # $1 plant name, $2 log file, $3 cargo exit code
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then echo "SCRIPT ERROR: $1 did not compile"; restore; exit 2; fi
    if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$2" || grep -q 'no tests to run' "$2"; then echo "SCRIPT ERROR: $1 ran no tests"; restore; exit 2; fi
    if [ "$3" -eq 0 ]; then echo "$1 NOT CAUGHT"; NOT_CAUGHT="$NOT_CAUGHT $1"; return; fi
    if ! grep -qE '^\s+FAIL \[' "$2"; then echo "SCRIPT ERROR: $1 failed with no named test"; restore; exit 2; fi
    echo "$1 caught by:"; grep -E '^\s+FAIL \[' "$2" | sort -u
}

# edit <old> <new>: one exact replacement in card_stats.rs. An anchor that is
# not found exactly once, or a replacement that leaves the file's md5 as it was,
# is an anchor failure, never a plant.
edit() {
    local before after
    before=$(md5sum "$CS" | cut -d' ' -f1)
    if ! python3 - "$CS" "$1" "$2" <<'EOF'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
assert text.count(old) == 1, f"{old!r} found {text.count(old)} times"
open(path, "w").write(text.replace(old, new, 1))
EOF
    then
        echo "SCRIPT ERROR: anchor"
        restore
        exit 2
    fi
    after=$(md5sum "$CS" | cut -d' ' -f1)
    if [ "$before" = "$after" ]; then
        echo "SCRIPT ERROR: anchor"
        restore
        exit 2
    fi
}

# plant <name>: run the suite, judge it by the rule above, restore the file.
# --no-fail-fast so the Summary line always reads "N tests run": with the default
# fail-fast a failing plant stops the run early and nextest prints "55/64 tests
# run", which the rule's "N tests run" match cannot see.
plant() {
    local name=$1 log="target/plants/tm1/$1.log" rc
    set +e
    cargo nextest run --retries 0 --no-fail-fast -p flowtilla-hw >"$log" 2>&1
    rc=$?
    set -e
    judge "$name" "$log" "$rc"
    restore
}

# The baseline: no plant, the suite green with N > 0 tests.
echo "== baseline: no plant =="
set +e
cargo nextest run --retries 0 -p flowtilla-hw >target/plants/tm1/baseline.log 2>&1
BASE_RC=$?
set -e
grep -E 'Summary' target/plants/tm1/baseline.log || true
if [ "$BASE_RC" -ne 0 ]; then echo "SCRIPT ERROR: the baseline failed (rc $BASE_RC)"; exit 2; fi
if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' target/plants/tm1/baseline.log; then
    echo "SCRIPT ERROR: the baseline ran no tests"
    exit 2
fi
if grep -qE '[1-9][0-9]* failed' target/plants/tm1/baseline.log; then
    echo "SCRIPT ERROR: the baseline has failures"
    exit 2
fi

# P1: the available memory comes from MemFree, not MemAvailable - round 1's
# reading, which psutil's virtual_memory replaced.
echo "== P1: ram_used from MemFree instead of MemAvailable =="
edit 'let mut avail = match mems.get("MemAvailable:") {' 'let mut avail = match mems.get("MemFree:") {'
plant p1

# P2: psutil trims each field's delta to zero when it moved backwards; without
# the trim a backwards counter subtracts from the total (round 5: the delta is
# the float delta of the converted fields, psutil/_pslinux.py 512).
echo "== P2: drop psutil's per-field zero trim =="
edit 'let delta = delta.max(0.0);' ''
plant p2

# P3: psutil rounds the percent to one decimal; rounding to two leaves the
# third decimal in the figure.
echo "== P3: round the CPU percent to two decimals =="
edit '    round1(busy / total * 100.0)' \
     '    round1(busy / total * 1000.0) / 10.0'
plant p3

# P4: the first disk sample has no previous one, so it answers None; answering
# 0.0 would report a machine that read nothing as one that read nothing fast.
echo "== P4: the first disk read returns 0.0 =="
edit '            _ => None,
        };
        self.prev_disk = Some(DiskState {' '            _ => Some(0.0),
        };
        self.prev_disk = Some(DiskState {'
plant p4

# P5: NVML's power figures are milliwatts and Basalt reports watts.
echo "== P5: power not divided by 1000 =="
edit 'f64::from(milliwatts) / 1000.0' 'f64::from(milliwatts)'
plant p5

# P6: psutil's cached is Cached + SReclaimable; leaving SReclaimable out
# under-reports the page cache by the reclaimable slab.
echo "== P6: ram_cached without SReclaimable =="
edit '    let ram_cached = mems.get("Cached:").map_or(0, |cached| {
        cached.saturating_add(mems.get("SReclaimable:").copied().unwrap_or(0))
    });' '    let ram_cached = mems.get("Cached:").map_or(0, |cached| *cached);'
plant p6

# P7: round 1's name-guessing storage filter, with sys/block ignored: loop and
# sr devices drop out and the partitions come back.
echo "== P7: the name-guessing storage filter back =="
edit '.filter(|(name, _)| is_storage_device(&self.root, name))' \
     '.filter(|(name, _)| name.starts_with("sd") || name.starts_with("nvme"))'
plant p7

# P8: iowait counted as busy, the formula psutil replaced.
echo "== P8: iowait counted as busy =="
edit 'let busy = total - idle - iowait;' 'let busy = total - idle;'
plant p8

# P9: no dedupe of the listed indices, so a repeated index is read twice.
# (Round 3: the dedupe moved into dedupe_indices, the one function card_list
# and read_nvml_static share; the plant breaks it there.)
echo "== P9: no dedupe of the listed indices =="
edit '    for &index in indices {
        if seen.insert(index) {
            order.push(index);
        }
    }' '    for &index in indices {
        seen.insert(index);
        order.push(index);
    }'
plant p9

# P10: the throttle names joined with "," instead of ", ", as Basalt joins them.
echo "== P10: throttle names joined with a bare comma =="
edit '.join(", ")' '.join(",")'
plant p10

# P11 (round 3, item 1): the estimate's early clamp - round 2's
# `saturating_sub` on `free - watermark_low` - which psutil does not have: it
# lets the difference go negative and clamps to 0 only at the end.
echo "== P11: the available-memory estimate clamps early again =="
edit 'let mut avail = (free - watermark_low) * 2;' \
     'let mut avail = (free - watermark_low).max(0) * 2;'
plant p11

# P12 (round 3, item 2): a card that fails a sample reads as 0 instead of
# staying None - the module's "unreadable is None, never 0" contract.
echo "== P12: a failed card's util reads as 0 =="
edit '                None => CardStats {
                    index: Some(index),
                    ..CardStats::default()
                },' '                None => CardStats {
                    index: Some(index),
                    util: Some(0),
                    ..CardStats::default()
                },'
plant p12

# P13 (round 3, item 3): a filter that keeps nvme partitions - excludes only
# sd*N by name. nvme0n1p1 moves in the second snapshot, so the end-to-end
# rate counts it and differs.
echo "== P13: the storage filter keeps nvme partitions =="
edit '.filter(|(name, _)| is_storage_device(&self.root, name))' \
     '.filter(|(name, _)| is_storage_device(&self.root, name) || name.starts_with("nvme"))'
plant p13

# P14 (round 3, item 4): the wrap correction is not persisted - the state
# keeps no offset after a decrease, so the sample after the wrap adjusts the
# bare counter and the delta floors to 0. The two-read test passed this; the
# third read fails it.
echo "== P14: the wrap offset is not kept =="
edit 'disks.insert(name.clone(), (*sectors, offset));' 'disks.insert(name.clone(), (*sectors, 0));'
plant p14

# P15 (round 3, item 5): round1 half away from zero again - round 2's
# `(v * 10.0).round() / 10.0` - which fails Python's half-even tie: 0.25 is
# exactly representable, Python's round answers 0.2, half-away answers 0.3.
echo "== P15: round1 rounds half away from zero =="
edit '    match format!("{value:.1}").parse::<f64>() {
        Ok(rounded) => rounded,
        Err(_) => value,
    }' '    (value * 10.0).round() / 10.0'
plant p15

# P16 (round 3, item 6): the CPU sum takes the eleventh /proc/stat field too,
# which psutil's cpu_times never reads (values[1:11]); the fixture's eleventh
# field 999 -> 5000 then moves the percent.
echo "== P16: the CPU sum reads an eleventh field =="
edit '        .take(10)' '        .take(11)'
plant p16

# P17 (round 4, item B; re-anchored in round 7 to the identity-based KeptCards):
# KeptCards never keeps - the one-time build becomes an every-call rebuild, so a
# call listing another order resamples in that order and a card the first build
# dropped returns as soon as it identifies (telemetry.py 279 builds `self.gpus`
# once, 324-331 samples only it).
echo "== P17: KeptCards rebuilds the list on every sample =="
edit '        let list = kept.get_or_insert_with(|| {
            dedupe_indices(indices)
                .into_iter()
                .filter_map(|index| identify(index).map(|id| (index, id)))
                .collect()
        });' \
     '        *kept = Some(
            dedupe_indices(indices)
                .into_iter()
                .filter_map(|index| identify(index).map(|id| (index, id)))
                .collect(),
        );
        let list = kept.get_or_insert_with(Vec::new);'
plant p17

# P18 (round 4, item B; re-anchored in round 7 and in round 10 to the CardId
# sample - same mutation, unwrap_or_default() has no Default on CardId): the
# first build keeps a card that cannot be identified - Basalt's `if g.ok()`
# filter of telemetry.py 279 gone, the unidentifiable card enters the kept list
# with the Index fallback identity and then sits in every sample with its index
# and its figures.
echo "== P18: the first build keeps a card that cannot be identified =="
edit '                .filter_map(|index| identify(index).map(|id| (index, id)))' \
     '                .map(|index| (index, identify(index).unwrap_or(CardId::Index)))'
plant p18

# P19 (round 5, item 8): the slab adjustment of psutil's `calculate_avail_vmem`
# (psutil 7.2.2 psutil/_pslinux.py 302) is dropped. The golden's
# `slab_counts_on_the_watermark` case is the watermark path with SReclaimable
# 400000 kB, so without the adjustment ram_used changes and
# avail_vmem_matches_psutil_on_every_fixture_case fails; the SReclaimable-0
# cases cannot see the difference.
echo "== P19: the slab adjustment is gone =="
edit '    avail += slab_reclaimable * 2 - slab_reclaimable.min(twice_watermark);' \
     '    let _ = slab_reclaimable; // P19: the slab adjustment is gone'
plant p19

# P20 (round 5, item 7): the percent is computed from the integer tick delta
# again, converting only at the end - the pre-round-5 arithmetic. psutil
# converts each field before differencing (psutil 7.2.2 psutil/_pslinux.py
# 509-512), so at the big-base goldens the tie lands the other way and
# cpu_percent_matches_psutil_on_the_big_base_cases fails (0.2 where psutil
# answers 0.3).
echo "== P20: the CPU percent comes from integer ticks again =="
edit 'let delta = u64_to_f64(after) / CLOCK_TICKS - u64_to_f64(before) / CLOCK_TICKS;' \
     'let delta = u64_to_f64(after.saturating_sub(before));'
plant p20

# P21 (round 7, item 1a): the list is rebuilt whenever the call lists indices
# that differ from the kept ones - round 6's bug: a call listing another order
# samples in that order, and a card the first build dropped returns as soon as
# it identifies later. Basalt builds `self.gpus` once (telemetry.py 279).
echo "== P21: KeptCards rebuilds when the indices differ =="
edit '        let list = kept.get_or_insert_with(|| {
            dedupe_indices(indices)
                .into_iter()
                .filter_map(|index| identify(index).map(|id| (index, id)))
                .collect()
        });' \
     '        if kept.as_ref().is_none_or(|list| list.iter().map(|(index, _)| *index).ne(indices.iter().copied())) {
            *kept = Some(
                dedupe_indices(indices)
                    .into_iter()
                    .filter_map(|index| identify(index).map(|id| (index, id)))
                    .collect(),
            );
        }
        let list = kept.get_or_insert_with(Vec::new);'
plant p21

# P22 (round 7, item 1b; re-anchored in round 9 to the Option-identity sample
# and in round 10 to the CardId sample - same mutation): a sample reads by
# index instead of by kept identity - identify(index) runs again at each
# sample, so after NVML renumbers its devices over a lost GPU the live device
# under the dead card's index is read into the dead card's place, where
# Basalt's kept pair (telemetry.py 279) shows every figure None
# (telemetry.py 329-331).
echo "== P22: a sample reads by index, not by kept identity =="
edit '            .map(|(index, id)| match read(*index, id) {' \
     '            .map(|(index, _id)| match read(*index, &identify(*index).unwrap_or(CardId::Index)) {'
plant p22

# P23 (round 7, item 3): the `cpu cores` sum without the u64 widening - a corrupt
# cpuinfo with two `physical id`s at 4294967295 overflows the u32 add; psutil's
# Python sum cannot overflow (psutil 7.2.2 psutil/_pslinux.py 600-602). In the
# debug profile the add panics, which nextest reports as a FAIL, not a crash.
echo "== P23: the cores sum back in u32 =="
edit '    let total: u64 = mapping.values().copied().map(u64::from).sum();
    u32::try_from(total).ok().filter(|total| *total != 0)' \
     '    let total: u32 = mapping.values().sum();
    if total != 0 { Some(total) } else { None }'
plant p23

# P24 (round 8, item 1): the sample filters on the raw call list again - round
# 7's bug: an empty call list keeps card 0 (dedupe_indices, Basalt's `gpu_indices
# or [0]`, telemetry.py 279) but then the raw `[]` filters it out of every
# sample. kept_cards_with_no_indices_sample_card_zero fails.
echo "== P24: the sample filters on the raw indices again =="
edit '            .filter(|(index, _)| wanted.contains(index))' \
     '            .filter(|(index, _)| indices.contains(index))'
plant p24

# P25 (round 9, item 1; re-anchored in round 10 to the CardId sample - same
# mutation): the build drops a card that opened but has neither identity - it
# keeps no CardId::Index - where Basalt keeps every card whose handle opened
# (telemetry.py 80-83, 92-93, 279 never ask NVML for a UUID), so such a card
# would be dropped forever here.
# a_card_with_neither_identity_falls_back_to_its_index and
# a_card_without_a_readable_uuid_is_kept_and_sampled_by_index fail.
echo "== P25: the build drops a card with neither identity =="
edit '                .filter_map(|index| identify(index).map(|id| (index, id)))' \
     '                .filter_map(|index| identify(index).filter(|id| !matches!(id, CardId::Index)).map(|id| (index, id)))'
plant p25

# P26 (round 10, item 4): the build stores CardId::Index instead of the
# CardId::Bus it was given - the identify closure of read_nvml is behind the
# nvml feature and cannot be planted in the default-feature run, so the plant
# corrupts the stored identity in KeptCards, where the same decision lands: a
# card whose UUID failed but whose PCI bus id read is kept as if it had neither
# identity, so every later sample looks it up by index - and after NVML
# renumbers, the index answers another card.
# a_card_without_a_uuid_is_found_again_by_its_bus_id fails.
echo "== P26: the build stores Index instead of the kept Bus identity =="
edit '                .filter_map(|index| identify(index).map(|id| (index, id)))' \
     '                .filter_map(|index| identify(index).map(|id| (index, if matches!(id, CardId::Bus(_)) { CardId::Index } else { id })))'
plant p26

# P27 (round 11, item 4): choose_id drops the bus arm - a card whose UUID
# failed but whose PCI bus id read is identified by its index, so every later
# sample looks it up by index and after NVML renumbers the index answers
# another card. The read_nvml identify closure is behind the nvml feature and
# runs only with a GPU, so the choice is planted where it now lives, in the
# pure choose_id: choose_id_prefers_uuid_then_bus_then_index fails.
echo "== P27: choose_id drops the bus arm =="
edit '        (None, Some(bus)) => CardId::Bus(bus),' '        (None, Some(_)) => CardId::Index,'
plant p27

FINAL_MD5=$(md5sum "$CS" | cut -d' ' -f1)
echo "md5 orig  : $BASE_MD5"
echo "md5 final : $FINAL_MD5"
[ "$BASE_MD5" = "$FINAL_MD5" ] && echo "md5 OK: file restored" || { echo "md5 MISMATCH"; exit 1; }
[ -z "$NOT_CAUGHT" ] || { echo "NOT CAUGHT:$NOT_CAUGHT"; exit 1; }
# A clean run leaves no snapshot behind; the EXIT trap no longer has to restore.
rm "$ORIG"
trap - EXIT
echo "snapshot removed: $ORIG"
