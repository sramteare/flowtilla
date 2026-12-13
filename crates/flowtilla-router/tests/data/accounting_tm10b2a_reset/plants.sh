#!/usr/bin/env bash
# TM10b-2a fix run R (lane A) plants: one per assertion of
# crates/flowtilla-router/tests/accounting_tm10b2a_reset.rs. Each plant breaks
# the code its assertion guards, runs the test file, sees the NAMED test FAIL,
# then restores the file from the copy taken before the first plant; the md5 of
# the touched file is checked at the end. Every plant touches
# crates/flowtilla-router/src/schedule.rs. The script calls plain `cargo
# nextest` - the whole script is run through the guard and the test-slot token
# (rules file).
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

SCHED=crates/flowtilla-router/src/schedule.rs
BACKUP=target/plants
FILTER='binary(/accounting_tm10b2a_reset/)'

mkdir -p "$BACKUP" || exit 1
cp "$SCHED" "$BACKUP/accounting_tm10b2a_reset_schedule.orig" || exit 1
SCHED_MD5=$(md5sum "$SCHED" | cut -d' ' -f1)

restore() {
    cp "$BACKUP/accounting_tm10b2a_reset_schedule.orig" "$SCHED" || return 1
}

apply() {
    local file=$1 old=$2 new=$3 expected=$4
    python3 - "$file" "$old" "$new" "$expected" <<'PY'
import sys

path, old, new, expected = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
with open(path) as handle:
    text = handle.read()
found = text.count(old)
if found != expected:
    sys.exit(f"expected {expected} occurrences of the old text, found {found}")
with open(path, "w") as handle:
    handle.write(text.replace(old, new))
PY
}

plant() {
    local name=$1 expected=$2 file=$3 old=$4 new=$5 count=$6
    restore || return 1
    if ! apply "$file" "$old" "$new" "$count"; then
        echo "PLANT $name: APPLY FAILED"
        restore
        return 1
    fi
    local out
    out=$(cargo nextest run --retries 0 -p flowtilla-router -E "$FILTER" 2>&1)
    if ! printf '%s\n' "$out" | grep -qE '[1-9][0-9]* tests run'; then
        echo "PLANT $name: SCRIPT ERROR - no nextest Summary with tests run"
        printf '%s\n' "$out" | tail -n 20
        restore
        return 1
    fi
    if printf '%s\n' "$out" | grep -q "FAIL.*$expected"; then
        echo "PLANT $name: FAILED as expected - $(printf '%s\n' "$out" | grep -E '[0-9]+ tests run')"
        printf '%s\n' "$out" | grep -A 3 "panicked at"
    else
        echo "PLANT $name: DID NOT FAIL - $expected still passed"
        printf '%s\n' "$out" | grep -E 'Summary|tests run'
        restore
        return 1
    fi
    restore
}

FAILED=0

# b: the count is zeroed when the reset BEGINS - the old order, before the file's
# outcome is known (`basalt @ 0db0a4faa serve/handler.py` 737-742 resets the file
# first and zeroes only when it did not raise).
plant p_zero_at_totals_reset \
    an_ok_reset_zeroes_the_count_and_the_next_request_is_one_again \
    "$SCHED" \
    $'    let name = entry.name.clone();\n    // A reset already runs: the lock serializes them, so this one queues.' \
    $'    let name = entry.name.clone();\n    if let Some(entry) = core.models.get_mut(&model) {\n        entry.requests_done = 0;\n    }\n    // A reset already runs: the lock serializes them, so this one queues.' \
    1 || FAILED=1

# c (ok): a summary stored while a reset is pending is numbered and emitted at
# once, instead of waiting on the outcome.
plant p_number_while_pending \
    a_summary_stored_mid_reset_emits_nothing_until_an_ok_outcome_numbers_it_one \
    "$SCHED" \
    'let pending = core.totals_resets.contains_key(&model);' \
    'let pending = false;' \
    1 || FAILED=1

# c (failed): a failed outcome drops the held settles instead of numbering them
# from N+1.
plant p_failed_outcome_drops_the_held \
    a_summary_stored_mid_reset_emits_nothing_until_a_failed_outcome_numbers_it_next \
    "$SCHED" \
    $'        let Some(entry) = core.models.get_mut(&model) else {\n            continue;\n        };\n        entry.requests_done += 1;' \
    $'        if !ok {\n            continue;\n        }\n        let Some(entry) = core.models.get_mut(&model) else {\n            continue;\n        };\n        entry.requests_done += 1;' \
    1 || FAILED=1

# d: a second reset is emitted at once instead of queueing behind the first (the
# lock serializes them, `basalt @ 0db0a4faa serve/handler.py` 737).
plant p_no_queueing \
    a_second_reset_queues_behind_the_first_and_comes_out_with_the_outcome \
    "$SCHED" \
    $'    if let Some(state) = core.totals_resets.get_mut(&model) {\n        state.queued.push_back(ticket);\n        return effects;\n    }' \
    $'    if core.totals_resets.contains_key(&model) {\n        effects.push(Effect::TotalsReset {\n            model: name.clone(),\n            ticket,\n        });\n        return effects;\n    }' \
    1 || FAILED=1

# e: an ended reset stays in the books, so a late outcome for its ticket is
# applied to it instead of being ignored.
plant p_late_outcome_applied \
    the_sweep_ends_a_pending_reset_as_failed_and_a_late_outcome_is_ignored \
    "$SCHED" \
    'let Some(mut state) = core.totals_resets.remove(&model) else {' \
    'let Some(mut state) = core.totals_resets.get(&model).cloned() else {' \
    1 || FAILED=1

# f (M1): the accounted generation is the one the request was SERVED on (the
# turn's grant), not the replica's generation now (`basalt @ 0db0a4faa
# serve/service.py` 1265-1270 reads `engine.gen` when it looks). The served
# generation is no longer read anywhere on this path, so the break leaves the
# accounted generation empty where the replica's newer one stands.
plant p_served_generation_instead_of_current \
    a_stale_lease_summary_carries_the_replicas_generation_now \
    "$SCHED" \
    $'    let generation = core.replicas.get(&replica).and_then(|at| replica_generation(&at.state));' \
    $'    let generation = core.turns.get(&turn).and_then(|entry| match &entry.state {\n        TurnState::Running { generation, .. } => Some(*generation),\n        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => None,\n    });' \
    1 || FAILED=1

# a: a FAILED outcome zeroes the count anyway.
plant p_failed_still_zeroes \
    a_failed_reset_keeps_the_count_and_the_next_request_takes_the_next_number \
    "$SCHED" \
    $'    if ok {\n        if let Some(entry) = core.models.get_mut(&model) {\n            entry.requests_done = 0;\n        }\n    }' \
    $'    if true {\n        if let Some(entry) = core.models.get_mut(&model) {\n            entry.requests_done = 0;\n        }\n    }' \
    1 || FAILED=1

# h: a held settle whose record the history cap already evicted is skipped - not
# numbered, not accounted - although Python books every settled request
# (`basalt @ 0db0a4faa serve/service.py` 2303-2309).
plant p_skip_on_eviction \
    every_settle_of_one_pending_reset_is_accounted_even_whose_record_the_cap_evicted \
    "$SCHED" \
    $'        let Some(entry) = core.models.get_mut(&model) else {\n            continue;\n        };\n        entry.requests_done += 1;' \
    $'        if !core\n            .history\n            .get(&model)\n            .is_some_and(|records| records.iter().any(|record| record.turn == settle.turn))\n        {\n            continue;\n        }\n        let Some(entry) = core.models.get_mut(&model) else {\n            continue;\n        };\n        entry.requests_done += 1;' \
    1 || FAILED=1

# g: an unknown model's reset answers the route's wait silently.
plant p_reset_unknown_silent \
    a_totals_reset_for_an_unknown_model_still_emits_its_ticket_and_leaves_no_state \
    "$SCHED" \
    $'        effects.push(Effect::TotalsReset {\n            model: String::new(),\n            ticket,\n        });\n        return effects;' \
    $'        return effects;' \
    1 || FAILED=1

# i (F-router step 1): the sweep no longer re-arms the pending resets'
# deadlines - on_totals_reset folded the reset's bound into next_deadline once,
# behind an earlier deadline, and nothing re-arms it once that earlier
# deadline's Tick ran and the queue drained.
plant p_no_rearm \
    the_sweep_rearms_a_pending_reset_when_an_earlier_deadline_fires_first \
    "$SCHED" \
    $'    if let Some(at) = core.totals_resets.values().map(|state| state.running.1).min() {\n        core.next_deadline = Some(match core.next_deadline {\n            Some(now_at) if now_at > now => now_at.min(at),\n            _ => at,\n        });\n    }\n    effects' \
    $'    effects' \
    1 || FAILED=1

# j (F-router step 2): a turn already held is held again on a duplicate report,
# so a turn whose record the cap evicted is numbered twice although Python
# writes one row per finished request (`basalt @ 0db0a4faa serve/service.py` 2325).
plant p_no_dedupe \
    a_turn_reported_twice_during_one_pending_reset_is_numbered_once \
    "$SCHED" \
    $'        if state.held.iter().any(|held| held.turn == turn) {\n            return;\n        }\n        state.held.push_back(HeldSettle { turn, replica, summary });' \
    $'        state.held.push_back(HeldSettle { turn, replica, summary });' \
    1 || FAILED=1

# The G-router additions: the H1 plant runs the actor binary's own filter, and
# its binary holds ONE test, whose Summary reads "1 test run" - so this runner
# takes the filter as an argument and its tests-run grep accepts both numbers.
plant_bin() {
    local name=$1 expected=$2 filter=$3 file=$4 old=$5 new=$6 count=$7
    restore || return 1
    if ! apply "$file" "$old" "$new" "$count"; then
        echo "PLANT $name: APPLY FAILED"
        restore
        return 1
    fi
    local out
    out=$(cargo nextest run --retries 0 -p flowtilla-router -E "$filter" 2>&1)
    if ! printf '%s\n' "$out" | grep -qE '[1-9][0-9]* tests? run'; then
        echo "PLANT $name: SCRIPT ERROR - no nextest Summary with tests run"
        printf '%s\n' "$out" | tail -n 20
        restore
        return 1
    fi
    if printf '%s\n' "$out" | grep -q "FAIL.*$expected"; then
        echo "PLANT $name: FAILED as expected - $(printf '%s\n' "$out" | grep -E '[0-9]+ tests? run')"
        printf '%s\n' "$out" | grep -A 3 "panicked at"
    else
        echo "PLANT $name: DID NOT FAIL - $expected still passed"
        printf '%s\n' "$out" | grep -E 'Summary|tests run'
        restore
        return 1
    fi
    restore
}

# k (H1, G-router): the plain min fold is back at on_totals_reset - a passed
# deadline is kept instead of replaced. Since the actor's park rule keeps a
# passed deadline while a reset is pending the actor test no longer needs the
# fold, so the Driver test of the fold's own output is the one that bites.
plant_bin p_plain_min_fold_at_on_totals_reset \
    a_reset_that_starts_replaces_a_passed_deadline \
    'binary(/accounting_tm10b2a_reset/)' \
    "$SCHED" \
    $'    core.next_deadline = Some(match core.next_deadline {\n        Some(now_at) if now_at > now => now_at.min(at),\n        _ => at,\n    });\n    effects.push(Effect::TotalsReset { model: name, ticket });' \
    $'    core.next_deadline = Some(core.next_deadline.map_or(at, |now_at| now_at.min(at)));\n    effects.push(Effect::TotalsReset { model: name, ticket });' \
    1 || FAILED=1

# l (L3, G-router): the new guard is removed - a duplicate report for an evicted
# held turn pushes a history row again.
plant p_duplicate_pushes_a_row_for_an_evicted_turn \
    a_duplicate_report_for_an_evicted_turn_pushes_no_history_row \
    "$SCHED" \
    $'                let held = core\n                    .totals_resets\n                    .get(&model)\n                    .is_some_and(|state| state.held.iter().any(|held| held.turn == turn));\n                if !held {' \
    $'                if true {' \
    1 || FAILED=1

FINAL_SCHED_MD5=$(md5sum "$SCHED" | cut -d' ' -f1)
echo "md5 schedule.rs: $SCHED_MD5 -> $FINAL_SCHED_MD5"
if [[ "$FINAL_SCHED_MD5" != "$SCHED_MD5" ]]; then
    echo "PLANTS: MD5 MISMATCH - a file was not restored"
    exit 1
fi
if [[ $FAILED -ne 0 ]]; then
    echo "PLANTS: at least one plant did not fail as expected"
    exit 1
fi
echo "PLANTS: every plant failed as expected and the file is restored"