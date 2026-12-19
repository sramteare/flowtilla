#!/usr/bin/env bash
# TM10b-1 G2 plants: one per assertion group of
# crates/flowtilla-router/tests/views_tm10b_telemetry.rs. Each plant breaks the
# code its assertion guards, runs the test file, sees it FAIL, then restores
# `views.rs` from the copy taken before the first plant; the md5 of the file is
# checked at the end. The script calls plain `cargo nextest` - the whole script
# is run through the guard (rules file).
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

SRC=crates/flowtilla-router/src/views.rs
BACKUP=target/plants/views_tm10b.orig
FILTER='binary(/views_tm10b_telemetry/)'

mkdir -p target/plants || exit 1
cp "$SRC" "$BACKUP" || exit 1
ORIG_MD5=$(md5sum "$SRC" | cut -d' ' -f1)

apply() {
    python3 - "$SRC" "$2" "$3" <<'PY'
import sys

path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
with open(path) as handle:
    text = handle.read()
found = text.count(old)
if found != 1:
    sys.exit(f"expected exactly 1 occurrence of the old text, found {found}")
with open(path, "w") as handle:
    handle.write(text.replace(old, new))
PY
}

plant() {
    local name=$1 expected=$2 old=$3 new=$4
    cp "$BACKUP" "$SRC" || return 1
    if ! apply "$name" "$old" "$new"; then
        echo "PLANT $name: APPLY FAILED"
        cp "$BACKUP" "$SRC"
        return 1
    fi
    local out
    out=$(cargo nextest run --retries 0 -p flowtilla-router -E "$FILTER" 2>&1)
    if ! printf '%s\n' "$out" | grep -qE '[1-9][0-9]* tests run'; then
        echo "PLANT $name: SCRIPT ERROR - no nextest Summary with tests run"
        printf '%s\n' "$out" | tail -n 20
        cp "$BACKUP" "$SRC"
        return 1
    fi
    if printf '%s\n' "$out" | grep -q "FAIL.*$expected"; then
        echo "PLANT $name: FAILED as expected - $(printf '%s\n' "$out" | grep -E '[0-9]+ tests run')"
    else
        echo "PLANT $name: DID NOT FAIL - $expected still passed"
        printf '%s\n' "$out" | grep -E 'Summary|tests run'
        cp "$BACKUP" "$SRC"
        return 1
    fi
    cp "$BACKUP" "$SRC"
}

plant pool_flag_forced_false \
    models_come_in_map_order_with_pool_flags_and_replica_order \
    'pool: entry.pool,' \
    'pool: false,'

plant replicas_reversed \
    models_come_in_map_order_with_pool_flags_and_replica_order \
'                let replicas = entry
                    .replicas
                    .iter()
                    .filter_map(|replica| {' \
'                let replicas = entry
                    .replicas
                    .iter()
                    .rev()
                    .filter_map(|replica| {'

plant resident_generation_none \
    generation_stands_with_the_engine_and_is_none_while_cold \
    'let generation = replica_generation(&standing.state);' \
    'let generation = None;'

plant waking_answers_none \
    loading_says_the_kind_of_load_under_way \
    'ReplicaState::Waking { .. } => Some(LoadKind::Wake),' \
    'ReplicaState::Waking { .. } => None,'

plant holds_filter_applied \
    the_queue_answers_every_queued_turn_in_order_with_its_waited \
'                let TurnState::Queued { at, .. } = &turn.state else {
                    return None;
                };' \
'                let TurnState::Queued { at, .. } = &turn.state else {
                    return None;
                };
                if !turn.holds {
                    return None;
                }'

plant waited_zero \
    the_queue_answers_every_queued_turn_in_order_with_its_waited \
    'waited: now.saturating_duration_since(*at),' \
    'waited: now.saturating_duration_since(now),'

plant swap_waiting_read_from_swap \
    the_swap_answers_the_queues_length_now_and_its_own_elapsed \
    'waiting: core.queue.len(),' \
    'waiting: swap.waiting,'

plant elapsed_zero \
    the_swap_answers_the_queues_length_now_and_its_own_elapsed \
    'elapsed: now.saturating_duration_since(swap.since),' \
    'elapsed: std::time::Duration::ZERO,'

# --- TM10b-1 G2 round 1: one plant per compared field of the goldens test
# (crates/flowtilla-router/tests/views_tm10b_goldens.rs), run against that
# test file; each must FAIL it with N > 0, then `views.rs` is restored from the
# same backup and the md5 checked at the end.
FILTER_G='binary(/views_tm10b_goldens/)'

plant_g() {
    local name=$1 expected=$2 old=$3 new=$4
    cp "$BACKUP" "$SRC" || return 1
    if ! apply "$name" "$old" "$new"; then
        echo "PLANT $name: APPLY FAILED"
        cp "$BACKUP" "$SRC"
        return 1
    fi
    local out
    out=$(cargo nextest run --retries 0 -p flowtilla-router -E "$FILTER_G" 2>&1)
    if ! printf '%s\n' "$out" | grep -qE '[1-9][0-9]* tests run'; then
        echo "PLANT $name: SCRIPT ERROR - no nextest Summary with tests run"
        printf '%s\n' "$out" | tail -n 20
        cp "$BACKUP" "$SRC"
        return 1
    fi
    if printf '%s\n' "$out" | grep -q "FAIL.*$expected"; then
        echo "PLANT $name: FAILED as expected - $(printf '%s\n' "$out" | grep -E '[0-9]+ tests run')"
    else
        echo "PLANT $name: DID NOT FAIL - $expected still passed"
        printf '%s\n' "$out" | grep -E 'Summary|tests run'
        cp "$BACKUP" "$SRC"
        return 1
    fi
    cp "$BACKUP" "$SRC"
}

plant_g goldens_swap_waiting_from_swap \
    every_golden_matches_the_view \
    'waiting: core.queue.len(),' \
    'waiting: swap.waiting,'

plant_g goldens_replicas_reversed \
    every_golden_matches_the_view \
'                let replicas = entry
                    .replicas
                    .iter()
                    .filter_map(|replica| {' \
'                let replicas = entry
                    .replicas
                    .iter()
                    .rev()
                    .filter_map(|replica| {'

plant_g goldens_queue_drops_non_holding \
    every_golden_matches_the_view \
'                let TurnState::Queued { at, .. } = &turn.state else {
                    return None;
                };' \
'                let TurnState::Queued { at, .. } = &turn.state else {
                    return None;
                };
                if !turn.holds {
                    return None;
                }'

plant_g goldens_elapsed_zero \
    every_golden_matches_the_view \
    'elapsed: now.saturating_duration_since(swap.since),' \
    'elapsed: std::time::Duration::ZERO,'

plant_g goldens_from_always_none \
    every_golden_matches_the_view \
'                from: swap
                    .from
                    .and_then(|from| core.models.get(&from))
                    .map(|from| from.name.clone()),' \
'                from: None,'

# --- TM10b-1 G2 round 2: one plant per load-kind answer of the goldens test
# (views_tm10b_goldens.rs, case 09's per-member `load.kind`), on the goldens
# filter above; each must FAIL it with N > 0, then `views.rs` is restored from
# the same backup and the md5 checked at the end.

plant_g goldens_loading_answers_the_other_kind \
    every_golden_matches_the_view \
'ReplicaState::Loading { kind, .. } => Some(*kind),' \
'ReplicaState::Loading { kind, .. } => Some(match kind { LoadKind::Weights => LoadKind::Wake, LoadKind::Wake => LoadKind::Weights }),'

plant_g goldens_waking_answers_weights \
    every_golden_matches_the_view \
'ReplicaState::Waking { .. } => Some(LoadKind::Wake),' \
'ReplicaState::Waking { .. } => Some(LoadKind::Weights),'

plant_g goldens_every_load_answers_none \
    every_golden_matches_the_view \
'ReplicaState::Loading { kind, .. } => Some(*kind),
                            ReplicaState::Waking { .. } => Some(LoadKind::Wake),' \
'ReplicaState::Loading { .. } => None,
                            ReplicaState::Waking { .. } => None,'

cp "$BACKUP" "$SRC"
FINAL_MD5=$(md5sum "$SRC" | cut -d' ' -f1)
if [ "$ORIG_MD5" != "$FINAL_MD5" ]; then
    echo "MD5 MISMATCH: $ORIG_MD5 != $FINAL_MD5"
    exit 1
fi
echo "ALL 16 PLANTS DONE; $SRC restored, md5 $FINAL_MD5"