#!/usr/bin/env bash
# TM10b-2a P1b plants: one per assertion of
# crates/flowtilla-router/tests/accounting_tm10b2a.rs. Each plant breaks the
# code its assertion guards, runs the test file, sees it FAIL, then restores
# the broken file from the copy taken before the first plant; the md5 of each
# touched file is checked at the end. `p_number_from_turn` touches
# src/records.rs (the rendering the golden checks) and the rest touch
# src/schedule.rs. The script calls plain `cargo nextest` - the whole script
# is run through the guard (rules file).
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

SCHED=crates/flowtilla-router/src/schedule.rs
RECORDS=crates/flowtilla-router/src/records.rs
BACKUP=target/plants
FILTER='binary(/accounting_tm10b2a/)'

mkdir -p "$BACKUP" || exit 1
cp "$SCHED" "$BACKUP/accounting_tm10b2a_schedule.orig" || exit 1
cp "$RECORDS" "$BACKUP/accounting_tm10b2a_records.orig" || exit 1
SCHED_MD5=$(md5sum "$SCHED" | cut -d' ' -f1)
RECORDS_MD5=$(md5sum "$RECORDS" | cut -d' ' -f1)

restore() {
    cp "$BACKUP/accounting_tm10b2a_schedule.orig" "$SCHED" || return 1
    cp "$BACKUP/accounting_tm10b2a_records.orig" "$RECORDS" || return 1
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

# g: the rows render the turn's number even where a number stands.
plant p_number_from_turn \
    g_a_number_renders_the_rows_id_the_way_python_pads_it \
    "$RECORDS" \
    'record.number().unwrap_or_else(|| record.turn_no())' \
    'record.turn_no()' \
    1 || FAILED=1

# b: the number is the turn's id, not the accounted counter.
plant p_no_counter \
    b_a_late_summary_moves_its_record_to_the_back_so_order_is_number_order \
    "$SCHED" \
    'let number = entry.requests_done;' \
    'let number = turn.0;' \
    2 || FAILED=1

# b: the record is attached in place, never moved to the back.
plant p_no_move \
    b_a_late_summary_moves_its_record_to_the_back_so_order_is_number_order \
    "$SCHED" \
    'records.push_back(record);' \
    'records.insert(at, record);' \
    1 || FAILED=1

# c: a Failed turn's summary is numbered although it stores nothing.
plant p_number_unstored \
    c_a_request_that_never_ran_takes_no_number \
    "$SCHED" \
    'if failed {' \
    'if failed && false {' \
    1 || FAILED=1

# d: the counter restarts at one, ignoring the seeded count.
plant p_no_seed \
    d_a_seeded_counter_numbers_the_next_request_from_the_seed \
    "$SCHED" \
    'entry.requests_done += 1;' \
    'entry.requests_done = 1;' \
    2 || FAILED=1

# e: the reset keeps the counter instead of zeroing it.
plant p_reset_keeps_counter \
    e_a_totals_reset_restarts_the_counter_between_two_requests \
    "$SCHED" \
    'entry.requests_done = 0;' \
    'let _plant = entry.requests_done;' \
    1 || FAILED=1

# f: the reset of a model the core does not hold is silent.
plant p_reset_unknown_silent \
    f_a_totals_reset_for_an_unknown_model_still_emits_its_ticket \
    "$SCHED" \
    $'        effects.push(Effect::TotalsReset {\n            model: String::new(),\n            ticket,\n        });\n        return effects;' \
    $'        return effects;' \
    1 || FAILED=1

# h: the cap evicts from the back instead of the front.
plant p_cap_from_back \
    h_the_history_cap_drops_the_oldest_and_keeps_the_numbers_ascending \
    "$SCHED" \
    'records.pop_front();' \
    'records.pop_back();' \
    3 || FAILED=1

# i: the effect's generation is not the generation the request was served on.
plant p_generation_from_event_or_now \
    i_the_accounted_effect_carries_the_generations_generation \
    "$SCHED" \
    $'                TurnState::Running {\n                    replica, generation, ..\n                } => (Some(*replica), Some(*generation)),' \
    $'                TurnState::Running {\n                    replica, ..\n                } => (Some(*replica), None),' \
    1 || FAILED=1

# TM10b-2a P1b h2: the TM8 settle-order test, run against the TM8 test file.
# Same `plant` helper; the filter selects the records_tm8_store binary.
FILTER='binary(/records_tm8_store/)'

# h2-a: the record is attached in place, never moved to the back - the same
# break as `p_no_move` above (copy), against the renamed TM8 test, whose
# turns assertion expects the settle order [B, A]. It must FAIL.
plant p_tm8_attach_in_place \
    summaries_number_and_order_the_history_as_they_settle \
    "$SCHED" \
    'records.push_back(record);' \
    'records.insert(at, record);' \
    1 || FAILED=1

# h2-b: the rendered ids come from the turn's number, not the accounted
# counter - the same break as `p_number_from_turn` above - against the renamed
# TM8 test. The turns and summary assertions do not read records.rs, so it
# must FAIL on the ids assertion.
plant p_tm8_ids_from_turn \
    summaries_number_and_order_the_history_as_they_settle \
    "$RECORDS" \
    'record.number().unwrap_or_else(|| record.turn_no())' \
    'record.turn_no()' \
    1 || FAILED=1

FINAL_SCHED_MD5=$(md5sum "$SCHED" | cut -d' ' -f1)
FINAL_RECORDS_MD5=$(md5sum "$RECORDS" | cut -d' ' -f1)
echo "md5 schedule.rs: $SCHED_MD5 -> $FINAL_SCHED_MD5"
echo "md5 records.rs:  $RECORDS_MD5 -> $FINAL_RECORDS_MD5"
if [[ "$FINAL_SCHED_MD5" != "$SCHED_MD5" || "$FINAL_RECORDS_MD5" != "$RECORDS_MD5" ]]; then
    echo "PLANTS: MD5 MISMATCH - a file was not restored"
    exit 1
fi
if [[ $FAILED -ne 0 ]]; then
    echo "PLANTS: at least one plant did not fail as expected"
    exit 1
fi
echo "PLANTS: all eleven failed as expected and both files are restored"