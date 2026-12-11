#!/bin/sh
# TM8 plants - lane F, tests/records_tm8_rows.rs, tests/records_tm8_store.rs
# and the server test in routes/turn.rs.
#
# One plant per new or changed assertion:
#
#   P1  records.rs rounds the duration to 2 places instead of Python's 1
#       (`serve/service.py` 2327). `summary_of_rounds_like_python` fails: the
#       1.25 s edge reads 1.25 where the row owes 1.2.
#   P2  records.rs `rows` walks oldest first instead of `hist[::-1]`
#       (`serve/service.py` 1246). `rows_returns_the_golden_view_newest_first`
#       and `rows_takes_the_newest_first_at_most_shown_and_skips_summaryless`
#       fail: the order reverses.
#   P3  records.rs measures the record's ttft from `arrived` instead of
#       `started` (Python: the record's ttft is `ft - st["started"]`,
#       `serve/service.py` 2314, 2335, while the Prometheus ttft_s is
#       `ft - arrived`, 2321 - they differ). `summary_of_measures_from_started_
#       not_arrived` and `summary_of_rounds_like_python` fail.
#   P4  turn.rs passes `None` again at the `request_ended` calls. The server
#       test `a_streamed_chat_request_leaves_a_record_with_the_finish_and_the_
#       counts` fails: the record carries no summary.
#   P5  records.rs `row` computes `decode_tok_s` without the `n and` guard
#       (`serve/service.py` 2331). `row_matches_every_golden` fails: the `n_zero`
#       case reads 112.5 where the Python row carries None.
#   P-stale  schedule.rs's `store_ended_summary` drops its lease check (the
#       `if running` return), so a stale-lease summary for a turn that still
#       runs stores a record. `a_stale_generation_request_ended_stores_nothing_
#       until_the_real_end_stores_the_one_record` fails: the stale report's
#       summary is stored and the real end's is dropped, so the one record
#       carries the wrong summary.
#   P-dup  schedule.rs's `attach_or_push_record` attaches unconditionally
#       (the `is_none` guard gone), so a duplicate report overwrites the first
#       summary. `a_request_ended_twice_stores_one_record` fails: the record
#       carries the second report's summary, not the first's.
#   P-kind  schedule.rs's `store_ended_summary` drops its `kind == Request`
#       check, so a Load/preload turn's summary stores a row.
#       `a_preload_turns_request_ended_stores_no_record` fails: the preload
#       turn's end pushed a record.
#
#   (The round-1 P6/P7/P8 plants targeted the old `store_ended_summary`, which
#   round 3 rewrote into `store_ended_summary` + `attach_or_push_record`; their
#   assertions are now carried by P-stale, P-dup and P-kind above.)
#
# Round 2 - one plant per new or changed assertion:
#
#   P-finish  records.rs's `history_finish` maps Cancel to "stop", the API's
#       word. `history_finish_maps_every_finish_reason_to_the_rows_word` fails:
#       the table reads "stop" where the row owes "cancel".
#   P-path  chat.rs's `path` returns `route()` - the API's word, not the path.
#       `every_generating_route_leaves_a_record_with_its_normalized_path` fails:
#       the chat record carries "chat completions".
#   P-seen  records.rs's `prompt_tokens_seen` takes the min over `prompt_read`
#       alone, dropping the reused tokens. `prompt_tokens_seen_matches_every_
#       golden` fails: `cancel_mid_read` reads 5 where the Python's answer is 8.
#   P-round  records.rs's `py_round` rounds with an f64 round (ties away from
#       zero). `summary_of_rounds_like_python` and `row_matches_every_golden`
#       fail: 1.25 reads 1.3 and 0.125 reads 0.13 where the rows owe 1.2/0.12.
#   P-counted  turn.rs's events drop the engine's `Counted` prompt count.
#       `a_request_without_a_done_leaves_the_counted_prompt_tokens` fails: the
#       record reads 0 where the engine counted 7.
#
# Each plant: copy the file to target/plants/<name>.orig first, apply with
# sed, run the test, restore with cp, and verify the md5 at the end. The
# repo is public, so this script calls plain `cargo nextest run` and names no
# local path; the operator runs the whole script through the run guard. git
# is never used to undo a plant.
set -u

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$D/../../../../..
RECORDS=$ROOT/crates/flowtilla-router/src/records.rs
SCHEDULE=$ROOT/crates/flowtilla-router/src/schedule.rs
TURN=$ROOT/crates/flowtilla-server/src/routes/turn.rs
CHAT=$ROOT/crates/flowtilla-server/src/routes/chat.rs
PLANTS=$ROOT/target/plants

mkdir -p "$PLANTS"
cp "$RECORDS" "$PLANTS/records.rs.tm8.orig"
cp "$SCHEDULE" "$PLANTS/schedule.rs.tm8.orig"
cp "$TURN" "$PLANTS/turn.rs.tm8.orig"
cp "$CHAT" "$PLANTS/chat.rs.tm8_path.orig"

BEFORE_RECORDS=$(md5sum "$RECORDS" | cut -d" " -f1)
BEFORE_SCHEDULE=$(md5sum "$SCHEDULE" | cut -d" " -f1)
BEFORE_TURN=$(md5sum "$TURN" | cut -d" " -f1)
BEFORE_CHAT=$(md5sum "$CHAT" | cut -d" " -f1)

run_rows() {
    cargo nextest run -p flowtilla-router --test records_tm8_rows
}

run_store() {
    cargo nextest run -p flowtilla-router --test records_tm8_store
}

run_server() {
    cargo nextest run -p flowtilla-server --lib \
        a_streamed_chat_request_leaves_a_record_with_the_finish_and_the_counts
}

run_path() {
    cargo nextest run -p flowtilla-server --lib \
        every_generating_route_leaves_a_record_with_its_normalized_path
}

run_counted() {
    cargo nextest run -p flowtilla-server --lib \
        a_request_without_a_done_leaves_the_counted_prompt_tokens
}

run_nodone() {
    cargo nextest run -p flowtilla-server --lib \
        a_request_the_engine_fails_without_a_count_leaves_the_prompt_count_zero
}

run_done_usage() {
    cargo nextest run -p flowtilla-server --lib \
        a_done_with_a_usage_reports_its_prompt_count_and_reused
}

run_stale() {
    cargo nextest run -p flowtilla-router --test records_tm8_store \
        a_stale_generation_request_ended_stores_nothing_until_the_real_end_stores_the_one_record
}

run_dup() {
    cargo nextest run -p flowtilla-router --test records_tm8_store \
        a_request_ended_twice_stores_one_record
}

run_kind() {
    cargo nextest run -p flowtilla-router --test records_tm8_store \
        a_preload_turns_request_ended_stores_no_record
}

echo "== P1: duration rounded to 2 places =="
sed -i "s/duration_s: py_round((times.ended - times.started).as_secs_f64(), 1)/duration_s: py_round((times.ended - times.started).as_secs_f64(), 2)/" "$RECORDS"
if run_rows; then
    echo "P1: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P1: the tests FAILED as expected"
fi
cp "$PLANTS/records.rs.tm8.orig" "$RECORDS"

echo "== P2: rows oldest first =="
sed -i "s/^        \.rev()$//" "$RECORDS"
if run_rows; then
    echo "P2: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P2: the tests FAILED as expected"
fi
cp "$PLANTS/records.rs.tm8.orig" "$RECORDS"

echo "== P3: the record's ttft measured from arrived =="
sed -i "s/\.map(|first| py_round((first - times.started).as_secs_f64(), 2)),/.map(|first| py_round((first - times.arrived).as_secs_f64(), 2)),/" "$RECORDS"
if run_rows; then
    echo "P3: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P3: the tests FAILED as expected"
fi
cp "$PLANTS/records.rs.tm8.orig" "$RECORDS"

echo "== P4: the route passes None again =="
sed -i "s/request_ended(self.turn, self.replica, sub.generation, Some(summary))/request_ended(self.turn, self.replica, sub.generation, None)/" "$TURN"
sed -i "s/request_ended(turn, replica, sub.generation, Some(summary))/request_ended(turn, replica, sub.generation, None)/" "$TURN"
if run_server; then
    echo "P4: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P4: the tests FAILED as expected"
fi
cp "$PLANTS/turn.rs.tm8.orig" "$TURN"

echo "== P5: decode_tok_s without the n and guard =="
sed -i "s/summary.output_tokens != 0 && generated != 0 && decode_ms != 0.0/generated != 0 \&\& decode_ms != 0.0/" "$RECORDS"
if run_rows; then
    echo "P5: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P5: the tests FAILED as expected"
fi
cp "$PLANTS/records.rs.tm8.orig" "$RECORDS"

echo "== P-stale: store_ended_summary drops the lease check =="
sed -i '/^    if kind != TurnKind::Request {$/,/^    if failed {$/ s/^    if running {$/    if false {/' "$SCHEDULE"
if run_stale; then
    echo "P-stale: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-stale: the tests FAILED as expected"
fi
cp "$PLANTS/schedule.rs.tm8.orig" "$SCHEDULE"

echo "== P-dup: attach_or_push_record attaches unconditionally =="
sed -i 's/records\[at\]\.summary\.is_none()/true/' "$SCHEDULE"
if run_dup; then
    echo "P-dup: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-dup: the tests FAILED as expected"
fi
cp "$PLANTS/schedule.rs.tm8.orig" "$SCHEDULE"

echo "== P-kind: store_ended_summary drops the kind check =="
sed -i 's/^    if kind != TurnKind::Request {$/    if false {/' "$SCHEDULE"
if run_kind; then
    echo "P-kind: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-kind: the tests FAILED as expected"
fi
cp "$PLANTS/schedule.rs.tm8.orig" "$SCHEDULE"

echo "== P-finish: Cancel maps to the API's word =="
sed -i 's/FinishReason::Cancel => "cancel",/FinishReason::Cancel => "stop",/' "$RECORDS"
if run_rows; then
    echo "P-finish: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-finish: the tests FAILED as expected"
fi
cp "$PLANTS/records.rs.tm8.orig" "$RECORDS"

echo "== P-path: path() returns route() =="
sed -i 's|^        "/v1/chat/completions"$|        self.route()|' "$CHAT"
if run_path; then
    echo "P-path: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-path: the tests FAILED as expected"
fi
cp "$PLANTS/chat.rs.tm8_path.orig" "$CHAT"

echo "== P-seen: the min drops the reused tokens =="
sed -i 's/prompt_tokens.min(reused.unwrap_or(0).saturating_add(read))/prompt_tokens.min(read)/' "$RECORDS"
if run_rows; then
    echo "P-seen: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-seen: the tests FAILED as expected"
fi
cp "$PLANTS/records.rs.tm8.orig" "$RECORDS"

echo "== P-round: py_round rounds with an f64 round =="
sed -i 's|let text = format!("{value:.digits$}");|let scale = 10f64.powi(digits as i32); let text = format!("{}", (value * scale).round() / scale);|' "$RECORDS"
if run_rows; then
    echo "P-round: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-round: the tests FAILED as expected"
fi
cp "$PLANTS/records.rs.tm8.orig" "$RECORDS"

echo "== P-counted: the events drop the Counted prompt count =="
sed -i 's/guard.counted = Some(\*prompt_tokens);/guard.counted = None;/' "$TURN"
if run_counted; then
    echo "P-counted: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-counted: the tests FAILED as expected"
fi
cp "$PLANTS/turn.rs.tm8.orig" "$TURN"

echo "== Round 3 - one plant per new or changed assertion =="

echo "== P-nodone: the no-Done branch defaults to 1, not 0 =="
sed -i 's/prompt_tokens_seen(self.counted.unwrap_or(0), &finish, None, None),/prompt_tokens_seen(self.counted.unwrap_or(1), \&finish, None, None),/' "$TURN"
if run_nodone; then
    echo "P-nodone: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-nodone: the tests FAILED as expected"
fi
cp "$PLANTS/turn.rs.tm8.orig" "$TURN"

echo "== P-done: the with-Done branch reads the Counted default, not the Done's usage =="
sed -i 's/prompt_tokens_seen(end.usage.prompt_tokens, &finish, Some(end.usage.cached_tokens), None),/prompt_tokens_seen(self.counted.unwrap_or(0), \&finish, Some(end.usage.cached_tokens), None),/' "$TURN"
if run_done_usage; then
    echo "P-done: the tests PASSED - the plant did not break the assertion (BUG)"
else
    echo "P-done: the tests FAILED as expected"
fi
cp "$PLANTS/turn.rs.tm8.orig" "$TURN"

AFTER_RECORDS=$(md5sum "$RECORDS" | cut -d" " -f1)
AFTER_SCHEDULE=$(md5sum "$SCHEDULE" | cut -d" " -f1)
AFTER_TURN=$(md5sum "$TURN" | cut -d" " -f1)
AFTER_CHAT=$(md5sum "$CHAT" | cut -d" " -f1)
if [ "$BEFORE_RECORDS" != "$AFTER_RECORDS" ] || [ "$BEFORE_SCHEDULE" != "$AFTER_SCHEDULE" ] || [ "$BEFORE_TURN" != "$AFTER_TURN" ] || [ "$BEFORE_CHAT" != "$AFTER_CHAT" ]; then
    echo "MD5 MISMATCH after restore:"
    echo "  records:  $BEFORE_RECORDS != $AFTER_RECORDS"
    echo "  schedule: $BEFORE_SCHEDULE != $AFTER_SCHEDULE"
    echo "  turn:     $BEFORE_TURN != $AFTER_TURN"
    echo "  chat:     $BEFORE_CHAT != $AFTER_CHAT"
    exit 1
fi
echo "restored, md5 matches:"
echo "  records:  $AFTER_RECORDS"
echo "  schedule: $AFTER_SCHEDULE"
echo "  turn:     $AFTER_TURN"
echo "  chat:     $AFTER_CHAT"
