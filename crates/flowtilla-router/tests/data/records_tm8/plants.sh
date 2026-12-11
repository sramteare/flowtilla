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
# Round 6 - one plant per new or changed assertion:
#
#   P-n  turn.rs's no-`Done` branch stores `0` again instead of the guard's
#       `delivered` - Python's `n` (`serve/service.py` 2285-2336). The record
#       tests that name the count fail: the rows read 0 where Python's `n`
#       stands.
#   P-trail  turn.rs's `end_now` skips the trailing-`Done` read (Python's
#       `gen.close()` drain, `serve/service.py` 2108). The disconnect test
#       fails: its row keeps no milliseconds.
#   P-trailmut  turn.rs's `with_trailing_done` also overwrites
#       `output_tokens` with the `Done`'s completion count. The disconnect
#       test fails: the row reads 5 where Python's `n` is 3.
#   P-reused0  records.rs's `figures_of_done` puts back the `> 0` rule, so a
#       `Done` with 0 reused stores null where Python's row keeps 0
#       (`serve/service.py` 2329). `row_matches_every_golden` fails: the
#       `no_first_token` case reads null where the Python row carries 0.
#   P-keyorder  records.rs's `row` inserts the `slot` key after `time`,
#       against the Python literal's key order (`serve/service.py`
#       2325-2336). `row_matches_every_golden` fails on the serialized text.
#
# Round 7 - one plant per new or changed assertion:
#
#   P-err-trail  turn.rs's `end_now` drops the `NoEnd::Disconnect` clause of
#       the trailing-`Done` read, so it waits the read again after an engine
#       `Error`. The server test
#       `an_engine_error_answers_without_waiting_for_a_trailing_done` fails:
#       the collect waits the full `TRAIL_READ` for a `Done` the failed
#       engine never sends.
#   P-nodone-map  records.rs's `figures_without_done` stores 0 instead of
#       Python's `n` (`serve/service.py` 2285-2336). `row_matches_every_
#       golden` fails: the `no_done_disconnect` case reads 0 where the
#       Python row carries 3.
#   (Round 7 moved two anchors: P-trail now plants the `&& matches!(no_end,
#   NoEnd::Disconnect)` condition, and P-n plants the `self.delivered`
#   argument `record_summary`'s no-`Done` arm hands to `figures_without_done`.)
#
# Round 8 - one plant for the new assertion:
#
#   P-trail-n  the rows harness's `figures_of_done` call (inside the test file,
#       `tests/records_tm8_rows.rs`) passes the DONE's `generated` as
#       `output_tokens` instead of Python's `n` (`serve/service.py` 2280,
#       2284-2286, 2329 - the trailing Done fills the figures but never
#       overwrites `n`). `the_trailing_done_disconnect_keeps_n_not_the_dones_
#       generated` fails: the row reads 5 where the delivered n is 2.
#       `row_matches_every_golden` fails too: `normal_stop` reads 9 where its
#       row carries 7.
#
# Round 9 - one plant for the new assertion:
#
#   P-done-n  turn.rs's `record_summary` `Some(end)` arm puts
#       `end.usage.completion_tokens` back as `figures_of_done`'s LAST
#       argument - the row's `output_tokens` - instead of the guard's
#       `delivered`. Python's `output_tokens` is `n`, the tokens its loop
#       emitted (`n += 1` per emitted token, `serve/service.py` 2224, 2329),
#       which a stop string, hidden reasoning or a cut leaves below the
#       engine's count; the `Done`'s own count is `generated` (2330), the
#       figure `decode_tok_s` divides. The new server test
#       `a_done_after_fewer_deltas_than_generated_stores_the_emitted_count`
#       fails: the row reads 5 where 2 deltas went out.
#
# Round 10 - one plant for the new assertion:
#
#   P-tokens-len  turn.rs's `record_summary` `None =>` arm drops
#       `.or(self.prompt_len)`, so a token-id prompt - counted by the client,
#       never reported through a `Counted` (`waits_for_count`) - stores 0 on a
#       no-`Done` record where Python stores `len(ids)` (`serve/service.py`
#       2302, 2650-2655). The new server test
#       `a_token_prompt_that_ends_without_a_done_stores_its_length` fails: the
#       row reads 0 where the prompt's length is 5.
#       (Round 10 moved one anchor: P-nodone now plants the `unwrap_or` of the
#       arm's `self.counted.or(self.prompt_len)` chain, the line round 10
#       rewrote; its test still fails on the 1.)
#
# Each plant: copy the file to target/plants/tm8/<name>.orig first, apply
# with sed, run the test, restore with cp, `touch` the restored file (a cp
# keeps the snapshot's older mtime and cargo may then skip the rebuild), and
# verify the md5 at the end. The snapshots are taken FRESH from the working
# files at the start of every run: a snapshot already present when the script
# starts is older than the working file, so the script refuses with a SCRIPT
# ERROR rather than restore onto a stale snapshot. The repo is public, so
# this script calls plain `cargo nextest run` and names no local path; the
# operator runs the whole script through the run guard. git is never used to
# undo a plant.
#
# Judging (round 5 rule). Every plant run is captured to
# target/plants/tm8/<plant>.log and judged by ONE `judge` function, given the
# log and the cargo exit code:
#   - the build failed (the log contains `could not compile`, a line
#     starting `error[E`, or `error: could not`): "SCRIPT ERROR: <plant>
#     did not compile", restore, exit 2.
#   - no tests ran (no `Summary ... N tests run` line with N > 0, or the
#     log says "no tests to run"): "SCRIPT ERROR: <plant> ran no tests",
#     restore, exit 2.
#   - the tests passed (exit 0): "<plant> NOT CAUGHT", counted.
#   - otherwise the plant is caught only if the log has at least one
#     `    FAIL [ ... ]` line (a named failing test): "<plant> caught by:"
#     followed by those FAIL lines. A nonzero exit with no FAIL line is a
#     SCRIPT ERROR: restore, exit 2.
#   - the anchor did not match: a sed that changes nothing (the file's md5
#     is unchanged after the plant): "SCRIPT ERROR: <plant> sed matched
#     nothing", restore, exit 2. It is never "caught".
# A baseline runs every run_* once, unplanted, into
# target/plants/tm8/base-<name>.log first; each must exit 0 and show N > 0
# tests run, or the script prints a SCRIPT ERROR and exits 2. At the end
# the script restores every file and checks each md5 against its starting
# value, then exits 1 if any plant was NOT CAUGHT and 0 if all were caught.
set -u

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$D/../../../../..
RECORDS=$ROOT/crates/flowtilla-router/src/records.rs
SCHEDULE=$ROOT/crates/flowtilla-router/src/schedule.rs
TURN=$ROOT/crates/flowtilla-server/src/routes/turn.rs
CHAT=$ROOT/crates/flowtilla-server/src/routes/chat.rs
ROWS=$ROOT/crates/flowtilla-router/tests/records_tm8_rows.rs
PLANTS=$ROOT/target/plants/tm8

# A snapshot present at the start of a run is older than the working file:
# restoring from it would silently revert newer edits. Refuse, never reuse.
for SNAP in "$PLANTS/records.rs.tm8.orig" "$PLANTS/schedule.rs.tm8.orig" \
    "$PLANTS/turn.rs.tm8.orig" "$PLANTS/chat.rs.tm8_path.orig" \
    "$PLANTS/records_tm8_rows.rs.tm8.orig"; do
    if [ -e "$SNAP" ]; then
        echo "SCRIPT ERROR: stale snapshot $SNAP; compare it with the source and delete it"
        exit 2
    fi
done

mkdir -p "$PLANTS"
cp "$RECORDS" "$PLANTS/records.rs.tm8.orig"
cp "$SCHEDULE" "$PLANTS/schedule.rs.tm8.orig"
cp "$TURN" "$PLANTS/turn.rs.tm8.orig"
cp "$CHAT" "$PLANTS/chat.rs.tm8_path.orig"
cp "$ROWS" "$PLANTS/records_tm8_rows.rs.tm8.orig"

BEFORE_RECORDS=$(md5sum "$RECORDS" | cut -d" " -f1)
BEFORE_SCHEDULE=$(md5sum "$SCHEDULE" | cut -d" " -f1)
BEFORE_TURN=$(md5sum "$TURN" | cut -d" " -f1)
BEFORE_CHAT=$(md5sum "$CHAT" | cut -d" " -f1)
BEFORE_ROWS=$(md5sum "$ROWS" | cut -d" " -f1)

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

run_keeps_n() {
    cargo nextest run -p flowtilla-server --lib keeps_n
}

run_err_trail() {
    cargo nextest run -p flowtilla-server --lib \
        an_engine_error_answers_without_waiting_for_a_trailing_done
}

run_done_n() {
    cargo nextest run -p flowtilla-server --lib \
        a_done_after_fewer_deltas_than_generated_stores_the_emitted_count
}

run_tokens_len() {
    cargo nextest run -p flowtilla-server --lib \
        a_token_prompt_that_ends_without_a_done_stores_its_length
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

restore() {
    # `touch` after every `cp`: a copy keeps the snapshot's older mtime and
    # cargo may then skip the rebuild and test the planted build.
    cp "$PLANTS/records.rs.tm8.orig" "$RECORDS"
    touch "$RECORDS"
    cp "$PLANTS/schedule.rs.tm8.orig" "$SCHEDULE"
    touch "$SCHEDULE"
    cp "$PLANTS/turn.rs.tm8.orig" "$TURN"
    touch "$TURN"
    cp "$PLANTS/chat.rs.tm8_path.orig" "$CHAT"
    touch "$CHAT"
    cp "$PLANTS/records_tm8_rows.rs.tm8.orig" "$ROWS"
    touch "$ROWS"
}

judge() { # $1 plant name, $2 log file, $3 cargo exit code
    if grep -qE 'could not compile|^error\[E|^error: could not' "$2"; then echo "SCRIPT ERROR: $1 did not compile"; restore; exit 2; fi
    if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$2" || grep -q 'no tests to run' "$2"; then echo "SCRIPT ERROR: $1 ran no tests"; restore; exit 2; fi
    if [ "$3" -eq 0 ]; then echo "$1 NOT CAUGHT"; NOT_CAUGHT="$NOT_CAUGHT $1"; return; fi
    if ! grep -qE '^\s+FAIL \[' "$2"; then echo "SCRIPT ERROR: $1 failed with no named test"; restore; exit 2; fi
    echo "$1 caught by:"; grep -E '^\s+FAIL \[' "$2" | sort -u
}

NOT_CAUGHT=""

# Baseline: every run_* once, unplanted. Each must exit 0 and show N > 0
# tests run; anything else is a SCRIPT ERROR and exits 2.
baseline() { # $1 log suffix, $2 run function
    "$2" > "$PLANTS/base-$1.log" 2>&1
    if [ $? -ne 0 ]; then
        echo "SCRIPT ERROR: baseline $2 exited nonzero"
        restore
        exit 2
    fi
    if ! grep -qE 'Summary .* [1-9][0-9]* tests? run' "$PLANTS/base-$1.log" || grep -q 'no tests to run' "$PLANTS/base-$1.log"; then
        echo "SCRIPT ERROR: baseline $2 ran no tests"
        restore
        exit 2
    fi
    grep -E 'Summary .* [0-9]+ tests? run' "$PLANTS/base-$1.log" | sed "s/^/  baseline $2: /"
}

echo "== baseline: every run_* once, unplanted =="
baseline rows run_rows
baseline store run_store
baseline server run_server
baseline path run_path
baseline counted run_counted
baseline nodone run_nodone
baseline done_usage run_done_usage
baseline keeps_n run_keeps_n
baseline err_trail run_err_trail
baseline done_n run_done_n
baseline tokens_len run_tokens_len
baseline stale run_stale
baseline dup run_dup
baseline kind run_kind

echo "== P1: duration rounded to 2 places =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i "s/duration_s: py_round((times.ended - times.started).as_secs_f64(), 1)/duration_s: py_round((times.ended - times.started).as_secs_f64(), 2)/" "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P1 sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p1.log" 2>&1; judge P1 "$PLANTS/p1.log" $?
restore

echo "== P2: rows oldest first =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i "s/^        \.rev()$//" "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P2 sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p2.log" 2>&1; judge P2 "$PLANTS/p2.log" $?
restore

echo "== P3: the record's ttft measured from arrived =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i "s/\.map(|first| py_round((first - times.started).as_secs_f64(), 2)),/.map(|first| py_round((first - times.arrived).as_secs_f64(), 2)),/" "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P3 sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p3.log" 2>&1; judge P3 "$PLANTS/p3.log" $?
restore

echo "== P4: the route passes None again =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i "s/request_ended(self.turn, self.replica, sub.generation, Some(summary))/request_ended(self.turn, self.replica, sub.generation, None)/" "$TURN"
sed -i "s/request_ended(turn, replica, sub.generation, Some(summary))/request_ended(turn, replica, sub.generation, None)/" "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P4 sed matched nothing"; restore; exit 2; }
run_server > "$PLANTS/p4.log" 2>&1; judge P4 "$PLANTS/p4.log" $?
restore

echo "== P5: decode_tok_s without the n and guard =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i "s/summary.output_tokens != 0 && generated != 0 && decode_ms != 0.0/generated != 0 \&\& decode_ms != 0.0/" "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P5 sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p5.log" 2>&1; judge P5 "$PLANTS/p5.log" $?
restore

echo "== P-stale: store_ended_summary drops the lease check =="
B=$(md5sum "$SCHEDULE" | cut -d" " -f1)
sed -i '/^    if kind != TurnKind::Request {$/,/^    if failed {$/ s/^    if running {$/    if false {/' "$SCHEDULE"
[ "$(md5sum "$SCHEDULE" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-stale sed matched nothing"; restore; exit 2; }
run_stale > "$PLANTS/p-stale.log" 2>&1; judge P-stale "$PLANTS/p-stale.log" $?
restore

echo "== P-dup: attach_or_push_record attaches unconditionally =="
B=$(md5sum "$SCHEDULE" | cut -d" " -f1)
sed -i 's/records\[at\]\.summary\.is_none()/true/' "$SCHEDULE"
[ "$(md5sum "$SCHEDULE" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-dup sed matched nothing"; restore; exit 2; }
run_dup > "$PLANTS/p-dup.log" 2>&1; judge P-dup "$PLANTS/p-dup.log" $?
restore

echo "== P-kind: store_ended_summary drops the kind check =="
B=$(md5sum "$SCHEDULE" | cut -d" " -f1)
sed -i 's/^    if kind != TurnKind::Request {$/    if false {/' "$SCHEDULE"
[ "$(md5sum "$SCHEDULE" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-kind sed matched nothing"; restore; exit 2; }
run_kind > "$PLANTS/p-kind.log" 2>&1; judge P-kind "$PLANTS/p-kind.log" $?
restore

echo "== P-finish: Cancel maps to the API's word =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i 's/FinishReason::Cancel => "cancel",/FinishReason::Cancel => "stop",/' "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-finish sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p-finish.log" 2>&1; judge P-finish "$PLANTS/p-finish.log" $?
restore

echo "== P-path: path() returns route() =="
B=$(md5sum "$CHAT" | cut -d" " -f1)
sed -i 's|^        "/v1/chat/completions"$|        self.route()|' "$CHAT"
[ "$(md5sum "$CHAT" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-path sed matched nothing"; restore; exit 2; }
run_path > "$PLANTS/p-path.log" 2>&1; judge P-path "$PLANTS/p-path.log" $?
restore

echo "== P-seen: the min drops the reused tokens =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i 's/prompt_tokens.min(reused.unwrap_or(0).saturating_add(read))/prompt_tokens.min(read)/' "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-seen sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p-seen.log" 2>&1; judge P-seen "$PLANTS/p-seen.log" $?
restore

echo "== P-round: py_round rounds with an f64 round =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i 's|let text = format!("{value:.digits$}");|let scale = 10f64.powi(digits as i32); let text = format!("{}", (value * scale).round() / scale);|' "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-round sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p-round.log" 2>&1; judge P-round "$PLANTS/p-round.log" $?
restore

echo "== P-counted: the events drop the Counted prompt count =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/guard.counted = Some(\*prompt_tokens);/guard.counted = None;/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-counted sed matched nothing"; restore; exit 2; }
run_counted > "$PLANTS/p-counted.log" 2>&1; judge P-counted "$PLANTS/p-counted.log" $?
restore

echo "== Round 3 - one plant per new or changed assertion =="

echo "== P-nodone: the no-Done branch defaults to 1, not 0 =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/prompt_tokens_seen(self.counted.or(self.prompt_len).unwrap_or(0), &finish, None, None),/prompt_tokens_seen(self.counted.or(self.prompt_len).unwrap_or(1), \&finish, None, None),/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-nodone sed matched nothing"; restore; exit 2; }
run_nodone > "$PLANTS/p-nodone.log" 2>&1; judge P-nodone "$PLANTS/p-nodone.log" $?
restore

echo "== P-done: the with-Done branch reads the Counted default, not the Done's usage =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/prompt_tokens_seen(end.usage.prompt_tokens, &finish, Some(end.usage.cached_tokens), None),/prompt_tokens_seen(self.counted.unwrap_or(0), \&finish, Some(end.usage.cached_tokens), None),/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-done sed matched nothing"; restore; exit 2; }
run_done_usage > "$PLANTS/p-done.log" 2>&1; judge P-done "$PLANTS/p-done.log" $?
restore

echo "== Round 6 - one plant per new or changed assertion =="

echo "== P-n: the no-Done branch stores 0, not the guard's delivered n =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/^                self\.delivered,$/                0,/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-n sed matched nothing"; restore; exit 2; }
run_keeps_n > "$PLANTS/p-n.log" 2>&1; judge P-n "$PLANTS/p-n.log" $?
restore

echo "== P-trail: end_now skips the trailing-Done read =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/if self.end.is_none() && released && matches!(no_end, NoEnd::Disconnect) {/if false \&\& self.end.is_none() \&\& released \&\& matches!(no_end, NoEnd::Disconnect) {/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-trail sed matched nothing"; restore; exit 2; }
run_keeps_n > "$PLANTS/p-trail.log" 2>&1; judge P-trail "$PLANTS/p-trail.log" $?
restore

echo "== P-trailmut: with_trailing_done also overwrites output_tokens =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/    summary.prompt_tokens = figures.prompt_tokens_seen;/    summary.output_tokens = end.usage.completion_tokens;\n    summary.prompt_tokens = figures.prompt_tokens_seen;/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-trailmut sed matched nothing"; restore; exit 2; }
run_keeps_n > "$PLANTS/p-trailmut.log" 2>&1; judge P-trailmut "$PLANTS/p-trailmut.log" $?
restore

echo "== P-reused0: figures_of_done puts back the > 0 rule for reused =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i 's/        reused: Some(cached_tokens),/        reused: (cached_tokens > 0).then_some(cached_tokens),/' "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-reused0 sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p-reused0.log" 2>&1; judge P-reused0 "$PLANTS/p-reused0.log" $?
restore

echo "== P-keyorder: row inserts slot after time, against the literal's order =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i -z 's#row.insert("slot".to_string(), summary.slot.map_or(Value::Null, Value::from));\n    row.insert("time".to_string(), Value::from(summary.started_unix_s));#row.insert("time".to_string(), Value::from(summary.started_unix_s));\n    row.insert("slot".to_string(), summary.slot.map_or(Value::Null, Value::from));#' "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-keyorder sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p-keyorder.log" 2>&1; judge P-keyorder "$PLANTS/p-keyorder.log" $?
restore

echo "== Round 7 - one plant per new or changed assertion =="

echo "== P-err-trail: end_now reads the trailing Done after an engine Error too =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/if self.end.is_none() && released && matches!(no_end, NoEnd::Disconnect) {/if self.end.is_none() \&\& released {/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-err-trail sed matched nothing"; restore; exit 2; }
run_err_trail > "$PLANTS/p-err-trail.log" 2>&1; judge P-err-trail "$PLANTS/p-err-trail.log" $?
restore

echo "== P-nodone-map: figures_without_done stores 0, not Python's n =="
B=$(md5sum "$RECORDS" | cut -d" " -f1)
sed -i -z 's/        reused: None,\n        output_tokens,/        reused: None,\n        output_tokens: 0,/' "$RECORDS"
[ "$(md5sum "$RECORDS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-nodone-map sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p-nodone-map.log" 2>&1; judge P-nodone-map "$PLANTS/p-nodone-map.log" $?
restore

echo "== Round 8 - one plant for the new assertion =="

echo "== P-trail-n: the harness hands the DONE's generated as output_tokens =="
B=$(md5sum "$ROWS" | cut -d" " -f1)
sed -i -z 's/                    decode_ms,\n                    output_tokens,\n                )/                    decode_ms,\n                    opt_num(\&last["generated"]).unwrap_or(0),\n                )/' "$ROWS"
[ "$(md5sum "$ROWS" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-trail-n sed matched nothing"; restore; exit 2; }
run_rows > "$PLANTS/p-trail-n.log" 2>&1; judge P-trail-n "$PLANTS/p-trail-n.log" $?
restore

echo "== Round 9 - one plant for the new assertion =="

echo "== P-done-n: record_summary's Some(end) arm hands the Done's count as output_tokens =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/^                    self\.delivered,$/                    end.usage.completion_tokens,/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-done-n sed matched nothing"; restore; exit 2; }
run_done_n > "$PLANTS/p-done-n.log" 2>&1; judge P-done-n "$PLANTS/p-done-n.log" $?
restore

echo "== Round 10 - one plant for the new assertion =="

echo "== P-tokens-len: the no-Done arm drops the token prompt's own length =="
B=$(md5sum "$TURN" | cut -d" " -f1)
sed -i 's/self.counted.or(self.prompt_len).unwrap_or(0)/self.counted.unwrap_or(0)/' "$TURN"
[ "$(md5sum "$TURN" | cut -d" " -f1)" != "$B" ] || { echo "SCRIPT ERROR: P-tokens-len sed matched nothing"; restore; exit 2; }
run_tokens_len > "$PLANTS/p-tokens-len.log" 2>&1; judge P-tokens-len "$PLANTS/p-tokens-len.log" $?
restore

AFTER_RECORDS=$(md5sum "$RECORDS" | cut -d" " -f1)
AFTER_SCHEDULE=$(md5sum "$SCHEDULE" | cut -d" " -f1)
AFTER_TURN=$(md5sum "$TURN" | cut -d" " -f1)
AFTER_CHAT=$(md5sum "$CHAT" | cut -d" " -f1)
AFTER_ROWS=$(md5sum "$ROWS" | cut -d" " -f1)
if [ "$BEFORE_RECORDS" != "$AFTER_RECORDS" ] || [ "$BEFORE_SCHEDULE" != "$AFTER_SCHEDULE" ] || [ "$BEFORE_TURN" != "$AFTER_TURN" ] || [ "$BEFORE_CHAT" != "$AFTER_CHAT" ] || [ "$BEFORE_ROWS" != "$AFTER_ROWS" ]; then
    echo "MD5 MISMATCH after restore:"
    echo "  records: $BEFORE_RECORDS != $AFTER_RECORDS"
    echo "  schedule: $BEFORE_SCHEDULE != $AFTER_SCHEDULE"
    echo "  turn:    $BEFORE_TURN != $AFTER_TURN"
    echo "  chat:    $BEFORE_CHAT != $AFTER_CHAT"
    echo "  rows:    $BEFORE_ROWS != $AFTER_ROWS"
    exit 1
fi
echo "restored, md5 matches:"
echo "  records:  $AFTER_RECORDS"
echo "  schedule: $AFTER_SCHEDULE"
echo "  turn:     $AFTER_TURN"
echo "  chat:     $AFTER_CHAT"
echo "  rows:     $AFTER_ROWS"
[ -n "$NOT_CAUGHT" ] && { echo "NOT CAUGHT:$NOT_CAUGHT"; exit 1; }
# A clean run leaves no snapshot behind: the next run must take it fresh.
rm -f "$PLANTS"/records.rs.tm8.orig "$PLANTS"/schedule.rs.tm8.orig \
    "$PLANTS"/turn.rs.tm8.orig "$PLANTS"/chat.rs.tm8_path.orig \
    "$PLANTS"/records_tm8_rows.rs.tm8.orig
exit 0
