#!/usr/bin/env bash
# TM4 plants: each one breaks the code a specific assertion guards and runs
# that test. Every plant run is judged by the integrator rule of 2026-12-11
# (run_test below is that rule): a failed build, a run that ran no tests, or a
# non-zero exit with no `FAIL [` line naming a test is a SCRIPT ERROR (exit 2);
# the plant is CAUGHT only when at least one `FAIL [` line names a failing
# test; a zero nextest exit means the plant survived. A sed that changes
# nothing never counts as caught - it is a SCRIPT ERROR too. The md5 of every
# planted file is checked at the end.
#
#   crates/flowtilla-server/tests/data/totals_tm4/plants.sh <plant>
#   plant: p1 .. p17 | all | md5
#
# Snapshots: target/plants/*.orig are taken FRESH from the working file at the
# start of every run, and a run restores only from the snapshot it made in
# that same run. A snapshot that is already present when a run starts is
# stale - older than the working file and possibly a planted file, so
# restoring from it could silently revert newer edits: the run prints a SCRIPT
# ERROR and exits 2 until it is deleted. A run that ends clean deletes its
# snapshots. restore() touches every restored file: a cp keeps the snapshot's
# older mtime and cargo could then test the planted build. `all` exports
# TM4_PLANTS_RUN=1, so its pN sub-invocations are ONE run sharing its
# snapshots, and `all` deletes them at its own clean end.
#
# Plain cargo nextest - the repository is public, so no guard, no wrapper, no
# local path lives in this script; the runner of the plants wraps THE WHOLE
# script in the lane guard and the memory cap.
set -u
cd "$(dirname "$0")/../../../../.." || exit 1

T=crates/flowtilla-server/src/telemetry/totals.rs
P=crates/flowtilla-server/src/routes/pricing.rs
BK=target/plants
ORIG_T=$BK/totals.rs.orig
ORIG_P=$BK/pricing.rs.orig
SURVIVED=0
PLANT=${1:-}
mkdir -p "$BK"

# Fresh copies of the CURRENT working files, taken at the start of a run; the
# caller has already refused a snapshot left over from an earlier run.
backup() {
    local pair cur orig
    for pair in "$T:$ORIG_T" "$P:$ORIG_P"; do
        cur=${pair%%:*}
        orig=${pair#*:}
        cp "$cur" "$orig" || exit 1
    done
}

# A snapshot present at a run's start predates this run and is never restored
# from: it is older than the working file and may BE a planted file, so
# restoring from it would silently revert newer edits.
stale_check() {
    if [ -f "$ORIG_T" ] || [ -f "$ORIG_P" ]; then
        echo "SCRIPT ERROR: stale snapshot in $BK ($ORIG_T or $ORIG_P); compare it with the source and delete it"
        exit 2
    fi
}

restore() {
    # touch after the cp: a cp keeps the snapshot's older mtime and cargo
    # could then skip the rebuild and test the planted build.
    if [ -f "$ORIG_T" ]; then cp "$ORIG_T" "$T" && touch "$T"; fi
    if [ -f "$ORIG_P" ]; then cp "$ORIG_P" "$P" && touch "$P"; fi
    return 0
}

# A pN run outside `all` (TM4_PLANTS_RUN unset) is a run of its own: fresh
# snapshots or a refusal. Under `all` the snapshots belong to the run that
# started it, which made them and deletes them at its clean end.
solo() {
    if [ -n "${TM4_PLANTS_RUN:-}" ]; then return 0; fi
    stale_check
    backup
}

md5check() {
    local ok=0 a b pair cur orig
    for pair in "$T:$ORIG_T" "$P:$ORIG_P"; do
        cur=${pair%%:*}
        orig=${pair#*:}
        if [ ! -f "$orig" ]; then
            echo "$cur has no $orig to compare with"
            ok=1
            continue
        fi
        a=$(md5sum "$cur" | cut -d' ' -f1)
        b=$(md5sum "$orig" | cut -d' ' -f1)
        if [ "$a" != "$b" ]; then ok=1; fi
        echo "$cur md5=$a $([ "$a" = "$b" ] && echo '== original (OK)' || echo "DIFFERS from $b")"
    done
    return $ok
}

# run_test <test function name> <plant label>: the integrator rule of
# 2026-12-11, judged ONLY this way. 0 = CAUGHT (a `FAIL [` line names a failing
# test); 1 = the plant survived (nextest exited 0); a failed build, a run with
# no `N tests run` summary, or a non-zero exit with no FAIL line is a SCRIPT
# ERROR: restore and exit 2. $name is a test FUNCTION name, so the -E
# test(/.../) filter on it is the right one.
run_test() {
    local name=$1 label=$2 out rc
    out=$(cargo nextest run --retries 0 -p flowtilla-server -E "test(/$name/)" 2>&1)
    rc=$?
    printf '%s\n' "$out" | grep -E "Summary|error|FAIL " | tail -6
    if printf '%s\n' "$out" | grep -qE 'could not compile|^error\[E|^error: could not'; then
        echo "SCRIPT ERROR: $label did not compile"
        restore
        exit 2
    fi
    if ! printf '%s\n' "$out" | grep -qE 'Summary .* [1-9][0-9]*(/[0-9]+)? tests? run' ||
       printf '%s\n' "$out" | grep -q 'no tests to run'; then
        echo "SCRIPT ERROR: $label ran no tests"
        restore
        exit 2
    fi
    if [ "$rc" -eq 0 ]; then
        echo "PLANT SURVIVED: nextest exited 0 - $name passed with the code broken"
        return 1
    fi
    if ! printf '%s\n' "$out" | grep -qE '^[[:space:]]+FAIL \['; then
        echo "SCRIPT ERROR: $label exited $rc with no named failing test"
        restore
        exit 2
    fi
    echo "$label caught by:"
    printf '%s\n' "$out" | grep -E '^[[:space:]]+FAIL \[' | sort -u
    return 0
}

plant_t() { # <sed expr> <test function name> - a plant in totals.rs
    solo
    echo "=== PLANT $PLANT totals.rs: sed $1"
    local before
    before=$(md5sum "$T" | cut -d' ' -f1)
    if ! sed -i "$1" "$T"; then
        echo "SCRIPT ERROR: $PLANT the sed expression did not apply"
        restore
        exit 2
    fi
    if [ "$before" = "$(md5sum "$T" | cut -d' ' -f1)" ]; then
        echo "SCRIPT ERROR: $PLANT changed nothing in $T - the anchor did not match"
        restore
        exit 2
    fi
    run_test "$2" "$PLANT" || SURVIVED=1
    echo "=== restoring $T"
    restore
    return 0
}

plant_p() { # <sed expr> <test function name> - a plant in pricing.rs
    solo
    echo "=== PLANT $PLANT pricing.rs: sed $1"
    local before
    before=$(md5sum "$P" | cut -d' ' -f1)
    if ! sed -i "$1" "$P"; then
        echo "SCRIPT ERROR: $PLANT the sed expression did not apply"
        restore
        exit 2
    fi
    if [ "$before" = "$(md5sum "$P" | cut -d' ' -f1)" ]; then
        echo "SCRIPT ERROR: $PLANT changed nothing in $P - the anchor did not match"
        restore
        exit 2
    fi
    run_test "$2" "$PLANT" || SURVIVED=1
    echo "=== restoring $P"
    restore
    return 0
}

case "${1:-}" in
    # p1: the writer's indent - the golden bytes fail
    p1) plant_t 's/&"  "\.repeat(level + 1)/\&"    ".repeat(level + 1)/g' the_rust_writer_produces_the_python_bytes ;;
    # p2: the rename becomes a copy - overwriting a read-only file fails
    p2) plant_t 's|fs::rename(&tmp, path)|fs::copy(\&tmp, path).map(\|_\| ())|' a_temp_and_rename_overwrite_replaces_even_a_read_only_file ;;
    # p3: a bool counts as a number in the merge
    p3) plant_t 's%Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => false,%Value::Bool(_) => true,\n        Value::Null | Value::String(_) | Value::Array(_) | Value::Object(_) => false,%' a_bool_is_not_a_number ;;
    # p4: the reset no longer moves
    p4) plant_t 's|fs::rename(path, \&prev_path)?;|let _ = \&prev_path;|' reset_moves_the_file_to_prev_json ;;
    # p5: the slug keeps non-ASCII letters
    p5) plant_t "s/c.is_ascii() \&\& (c.is_ascii_alphanumeric() || \*c == '\.')/c.is_ascii()/" the_slug_rule_is_the_python_s ;;
    # p6: the cost divides by a thousand
    p6) plant_t 's|(fresh_part + hit_part + out_part) / 1e6|(fresh_part + hit_part + out_part) / 1e3|' totals_cost_is_the_python_float ;;
    # p7: the route re-reads the file instead of the live state - the NaN file
    # behind a good state zeros the counters the answer must keep
    p7) plant_t 's|pub fn set_prices(\&mut self, req: \&Value) -> Result<Value, String> {|pub fn set_prices(\&mut self, req: \&Value) -> Result<Value, String> {\n        if let Some(p) = \&self.path {\n            let m = totals_load_file(p);\n            self.prompt = m.get("prompt").cloned().unwrap_or(Value::from(0));\n        }|' the_routes_answer_what_the_python_handler_answers ;;
    # p8: set_prices without the single owner - one op per field, an await
    # between them: two requests interleave and no reply shows its own pair
    p8) plant_p 's|match state\.set_prices(Value::Object(fields))\.await {|let mut last = state.set_prices(Value::Object(fields.clone())).await;\n    for (k, v) in \&fields {\n        let mut one = serde_json::Map::new();\n        one.insert(k.clone(), v.clone());\n        last = state.set_prices(Value::Object(one)).await;\n    }\n    match last {|' fifty_concurrent_pricing_posts ;;
    # p9: the reset leaves requests unchanged - the reset golden fails
    p9) plant_t 's|self\.requests = Value::from(0);||' a_reset_zeroes_the_counters_requests_and_since ;;
    # p10: `broken` never set - the once-only stop fails
    p10) plant_t 's|self\.broken = true;||' a_broken_write_stops_further_writes_once ;;
    # p11: the reset leaves `since` at the value the load brought in - the
    # reset test's `since == now` (and not the loaded 1500000000) fails
    p11) plant_t 's|^        self\.since = now;$|        let _ = now;|' a_reset_zeroes_the_counters_requests_and_since ;;
    # p12: the CLI's VALUE is dropped and only its flag's name is remembered -
    # the start-up load answers the file's price where the golden has the CLI's
    p12) plant_t 's|Some(given\[0\].unwrap_or(0.0)),|Some(0.0),|; s|Some(given\[1\].unwrap_or(0.0)),|Some(0.0),|; s|^                given\[2\],$|                None,|; s|^                given\[3\],$|                None,|' the_start_up_load_matches_the_python_state ;;
    # p13: the start-up load saves - the file's bytes and mtime move
    p13) plant_t 's|^        state$|        state.save();\n        state|' a_load_never_writes_the_file ;;
    # p14: the lenient read is a no-op - a file with one non-finite counter is
    # a first start again, and the counters Python kept are zeroed
    p14) plant_t 's|^fn lenient_non_finite(raw: &\[u8\]) -> Vec<u8> {|fn lenient_non_finite(raw: \&\[u8\]) -> Vec<u8> {\n    return raw.to_vec();|' a_non_finite_counter_does_not_wipe_the_file ;;
    # p15: create_temp swallows the create error - a read-only directory's
    # PermissionDenied comes back as "no free temp name"
    p15) plant_t 's|^            Err(e) => return Err(e),$|            Err(_) => continue,|' a_write_that_cannot_create_its_temp_leaves_the_directory_untouched ;;
    # p16: the save runs on the runtime thread instead of the blocking pool
    p16) plant_t 's@match tokio::task::spawn_blocking(move || op(owned))\.await @match Ok::<_, std::io::Error>(op(owned)) @' the_owner_saves_on_the_blocking_pool ;;
    # p17: the writer spells a float with six decimals - the round trip of the
    # 17-significant-digit values the item-1 goldens pin fails
    p17) plant_t 's@out\.push_str(&pyfmt::repr(f));@out.push_str(\&format!("{f:.6}"));@' a_python_written_file_round_trips_byte_for_byte ;;
    all)
        stale_check
        # One run: the snapshots are made here, fresh, and the pN
        # sub-invocations see TM4_PLANTS_RUN and keep them for their own
        # restores; `all` deletes them at the end of the clean run.
        export TM4_PLANTS_RUN=1
        backup
        # Each plant is its own invocation: exit 1 means the plant survived,
        # exit 2 is a SCRIPT ERROR and stops everything; the loop carries both
        # up to this one.
        rc=0
        for plant in p1 p2 p3 p4 p5 p6 p7 p8 p9 p10 p11 p12 p13 p14 p15 p16 p17; do
            "$0" "$plant"
            sub=$?
            if [ "$sub" -eq 2 ]; then exit 2; fi
            if [ "$sub" -ne 0 ]; then rc=1; fi
        done
        if [ "$rc" -ne 0 ]; then
            echo "A PLANT SURVIVED: see the PLANT SURVIVED lines above"
            exit 1
        fi
        ;;
    md5) md5check ;;
    *) echo "usage: plants.sh p1|...|p17|all|md5"; exit 2 ;;
esac

if [ "$SURVIVED" -ne 0 ]; then
    echo "A PLANT SURVIVED: see the PLANT SURVIVED lines above"
    exit 1
fi
md5check || exit 1
# A clean end deletes the run's snapshots: a leftover .orig would only be the
# next run's stale-snapshot refusal. A pN run under `all` keeps them for the
# run that made them.
case "${1:-}" in
    all) rm -f "$ORIG_T" "$ORIG_P" ;;
    p1|p2|p3|p4|p5|p6|p7|p8|p9|p10|p11|p12|p13|p14|p15|p16|p17)
        if [ -z "${TM4_PLANTS_RUN:-}" ]; then rm -f "$ORIG_T" "$ORIG_P"; fi
        ;;
esac