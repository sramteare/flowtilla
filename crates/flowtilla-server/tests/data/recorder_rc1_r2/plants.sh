#!/usr/bin/env bash
# RC1b-R2 plants: one per new assertion of this run.
#
# P1 breaks the store path's missing-tail resolution (the fallback pushes `..`
# raw again, the old behaviour), so both step-1 store tests fail. P2 skips the
# request-header redaction in the capture middleware, so the step-2 wire-path
# test fails. P3 renames the record's `req_body` field to `req_body_x`, so
# replay.py's `body_bytes` sends an empty body and the step-3 replay test
# fails.
#
# Each plant records the md5 of every file it touches, applies the break with
# sed, runs only the target test file, checks that more than 0 tests ran and
# that the named test(s) are among the FAILED lines, restores the files from
# the backup taken before the first plant, touches them and checks the md5
# matches again. `trap` restores on any exit. The script calls
# `CARGO_BUILD_JOBS=4 cargo test -p flowtilla-server --test <file>`, the run's
# only test command.
set -u

cd "$(dirname "$0")/../../../../../" || exit 1

STORE=crates/flowtilla-server/src/recorder/store.rs
CAPTURE=crates/flowtilla-server/src/recorder/capture.rs
RECORD=crates/flowtilla-server/src/recorder/record.rs
FILES="$STORE $CAPTURE $RECORD"

BACKUP=target/plants_rc1b_r2
mkdir -p "$BACKUP" || exit 1
for f in $FILES; do
    cp "$f" "$BACKUP/$(basename "$f").orig" || exit 1
done

declare -A MD5
for f in $FILES; do
    MD5[$f]=$(md5sum "$f" | cut -d' ' -f1)
done

restore_all() {
    local f rc=0
    for f in $FILES; do
        if ! cp "$BACKUP/$(basename "$f").orig" "$f"; then
            rc=1
        fi
        touch "$f"
    done
    return $rc
}
trap restore_all EXIT

FAILED=0
PLANTS_OK=0

# check_plant NAME TESTFILE NAMED_TEST...: run the one test file, check the
# summary shows more than 0 tests ran and every named test is FAILED.
check_plant() {
    local name=$1 testfile=$2
    shift 2
    local out summary passed failed total t
    out=$(CARGO_BUILD_JOBS=4 cargo test -p flowtilla-server --test "$testfile" 2>&1)
    summary=$(printf '%s\n' "$out" | grep -E '^test result:' | tail -n 1)
    if [[ -z "$summary" ]]; then
        echo "PLANT $name: SCRIPT ERROR - no test result summary"
        printf '%s\n' "$out" | tail -n 20
        return 1
    fi
    passed=$(printf '%s\n' "$summary" | sed -E 's/^test result: [A-Z]+\. ([0-9]+) passed;.*/\1/')
    failed=$(printf '%s\n' "$summary" | sed -E 's/^test result: [A-Z]+\. [0-9]+ passed; ([0-9]+) failed;.*/\1/')
    total=$((passed + failed))
    if [[ "$total" -eq 0 ]]; then
        echo "PLANT $name: SCRIPT ERROR - 0 tests ran"
        return 1
    fi
    for t in "$@"; do
        if ! printf '%s\n' "$out" | grep -qE "^test ${t} \.\.\. FAILED"; then
            echo "PLANT $name: $t did not FAIL ($summary)"
            return 1
        fi
    done
    echo "PLANT $name: named test(s) FAILED as expected ($summary)"
    return 0
}

# md5_of FILE: the file's md5.
md5_of() {
    md5sum "$1" | cut -d' ' -f1
}

# --- P1: the fallback pushes `..` raw again (the old behaviour) ---------------
echo "== P1: realpath pushes '..' raw again"
restore_all
MD5_BEFORE=$(md5_of "$STORE")
echo "P1 md5 before: $MD5_BEFORE ($STORE)"
if [[ $(grep -cF '            path.pop();' "$STORE") -ne 1 ]]; then
    echo "PLANT P1: APPLY FAILED - the pop line is not there as expected"
    FAILED=1
else
    sed -i 's/^            path\.pop();$/            path.push(\&name);/' "$STORE"
    # The planted line exists only after the sed (the file has no other
    # `path.push(&name);`), so this grep proves the sed landed.
    if [[ $(grep -cF '            path.push(&name);' "$STORE") -ne 1 ]]; then
        echo "PLANT P1: APPLY FAILED - the sed did not land"
        FAILED=1
    else
        touch "$STORE"
        if check_plant P1 recorder_rc1_store \
            a_dotdot_store_into_a_git_checkout_is_refused \
            realpath_matches_python_for_missing_tails; then
            PLANTS_OK=$((PLANTS_OK + 1))
        else
            FAILED=1
        fi
        restore_all
        AFTER=$(md5_of "$STORE")
        if [[ "$AFTER" == "$MD5_BEFORE" ]]; then
            echo "P1 md5 restored: $AFTER"
        else
            echo "PLANT P1: MD5 MISMATCH after restore ($MD5_BEFORE -> $AFTER)"
            FAILED=1
        fi
    fi
fi

# --- P2: the middleware skips the request-header redaction --------------------
echo "== P2: middleware skips redact_headers on the request headers"
restore_all
MD5_BEFORE=$(md5_of "$CAPTURE")
echo "P2 md5 before: $MD5_BEFORE ($CAPTURE)"
if [[ $(grep -cF 'let req_headers = record::redact_headers(&request_header_pairs(&parts.headers));' "$CAPTURE") -ne 1 ]]; then
    echo "PLANT P2: APPLY FAILED - the redaction line is not there as expected"
    FAILED=1
else
    sed -i 's/let req_headers = record::redact_headers(&request_header_pairs(&parts\.headers));/let req_headers = request_header_pairs(\&parts.headers);/' "$CAPTURE"
    if ! grep -qF 'let req_headers = request_header_pairs(&parts.headers);' "$CAPTURE"; then
        echo "PLANT P2: APPLY FAILED - the sed did not land"
        FAILED=1
    else
        touch "$CAPTURE"
        if check_plant P2 recorder_rc1_middleware \
            secret_headers_are_redacted_on_the_wire_path; then
            PLANTS_OK=$((PLANTS_OK + 1))
        else
            FAILED=1
        fi
        restore_all
        AFTER=$(md5_of "$CAPTURE")
        if [[ "$AFTER" == "$MD5_BEFORE" ]]; then
            echo "P2 md5 restored: $AFTER"
        else
            echo "PLANT P2: MD5 MISMATCH after restore ($MD5_BEFORE -> $AFTER)"
            FAILED=1
        fi
    fi
fi

# --- P3: the record's `req_body` field is renamed ------------------------------
echo "== P3: the record's req_body field becomes req_body_x"
restore_all
MD5_BEFORE_R=$(md5_of "$RECORD")
MD5_BEFORE_C=$(md5_of "$CAPTURE")
echo "P3 md5 before: $MD5_BEFORE_R ($RECORD), $MD5_BEFORE_C ($CAPTURE)"
if [[ $(grep -cF '    pub req_body: String,' "$RECORD") -ne 1 ]]; then
    echo "PLANT P3: APPLY FAILED - the req_body field is not there as expected"
    FAILED=1
elif [[ $(grep -c '^            req_body,$' "$CAPTURE") -ne 1 ]]; then
    echo "PLANT P3: APPLY FAILED - the req_body shorthand is not there as expected"
    FAILED=1
else
    sed -i 's/^    pub req_body: String,$/    pub req_body_x: String,/' "$RECORD"
    sed -i 's/^            req_body,$/            req_body_x: req_body,/' "$CAPTURE"
    if ! grep -qF '    pub req_body_x: String,' "$RECORD" ||
        ! grep -qF '            req_body_x: req_body,' "$CAPTURE"; then
        echo "PLANT P3: APPLY FAILED - the seds did not land"
        FAILED=1
    else
        touch "$RECORD" "$CAPTURE"
        if check_plant P3 recorder_rc1_replay \
            a_rust_recording_replays_through_replay_py; then
            PLANTS_OK=$((PLANTS_OK + 1))
        else
            FAILED=1
        fi
        restore_all
        AFTER_R=$(md5_of "$RECORD")
        AFTER_C=$(md5_of "$CAPTURE")
        if [[ "$AFTER_R" == "$MD5_BEFORE_R" && "$AFTER_C" == "$MD5_BEFORE_C" ]]; then
            echo "P3 md5 restored: $AFTER_R ($RECORD), $AFTER_C ($CAPTURE)"
        else
            echo "PLANT P3: MD5 MISMATCH after restore ($MD5_BEFORE_R -> $AFTER_R, $MD5_BEFORE_C -> $AFTER_C)"
            FAILED=1
        fi
    fi
fi

echo "== final md5s"
for f in $FILES; do
    now=$(md5_of "$f")
    if [[ "$now" != "${MD5[$f]}" ]]; then
        echo "PLANTS: MD5 MISMATCH - $f was not restored"
        FAILED=1
    fi
    echo "$now  $f"
done

echo "== summary"
echo "PLANTS: $PLANTS_OK of 3 failed as expected"
if [[ $FAILED -ne 0 ]]; then
    echo "PLANTS: at least one plant did not fail as expected, or a file was not restored"
    exit 1
fi
echo "PLANTS: all three failed as expected and every file is restored"