#!/bin/sh
# TM10b-1 plants - tests/swap_half_tm10b.rs.
#
# One plant per assertion group of the new test file:
#
#   P-half   types.rs's `SwapPhase::half` maps `Failing { during, .. }` to
#            `SwapHalf::Loading` instead of carrying `during`. The unit test
#            `the_half_names_its_word_and_half_reads_either_phase` fails: the
#            `Failing { during: Unloading }` phase reads Loading. CAUGHT.
#   P-words  types.rs's `SwapHalf::as_str` swaps the two words. The unit test
#            `the_half_names_its_word_and_half_reads_either_phase` fails:
#            "unloading" reads "loading" and back. CAUGHT.
#   P-a-load fail.rs's `fail_swap` (site (a)) writes `during: Loading` always.
#            NOT CAUGHT - and that is the finding: every observable `fail_swap`
#            write happens while the loading half runs. A `Failing` swap only
#            stands while a graceful end is open for it, and that needs a
#            Resident replica of the target - which cannot exist while the swap
#            is Unloading, because the target's loads start only after every old
#            is out (S1 step 5 before step 7). A failure while Unloading records
#            Unloading and the same event's transaction clears the swap, so no
#            test can see the difference. See the run report.
#   P-b-load fail.rs's `cleanup_opened` (site (b)) writes `during: Loading`
#            always. NOT CAUGHT - the same finding as P-a-load: every observable
#            site (b) write reassigns from the loading half or from a
#            `Failing { during: Loading }` swap; the carry-over from
#            `Failing { during: Unloading }` is unreachable. See the run report.
#   P-ans    fail.rs's `cleanup_opened` replaces `answered` with false instead
#            of keeping a `Failing { answered: true }` swap's flag. NOT CAUGHT
#            - the same finding: every reachable `cleanup_opened` call reassigns
#            from a running phase (answered false either way); the keep branch
#            needs a second failure on a standing Failing swap, which no event
#            sequence reaches (every path to Failing runs release first, which
#            takes every Load op of the target out of the table, and a Failing
#            swap always stands with its cleanup op in flight -
#            `FailingSwapIdle`). See the run report.
#
# Two additive plants sandwich the two above (the brief says "at least"):
#
#   P-a-unload  fail.rs's `fail_swap` writes `during: Unloading` always.
#               `a_swap_that_fails_while_loading_records_loading` fails: the
#               observable site (a) write reads Unloading where it owes Loading.
#               CAUGHT.
#   P-b-unload  fail.rs's `cleanup_opened` writes `during: Unloading` always.
#               The event tests fail: every observable site (b) write reads
#               Unloading where it owes Loading. CAUGHT.
#
# Each plant: copy the file to target/plants/tm10b/<name>.orig first, apply
# with python3 (exact replacement, one match, else SCRIPT ERROR), run the test,
# restore with cp, `touch` the restored file (a cp keeps the snapshot's older
# mtime and cargo may then skip the rebuild), and verify the md5 at the end.
# Snapshots are taken FRESH from the working files at the start of every run:
# a snapshot already present when the script starts is older than the working
# file, so the script refuses with a SCRIPT ERROR rather than restore onto a
# stale snapshot. The repo is public, so this script calls plain
# `cargo nextest run` and names no local path; the operator runs the whole
# script through the run guard. git is never used to undo a plant.
#
# Judging: every plant run is captured to target/plants/tm10b/<plant>.log and
# judged by ONE `judge` function, given the plant name, the log and the cargo
# exit code:
#   - the build failed (the log contains `could not compile`, a line starting
#     `error[E`, or `error: could not`): "SCRIPT ERROR: <plant> did not
#     compile".
#   - no tests ran (no `Summary ... N tests run` line with N > 0): "SCRIPT
#     ERROR: <plant> ran no tests".
#   - the tests passed (exit 0): "NOT CAUGHT" - for P-a-load, P-b-load and
#     P-ans that is the EXPECTED verdict (the branch they break is unreachable;
#     the report says why) and the script carries on; for the other four it is
#     a SCRIPT ERROR.
#   - otherwise the plant is caught only if the log has at least one
#     `    FAIL [ ... ]` line: "CAUGHT by:" followed by those FAIL lines. A
#     nonzero exit with no FAIL line is a SCRIPT ERROR.
# A SCRIPT ERROR never leaves a file planted: the plant restores both sources
# before the script exits 2. A baseline runs the file unplanted first; it must
# exit 0 with N > 0 tests run, or the script prints a SCRIPT ERROR and exits 2.
# At the end the script restores every file and checks each md5 against its
# starting value, then exits 0 when every expected verdict held and the md5s
# match.
set -u

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$D/../../../../..
FAIL_RS=$ROOT/crates/flowtilla-router/src/schedule/fail.rs
TYPES_RS=$ROOT/crates/flowtilla-router/src/core/types.rs
PLANTS=$ROOT/target/plants/tm10b

for SNAP in "$PLANTS/fail.rs.tm10b.orig" "$PLANTS/types.rs.tm10b.orig"; do
    if [ -e "$SNAP" ]; then
        echo "SCRIPT ERROR: stale snapshot $SNAP; compare it with the source and delete it"
        exit 2
    fi
done

mkdir -p "$PLANTS"
cp "$FAIL_RS" "$PLANTS/fail.rs.tm10b.orig"
cp "$TYPES_RS" "$PLANTS/types.rs.tm10b.orig"

BEFORE_FAIL=$(md5sum "$FAIL_RS" | cut -d" " -f1)
BEFORE_TYPES=$(md5sum "$TYPES_RS" | cut -d" " -f1)

run_tests() {
    cargo nextest run -p flowtilla-router --test swap_half_tm10b --no-fail-fast
}

restore_sources() {
    cp "$PLANTS/fail.rs.tm10b.orig" "$FAIL_RS"
    cp "$PLANTS/types.rs.tm10b.orig" "$TYPES_RS"
    touch "$FAIL_RS" "$TYPES_RS"
}

# plant <name> <file>: stdin carries the replacement block, three markers:
# <<<OLD / <<<NEW / <<<END. The old text must match exactly once.
plant() {
    name=$1
    log=$PLANTS/$name.log
    repl=$PLANTS/$name.repl
    cat > "$repl"
    set +e
    python3 - "$FAIL_RS" "$TYPES_RS" "$repl" > "$PLANTS/$name.apply" 2>&1 <<'PYEOF'
import sys

fail_path, types_path, repl_path = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(repl_path).read()
if not text.startswith("<<<OLD\n"):
    raise SystemExit("the replacement block does not start with <<<OLD")
body = text[len("<<<OLD\n"):]
if "<<<NEW\n" not in body:
    raise SystemExit("the replacement block has no <<<NEW")
old, rest = body.split("<<<NEW\n", 1)
new = rest.split("<<<END", 1)[0]
if old.endswith("\n"):
    old = old[:-1]
if new.endswith("\n"):
    new = new[:-1]

path = None
if old in open(fail_path).read():
    path = fail_path
elif old in open(types_path).read():
    path = types_path
else:
    raise SystemExit("the old text matches neither source")
src = open(path).read()
n = src.count(old)
if n != 1:
    raise SystemExit(f"the old text matched {n} times, want exactly 1")
open(path, "w").write(src.replace(old, new))
print(f"applied to {path}")
PYEOF
    apply_rc=$?
    set -e
    cat "$PLANTS/$name.apply"
    if [ "$apply_rc" -ne 0 ]; then
        restore_sources
        echo "SCRIPT ERROR: $name anchor did not apply"
        exit 2
    fi
    set +e
    run_tests > "$log" 2>&1
    rc=$?
    set -e
    restore_sources
    judge "$name" "$log" "$rc"
}

# judge <name> <log> <cargo exit code>: echoes the verdict; a SCRIPT ERROR
# exits 2 (the sources are already restored).
judge() {
    name=$1
    log=$2
    rc=$3
    if grep -q 'could not compile\|^error\[E\|^error: could not' "$log"; then
        echo "SCRIPT ERROR: $name did not compile"
        exit 2
    fi
    if ! grep 'tests run' "$log" | grep -q '[1-9][0-9]* tests run'; then
        echo "SCRIPT ERROR: $name ran no tests"
        exit 2
    fi
    if [ "$rc" -eq 0 ]; then
        case "$name" in
            P-a-load | P-b-load | P-ans)
                echo "$name NOT CAUGHT (expected: the branch it breaks is unreachable - see the report)"
                ;;
            *)
                echo "SCRIPT ERROR: $name NOT CAUGHT but must be"
                exit 2
                ;;
        esac
        return 0
    fi
    fails=$(grep '    FAIL \[' "$log" || true)
    if [ -z "$fails" ]; then
        echo "SCRIPT ERROR: $name exited nonzero with no FAIL line"
        exit 2
    fi
    echo "$name CAUGHT by:"
    echo "$fails"
}

echo "== baseline (unplanted)"
set +e
run_tests > "$PLANTS/base.log" 2>&1
base_rc=$?
set -e
if [ "$base_rc" -ne 0 ] || ! grep 'tests run' "$PLANTS/base.log" | grep -q '[1-9][0-9]* tests run'; then
    cat "$PLANTS/base.log"
    echo "SCRIPT ERROR: the baseline did not pass"
    exit 2
fi
grep 'tests run' "$PLANTS/base.log" | tail -1

echo "== P-half"
plant P-half <<'BLOCK'
<<<OLD
            Self::Failing { during, .. } => *during,
<<<NEW
            Self::Failing { .. } => SwapHalf::Loading,
<<<END
BLOCK

echo "== P-words"
plant P-words <<'BLOCK'
<<<OLD
            Self::Unloading => "unloading",
            Self::Loading => "loading",
<<<NEW
            Self::Unloading => "loading",
            Self::Loading => "unloading",
<<<END
BLOCK

echo "== P-a-load"
plant P-a-load <<'BLOCK'
<<<OLD
    swap.phase = SwapPhase::Failing {
        error: error.clone(),
        answered: false,
        during: swap.phase.half(),
    };
<<<NEW
    swap.phase = SwapPhase::Failing {
        error: error.clone(),
        answered: false,
        during: SwapPhase::Loading.half(),
    };
<<<END
BLOCK

echo "== P-b-load"
plant P-b-load <<'BLOCK'
<<<OLD
                    // From a running half, that half; from `Failing`, the half it
                    // failed in, carried over: the shown word never moves.
                    during: swap.phase.half(),
<<<NEW
                    // From a running half, that half; from `Failing`, the half it
                    // failed in, carried over: the shown word never moves.
                    during: SwapPhase::Loading.half(),
<<<END
BLOCK

echo "== P-ans"
plant P-ans <<'BLOCK'
<<<OLD
                let answered = matches!(swap.phase, SwapPhase::Failing { answered: true, .. });
<<<NEW
                let answered = false;
<<<END
BLOCK

echo "== P-a-unload"
plant P-a-unload <<'BLOCK'
<<<OLD
    swap.phase = SwapPhase::Failing {
        error: error.clone(),
        answered: false,
        during: swap.phase.half(),
    };
<<<NEW
    swap.phase = SwapPhase::Failing {
        error: error.clone(),
        answered: false,
        during: SwapPhase::Unloading.half(),
    };
<<<END
BLOCK

echo "== P-b-unload"
plant P-b-unload <<'BLOCK'
<<<OLD
                    // From a running half, that half; from `Failing`, the half it
                    // failed in, carried over: the shown word never moves.
                    during: swap.phase.half(),
<<<NEW
                    // From a running half, that half; from `Failing`, the half it
                    // failed in, carried over: the shown word never moves.
                    during: SwapPhase::Unloading.half(),
<<<END
BLOCK

AFTER_FAIL=$(md5sum "$FAIL_RS" | cut -d" " -f1)
AFTER_TYPES=$(md5sum "$TYPES_RS" | cut -d" " -f1)
if [ "$AFTER_FAIL" != "$BEFORE_FAIL" ] || [ "$AFTER_TYPES" != "$BEFORE_TYPES" ]; then
    echo "SCRIPT ERROR: md5 mismatch after restore"
    echo "fail.rs before=$BEFORE_FAIL after=$AFTER_FAIL"
    echo "types.rs before=$BEFORE_TYPES after=$AFTER_TYPES"
    exit 2
fi
echo "md5 fail.rs $AFTER_FAIL"
echo "md5 types.rs $AFTER_TYPES"
echo "all plants ran, every file restored"
exit 0