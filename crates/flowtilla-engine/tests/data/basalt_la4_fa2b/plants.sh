#!/usr/bin/env bash
# LA4-FA2b plants: one per new assertion. Each plant breaks the code the
# assertion guards, runs the filtered test file, requires the run to show N > 0
# tests with the named test FAILING, restores the file from the fresh .orig copy
# taken before the break, and checks the md5 at the end. A plant that does not
# bite (the test still passes, or the filter selects nothing) is a script error.
set -u

ROOT="$(cd "$(dirname "$0")/../../../../.." && pwd)" || exit 1
cd "$ROOT" || exit 1

PLANTS=target/plants
mkdir -p "$PLANTS" || exit 1
FILTER='binary(/basalt_la4_fa2b_fork_window/)'
rc_all=0

# plant <name> <file> <sed-expr> <test-that-must-fail>
plant() {
    name="$1"
    file="$2"
    sedexpr="$3"
    mustfail="$4"
    orig="$PLANTS/$name.orig"
    if ! cp "$file" "$orig"; then
        echo "$name: ERROR could not copy $file to $orig"
        rc_all=1
        return
    fi
    before=$(md5sum "$file" | cut -d' ' -f1)
    if ! sed -i "$sedexpr" "$file"; then
        echo "$name: ERROR sed failed on $file"
        rc_all=1
        return
    fi
    out="$PLANTS/$name.log"
    cargo nextest run -p flowtilla-engine -E "$FILTER" --retries 0 >"$out" 2>&1
    if grep -qE 'Summary.*[1-9][0-9]* tests run' "$out" && grep -q "FAIL.*$mustfail" "$out"; then
        echo "$name: BITES ($mustfail fails, as it must)"
    else
        echo "$name: ERROR the plant did not bite ($mustfail did not fail, or no N > 0 run)"
        rc_all=1
    fi
    if ! cp "$orig" "$file"; then
        echo "$name: ERROR could not restore $file"
        rc_all=1
        return
    fi
    after=$(md5sum "$file" | cut -d' ' -f1)
    if [ "$before" != "$after" ]; then
        echo "$name: ERROR md5 changed after restore: $before != $after"
        rc_all=1
    else
        echo "$name: restored, md5 $after"
    fi
}

plant p1_owner_publishes_running_at_the_fork \
    crates/flowtilla-engine/src/basalt/backend/owner.rs \
    's/run\.send(RunState::Forked {/run.send(RunState::Running {/' \
    the_fork_window_reads_as_a_load

plant p2_health_of_maps_forked_to_ready \
    crates/flowtilla-engine/src/basalt/backend/facts.rs \
    's/RunState::Starting { .. } | RunState::Forked { .. } | RunState::Down => Health::Loading,/RunState::Starting { .. } | RunState::Down => Health::Loading,/;s/RunState::Running { .. } => Health::Ready,/RunState::Running { .. } | RunState::Forked { .. } => Health::Ready,/' \
    the_fork_window_reads_as_a_load

plant p3_after_ready_promotion_skipped \
    crates/flowtilla-engine/src/basalt/backend/start.rs \
    's/g\.0 == generation\.0)/g.0 == u64::MAX)/' \
    the_fork_window_reads_as_a_load

plant p4_promotion_covers_the_exited \
    crates/flowtilla-engine/src/basalt/backend/start.rs \
    's/RunState::Forked { generation: g, .. } if g\.0 == generation\.0)/RunState::Forked { .. }) || matches!(*s, RunState::Exited { .. })/' \
    a_death_after_a_buffered_ready_is_never_covered

plant p5_held_mib_skips_the_forked \
    crates/flowtilla-engine/src/basalt/backend/facts.rs \
    's/RunState::Running { pid, .. } | RunState::Forked { pid, .. } => \*pid,/RunState::Running { pid, .. } => *pid, RunState::Forked { .. } => return None,/' \
    the_fork_window_reads_as_a_load

# The tree is whole again: the same filter runs green.
out="$PLANTS/p0_baseline_green.log"
if cargo nextest run -p flowtilla-engine -E "$FILTER" --retries 0 >"$out" 2>&1 \
    && grep -qE 'Summary.*3 tests run: 3 passed' "$out"; then
    echo "baseline: green (3 tests run: 3 passed)"
else
    echo "baseline: ERROR the restored tree is not green"
    rc_all=1
fi

exit "$rc_all"