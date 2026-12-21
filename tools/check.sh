#!/usr/bin/env bash
# flowtilla static-check runner.
#
# usage: tools/check.sh [fast|slow|all|versions] [--only STEP]...
#
# Every step prints "== STEP", then PASS/FAIL/SKIP with its duration. Full
# step output goes to logs/check/<step>.log; on FAIL the last 30 lines are
# printed. All steps run even after a failure; the script exits 1 if any step
# failed. A missing required tool is a FAIL that names the tool and how to
# install it. Scratch output lives under logs/tmp/. See docs/checks.md.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
cd "$ROOT" || exit 1

LOG_DIR="$ROOT/logs/check"
TMP_DIR="$ROOT/logs/tmp"
mkdir -p "$LOG_DIR" "$TMP_DIR"

# Every cargo command in every step uses this job count.
export CARGO_BUILD_JOBS=8
export CARGO_TERM_COLOR=never

SKIP_REASON=""

# require TOOL INSTALL_HINT -- fails the step naming the tool and the install
# command when the tool is missing. Never a silent skip.
require() {
  local tool="$1" hint="$2" loc
  loc="$(command -v "$tool" 2>&1 || true)"
  if [ -z "$loc" ]; then
    echo "required tool '$tool' is missing"
    echo "install it with: $hint"
    return 1
  fi
}

# mem_cap_gib -- derives the run-time cgroup memory cap used by the capped
# steps (test, doctest, fuzz, mutants): MemAvailable from /proc/meminfo in GiB
# divided by 4, clamped to 4..64. Sets MEM_CAP_GIB and MEM_AVAILABLE_GIB.
# Returns 1 when MemAvailable cannot be read: the cap is never guessed, and
# capped steps must not run then.
MEM_CAP_GIB=""
MEM_AVAILABLE_GIB=""
mem_cap_gib() {
  local avail_kb
  if ! avail_kb="$(awk '/^MemAvailable:/{print $2; exit}' /proc/meminfo 2>&1)" || [ -z "$avail_kb" ]; then
    return 1
  fi
  MEM_AVAILABLE_GIB=$((avail_kb / 1048576))
  MEM_CAP_GIB=$((MEM_AVAILABLE_GIB / 4))
  if [ "$MEM_CAP_GIB" -lt 4 ]; then MEM_CAP_GIB=4; fi
  if [ "$MEM_CAP_GIB" -gt 64 ]; then MEM_CAP_GIB=64; fi
}

# cap_probe -- one-time proof that the cap the capped steps rely on is
# actually enforced. systemd-run --user --scope ACCEPTS MemoryMax but SILENTLY
# IGNORES it when the user manager has no delegated memory controller (its
# cgroup.controllers lacks `memory`: containers, some distros and WSL setups);
# systemd-run still exits 0, so a "never run uncapped" step would run uncapped
# while the script prints a cap. The probe starts a 64 MiB scope and has it
# read back its own cgroup's memory.max through /proc/self/cgroup; it must
# read 67108864 (= 64 MiB). Runs once per check.sh run (the result is
# cached); --self-test-runner runs it too.
CAP_PROBE_STATE=""
CAP_PROBE_DETAIL=""
cap_probe() {
  if [ -z "$CAP_PROBE_STATE" ]; then
    local out rc=0
    out="$(systemd-run --user --scope --quiet -p "MemoryMax=64M" -p MemorySwapMax=0 -p OOMPolicy=continue -- \
      sh -c 'cg="$(cut -d: -f3 /proc/self/cgroup 2>/dev/null)"; printf "%s\n" "$(cat "/sys/fs/cgroup$cg/memory.max" 2>&1)"' 2>&1)" || rc=$?
    CAP_PROBE_DETAIL="probe scope MemoryMax=64M -> memory.max '$out' (rc $rc, expected 67108864)"
    if [ "$rc" -eq 0 ] && [ "$out" = "67108864" ]; then
      CAP_PROBE_STATE="ok"
    else
      CAP_PROBE_STATE="fail"
    fi
  fi
  echo "memory cap probe: $CAP_PROBE_DETAIL"
  if [ "$CAP_PROBE_STATE" = "ok" ]; then
    return 0
  fi
  echo "the MemoryMax cap is NOT enforced: the user manager likely has no delegated memory controller (check /sys/fs/cgroup/user.slice/user-$(id -u).slice/user@$(id -u).service/cgroup.controllers for 'memory')"
  echo "capped steps are never run uncapped: refusing to run"
  return 1
}

# cap_prefix -- sets CAP_PREFIX to the systemd-run guard shared by every capped
# step, so a runaway dies inside its own cgroup (CONSTRAINT_MEMCG) instead of
# being picked by the kernel's global OOM killer: choom only ever selects the
# victim, the cap contains the runaway (a runaway test binary reached 221 GB
# and the global OOM killed the live LLM router; under a 4 GB cap it was killed
# in its cgroup with the router untouched). Prints the cap it chose and the
# cap_probe result. Fails when the guard is unavailable or the probe shows the
# cap is ignored: capped steps are NEVER run uncapped.
CAP_PREFIX=()
cap_prefix() {
  require systemd-run "systemd provides systemd-run (a running user manager is needed for --user)" || {
    echo "capped steps are never run uncapped: refusing to run without the systemd-run --scope MemoryMax guard"
    return 1
  }
  if ! mem_cap_gib; then
    echo "cannot read MemAvailable from /proc/meminfo; capped steps are never run uncapped: refusing to run"
    return 1
  fi
  cap_probe || return 1
  echo "memory cap: ${MEM_CAP_GIB}G (MemAvailable ${MEM_AVAILABLE_GIB} GiB / 4, clamped to 4..64)"
  # OOMPolicy=continue: the default (stop) makes systemd SIGTERM the whole
  # scope the moment the cgroup OOM-kill fires, racing the CAP_SCOPE_WRAP
  # guard before it can record the oom_kill counter (observed: exit 143, empty
  # marker). With continue the cap still kills the runaway in its cgroup, but
  # the timeout and the guard survive to report WHAT killed it (D-L7).
  CAP_PREFIX=(systemd-run --user --scope --quiet -p "MemoryMax=${MEM_CAP_GIB}G" -p MemorySwapMax=0 -p OOMPolicy=continue --)
}

# OOM kill vs timeout (D-L7): a cgroup OOM kill inside the scope SIGKILLs the
# run, so the step exits 137 - the same code uutils timeout exits with when
# its --kill-after escalation fires. Both FAIL the step; only the message must
# tell them apart. The scope is gone by the time the shell gets the exit code
# back, so CAP_SCOPE_WRAP records the scope's memory.events oom_kill counter
# from INSIDE the scope before it dies. cargo_run stores it in LAST_OOM_KILL
# (0 = no OOM kill seen) and says so in the log; budget_hit_note prints the
# right cause for steps that name a budget.
LAST_OOM_KILL=0
OOM_MARKER_N=0
CAP_SCOPE_WRAP='marker="$1"; shift
rc=0
"$@" || rc=$?
oom=0
cg="$(cut -d: -f3 /proc/self/cgroup 2>/dev/null)"
ev="/sys/fs/cgroup$cg/memory.events"
if [ -r "$ev" ]; then
  oom="$(sed -n "s/^oom_kill //p" "$ev" | head -n1)"
fi
printf "%s\n" "${oom:-0}" >"$marker" 2>/dev/null
exit "$rc"'

# cargo_run ARGS -- the single entry point for every cargo invocation in this
# script. choom (util-linux) runs the child with oom_score_adj=1000, the score
# the live LLM router already gives its engines, so a runaway build or test is
# the kernel's preferred OOM victim instead of the router (a mutated test once
# grew to 221 GB at the default score and the kernel killed the router).
#
# cargo_run TIMEOUT <timeout args...> -- <cargo args...> -- same, but with
# timeout in front of choom. timeout execs a binary, so it cannot call this
# function; the timeout args (flags and duration) are kept verbatim and in
# front: timeout ... choom -n 1000 -- cargo ...
#
# cargo_run CAPPED ... -- same, but the whole timeout/choom/cargo tree runs
# inside the cgroup memory cap built by cap_prefix (MemoryMax, MemorySwapMax=0)
# and inside the CAP_SCOPE_WRAP guard that records the scope's oom_kill
# counter: this is how every step that runs a test binary runs (deps, cycles,
# test, doctest, miri, loom, fuzz, mutants, coverage). Never uncapped: a
# missing systemd-run, unreadable MemAvailable or a cap_probe failure fails the
# step without executing anything. Combinable, CAPPED first:
# cargo_run CAPPED TIMEOUT 600 -- ...
cargo_run() {
  require choom "util-linux: https://github.com/util-linux/util-linux (apt/dnf install util-linux)" || return 1
  CAP_PREFIX=()
  LAST_OOM_KILL=0
  local capped=0
  if [ "${1:-}" = "CAPPED" ]; then
    capped=1
    shift
    cap_prefix || return 1
  fi
  local -a inner=()
  if [ "${1:-}" = "TIMEOUT" ]; then
    shift
    local -a tmo=()
    while [ $# -gt 0 ] && [ "$1" != "--" ]; do
      tmo+=("$1")
      shift
    done
    [ $# -gt 0 ] && shift
    inner=(timeout "${tmo[@]}" choom -n 1000 -- cargo "$@")
  else
    inner=(choom -n 1000 -- cargo "$@")
  fi
  if [ "$capped" -eq 0 ]; then
    "${inner[@]}"
    return $?
  fi
  OOM_MARKER_N=$((OOM_MARKER_N + 1))
  local marker="$TMP_DIR/oom-marker.$$.${OOM_MARKER_N}"
  echo "capped run: ${CAP_PREFIX[*]} sh <oom_kill recorder writing $marker> ${inner[*]}"
  rm -f "$marker"
  "${CAP_PREFIX[@]}" sh -c "$CAP_SCOPE_WRAP" sh "$marker" "${inner[@]}"
  local rc=$?
  if [ -r "$marker" ]; then
    LAST_OOM_KILL="$(head -n1 "$marker")"
    rm -f "$marker"
  fi
  case "${LAST_OOM_KILL:-0}" in
    '' | *[!0-9]*) LAST_OOM_KILL=0 ;;
  esac
  if [ "$LAST_OOM_KILL" -gt 0 ]; then
    echo "OOM kill inside the cap: the scope's memory.events oom_kill counter reached ${LAST_OOM_KILL} (MemoryMax ${MEM_CAP_GIB}G) - the cgroup killed the run, not a timeout"
  fi
  return $rc
}

# budget_hit_note DESC WHAT -- the failure line for a step that died with a
# timeout exit code (is_timeout_rc): say OOM kill when the capped run's scope
# recorded an oom_kill, say the budget only when it did not. The step FAILs
# either way; WHAT names the budget (e.g. "600s timeout").
budget_hit_note() {
  local desc="$1" what="$2"
  if [ "${LAST_OOM_KILL:-0}" -gt 0 ]; then
    echo "$desc was OOM-killed by the cgroup memory cap (MemoryMax ${MEM_CAP_GIB}G): memory.events oom_kill reached ${LAST_OOM_KILL}; not the $what"
  else
    echo "$desc exceeded the $what"
  fi
}

# advisory_db_root -- echoes where cargo-deny keeps the advisory databases it
# fetches: the [advisories] db-path of deny.toml when that key is set, else
# $CARGO_HOME/advisory-dbs (CARGO_HOME defaults to ~/.cargo). A relative
# db-path is taken against the current directory, which is $ROOT here. Each
# fetched database is one advisory-db-<hash> subdirectory of this root.
advisory_db_root() {
  local line section="" value
  if [ -f "$ROOT/deny.toml" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
      line="${line%%#*}"
      line="${line#"${line%%[![:space:]]*}"}"
      line="${line%"${line##*[![:space:]]}"}"
      case "$line" in
        \[*\])
          section="$line"
          continue
          ;;
      esac
      [ "$section" = "[advisories]" ] || continue
      case "$line" in
        db-path*)
          value="${line#*=}"
          value="${value#"${value%%[![:space:]]*}"}"
          value="${value%"${value##*[![:space:]]}"}"
          value="${value#\"}"
          value="${value%\"}"
          value="${value#\'}"
          value="${value%\'}"
          printf '%s\n' "$value"
          return 0
          ;;
      esac
    done <"$ROOT/deny.toml"
  fi
  printf '%s\n' "${CARGO_HOME:-$HOME/.cargo}/advisory-dbs"
}

# advisory_db_present -- 0 when at least one advisory database has been fetched
# into the cache (the deny-fetch step is what populates it).
advisory_db_present() {
  local root dir
  root="$(advisory_db_root)"
  for dir in "$root"/advisory-db-*; do
    [ -d "$dir/crates" ] && return 0
  done
  return 1
}

# read_crates FILE -- fills the CRATES array with non-comment, non-empty lines.
# Returns 0 whenever the file was scanned (an `if`, not a trailing `&&`, so a
# final blank or comment line cannot make the function return non-zero).
read_crates() {
  local file="$1" line
  CRATES=()
  [ -f "$file" ] || return 0
  while IFS= read -r line || [ -n "$line" ]; do
    line="${line%%#*}"
    line="${line#"${line%%[![:space:]]*}"}"
    line="${line%"${line##*[![:space:]]}"}"
    if [ -n "$line" ]; then
      CRATES+=("$line")
    fi
  done <"$file"
}

# clippy_overrides_check -- every crates/*/clippy.toml must be registered in
# tools/clippy-overrides.toml as an [[override]] entry with a non-empty
# reason, and every entry must still have its clippy.toml (plan review D-M8).
# A crate-level clippy.toml REPLACES the workspace-root one for that crate
# (clippy reads a single config file per crate), so it can empty the root's
# plan §7 lock ban or add allow-unwrap/expect-in-tests, and no attribute gate
# sees it: lint_allows.py only reads attributes. Parsed with python3 tomllib
# (the `allows` step already requires python3 >= 3.11).
clippy_overrides_check() {
  python3 - "$ROOT/tools/clippy-overrides.toml" "$ROOT/crates" <<'PY' || return 1
import pathlib
import sys
import tomllib

table_path, crates_dir = sys.argv[1], pathlib.Path(sys.argv[2])
try:
    with open(table_path, "rb") as fh:
        entries = tomllib.load(fh).get("override", [])
except FileNotFoundError:
    print(f"required input file is missing: {table_path}")
    print("it registers every crates/*/clippy.toml override with a reason; create it")
    sys.exit(1)

registered = set()
for i, entry in enumerate(entries, 1):
    crate = entry.get("crate")
    if not crate:
        print(f"{table_path}: [[override]] entry #{i} names no crate")
        sys.exit(1)
    if not str(entry.get("reason", "")).strip():
        print(f"{table_path}: [[override]] entry for '{crate}' has no non-empty reason")
        sys.exit(1)
    if not (crates_dir / crate / "clippy.toml").is_file():
        print(f"{table_path}: stale entry '{crate}': crates/{crate}/clippy.toml does not exist")
        print("remove the entry, or keep the crate-level clippy.toml it registers")
        sys.exit(1)
    registered.add(crate)

for cfg in sorted(crates_dir.glob("*/clippy.toml")):
    crate = cfg.parent.name
    if crate not in registered:
        print(f"unregistered crate-level clippy.toml: crates/{crate}/clippy.toml")
        print("a crate-level clippy.toml REPLACES the workspace-root one for that crate, so it can")
        print("drop the root's plan §7 lock ban (or add allow-*-in-tests) with no attribute to gate")
        print(f"register it: add an [[override]] with crate = \"{crate}\" and a reason to {table_path}")
        sys.exit(1)

print(f"crate-level clippy.toml overrides registered: {', '.join(sorted(registered)) if registered else '(none: no crate has one)'}")
PY
}

# ---------------------------------------------------------------- steps ----

step_fmt() {
  require cargo "rustup: https://rustup.rs" || return 1
  require rustfmt "rustup component add rustfmt" || return 1
  cargo_run fmt --all -- --check
}

step_clippy() {
  require cargo "rustup: https://rustup.rs" || return 1
  require clippy-driver "rustup component add clippy" || return 1
  # One workspace run covers the nvml feature because `flowtilla-server`
  # enables it on `flowtilla-hw`; the tripwire below fails if that stops being
  # true. No NVIDIA driver needed: nvml-wrapper dlopens libnvidia-ml at run
  # time, so compiling the feature needs no GPU.
  local rc=0
  cargo_run clippy --workspace --all-targets -- -D warnings || rc=$?
  "$ROOT/tools/nvml_resolved.sh" || rc=$?
  return $rc
}

step_deny() {
  require cargo-deny "cargo install cargo-deny" || return 1
  # The fast tier never touches the network, so cargo-deny must not fetch the
  # advisory database here: this version has no --disable-fetch (see
  # `cargo deny check --help`), its global --offline (which has to come before
  # the `check` subcommand) is the flag that disables fetching crates, advisory
  # databases and replacement data.
  local -a deny_cmd=(deny --offline check)
  # Offline mode cannot fetch, so with no local database it dies on a raw git
  # error (failed to get 'FETCH_HEAD' metadata) instead of checking
  # advisories. Say what is missing and which step creates it.
  if ! advisory_db_present; then
    echo "no fetched advisory database under $(advisory_db_root) (a database is one advisory-db-<hash>/ dir)"
    echo "the offline advisories check needs a local database: fetch one with the slow deny-fetch step"
    echo "  tools/check.sh --only deny-fetch"
    return 1
  fi
  echo "running: cargo ${deny_cmd[*]}"
  cargo_run "${deny_cmd[@]}"
}

# deny-fetch -- the only deny step that uses the network: it fetches the
# advisory database (`db`, not `index`) that the offline deny step reads, and
# is bounded by a 300s timeout.
step_deny-fetch() {
  require cargo-deny "cargo install cargo-deny" || return 1
  local -a fetch_cmd=(deny fetch db)
  echo "running: cargo ${fetch_cmd[*]} (network, 300s budget)"
  local rc=0
  cargo_run TIMEOUT 300 -- "${fetch_cmd[@]}" || rc=$?
  if is_timeout_rc "$rc"; then
    echo "cargo deny fetch db exceeded the 300s budget"
    return 1
  fi
  return $rc
}

step_deps() {
  require cargo "rustup: https://rustup.rs" || return 1
  require cargo-nextest "cargo install cargo-nextest --locked" || return 1
  # Never let a fixture env var bypass the real workspace check.
  unset FLOWTILLA_DEPS_METADATA
  # Capped: these tests spawn cargo-modules/cargo metadata over every crate and
  # can grow multi-GB, so they run under the same cgroup cap as `test`.
  cargo_run CAPPED nextest run -p flowtilla-workspace-checks
}

step_cycles() {
  require cargo "rustup: https://rustup.rs" || return 1
  require cargo-nextest "cargo install cargo-nextest --locked" || return 1
  require cargo-modules "cargo install cargo-modules" || return 1
  # Module-cycle gate (plan §7.11). The check lives in tests/cycles.rs: it maps
  # cargo-modules `uses` edges module->module and runs a Tarjan SCC (a cycle of
  # 2+ modules fails, naming them). It does NOT use `cargo modules --acyclic`
  # (that checks the item graph and ignores the --no-* filters, giving both false
  # cycles like S <-> S::new and missed real module cycles). See docs/checks.md.
  # Capped like `test`: this run spawns cargo-modules over every crate.
  unset FLOWTILLA_DEPS_METADATA FLOWTILLA_CYCLE_MANIFEST FLOWTILLA_CYCLE_NAME
  cargo_run CAPPED TIMEOUT 300 -- nextest run -p flowtilla-workspace-checks --test cycles
}

step_machete() {
  require cargo-machete "cargo install cargo-machete" || return 1
  cargo_run machete
}

step_typos() {
  require typos "cargo install typos-cli" || return 1
  typos
}

# paths -- public-path gate: no tracked file may carry a home-directory path of
# a developer machine (a tilde-relative checkout or local tool directory, one
# spelled through the home environment variable, an absolute per-user home
# directory), the local guard script, or the machine's username; the exact
# patterns are in the python3 checker (stdlib only, tools/paths_check.py).
# --self-test runs the checker's fixtures first, then the gate runs over the
# tracked files. Both must pass.
step_paths() {
  require python3 "install python3 (https://www.python.org)" || return 1
  local rc=0
  python3 "$ROOT/tools/paths_check.py" --self-test || rc=1
  python3 "$ROOT/tools/paths_check.py" || rc=1
  return $rc
}

# cite -- citation-rule gate (EU9 step C): new and touched Rust code cites
# the Basalt Python reference as serve/x.py::Symbol, not by line numbers.
# tools/cite_check.py diffs crates/**/*.rs against the merge base and
# reports every added line-number citation; the existing line citations
# stay until their line is touched.
step_cite() {
  require python3 "install python3 >= 3.11 (https://www.python.org)" || return 1
  local rc=0
  python3 "$ROOT/tools/cite_check.py" || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "cite: added Rust lines cite serve/*.py by line number - cite serve/x.py::Symbol instead"
  fi
  return $rc
}

# manifest -- golden-manifest gate: every tools/basalt-ref.toml entry's
# rust paths exist and every python spec has the right shape. No
# --basalt-dir, so the symbol-exists check prints SKIP lines (expected);
# no Basalt checkout is needed.
step_manifest() {
  require python3 "install python3 >= 3.11 (https://www.python.org)" || return 1
  local rc=0
  python3 "$ROOT/tools/goldens/run.py" --verify-manifest || rc=$?
  if [ "$rc" -ne 0 ]; then
    echo "manifest: a golden in tools/basalt-ref.toml names a missing rust path or a malformed python spec - a code move must update the entry's rust paths (see tools/goldens/README.md)"
  fi
  return $rc
}

step_taplo() {
  require taplo "cargo install taplo-cli --locked" || return 1
  taplo fmt --check
}

# allows -- lint-suppression, unsafe and crate-clippy-config gate (plan §6
# closing task C2, §7 item 14, plan review D-M8): every allow/expect attribute
# in crates/ must be permitted by an entry of tools/lint-allows.toml (no stale
# entry either), no `unsafe` may exist outside the [[unsafe]] paths, and every
# crates/*/clippy.toml must be registered with a reason in
# tools/clippy-overrides.toml (clippy_overrides_check). The extractor is a
# python3 script (stdlib only, like the other tools/*.py in this repo);
# --self-test runs its lexer fixtures. All three checks run even after one
# fails.
step_allows() {
  require python3 "install python3 >= 3.11 (https://www.python.org; tomllib)" || return 1
  local rc=0
  python3 "$ROOT/tools/lint_allows.py" --self-test || rc=1
  python3 "$ROOT/tools/lint_allows.py" || rc=1
  clippy_overrides_check || rc=1
  return $rc
}

# owners -- file-ownership gate (plan §6 closing task C6, §8a G5): the table
# itself is always validated; on a task branch, the branch's diff against its
# fork point may only touch files tools/owners.toml gives the task - judged
# with the table AT THE MERGE BASE, so editing the table on the branch grants
# nothing. Task id: FLOWTILLA_TASK, else the first path segment of the branch
# suffix matched case-insensitively against the owners in tools/owners.toml
# (p1/a2 -> A2, p2/p0b -> P0b, p2/A2/retry -> A2), also through a '-' tail
# that is not the owner itself (p1/a2-fix, p1/a5-r2 -> A2, LC3). The
# 'integrator' role is never derived from a branch name or from a bare
# FLOWTILLA_TASK: the checker refuses it unless FLOWTILLA_INTEGRATOR=1 says a
# human chose it. A detached HEAD, a branch outside p1/ p2/ lane-*/ and a
# suffix naming no owner (lane-a/prep) SKIP with a reason - the summary
# prints SKIP, never PASS, for them.
step_owners() {
  require python3 "install python3 >= 3.11 (tomllib)" || return 1
  python3 "$ROOT/tools/owners_check.py" --self-test || return 1
  local branch suffix task
  if ! branch="$(git rev-parse --abbrev-ref HEAD)"; then branch=""; fi
  case "$branch" in main | phase1)
    SKIP_REASON="owners: table valid; integration branch '$branch' - the diff check polices task branches"
    STEP_SKIPPED=1; return 0 ;;
  esac
  task="${FLOWTILLA_TASK:-}"
  suffix=""
  case "$branch" in p1/* | p2/* | lane-*/*)
    # The first path segment of the suffix names the task case-insensitively
    # (p1/a2 -> A2, p2/A2/retry -> A2), optionally followed by a '-' tail
    # (p1/a2-fix, p1/a5-r2 -> A2); the spelling is the one tools/owners.toml
    # uses. 'integrator' is a role, not a task, and is never derived here.
    suffix="${branch#*/}"
    suffix="${suffix%%/*}"
    [ -n "$task" ] || task="$(sed -n 's/^owner = "\([^"]*\)"$/\1/p' "$ROOT/tools/owners.toml" |
      grep -v '^integrator$' | sort -u |
      awk -v want="$suffix" '
        { o = tolower($0); w = tolower(want) }
        w == o { exact = $0 }
        w != o && index(w, o "-") == 1 && length(o) > bestlen { best = $0; bestlen = length(o) }
        END { if (exact != "") print exact; else if (best != "") print best }
      ')" ;;
  esac
  if [ -z "$task" ]; then
    SKIP_REASON="owners: table valid; no task id - branch '$branch' is not p1/, p2/ or lane-*/<task> (suffix '$suffix' names no owner) and FLOWTILLA_TASK is unset"
    STEP_SKIPPED=1; return 0
  fi
  python3 "$ROOT/tools/owners_check.py" --task "$task"
}

# pytools -- the Python tooling's own tests: tools/tests plus every
# tools/*/tests directory. No other step runs them, so a broken tool (or a
# broken tool test) could merge unnoticed. Diff-gated like `mutants`: the step
# runs only when a path under tools/ changed - committed, in the working tree
# or untracked - against the merge base with the base ref. The base is
# $PYTOOLS_BASE when that is set, else the first of origin/main and main
# that `git rev-parse --verify --quiet` resolves; when no base resolves at
# all the tests still run, because a missing base must never hide them. Every
# discovery must report at least one test: a directory that exists but runs
# nothing is a failure, not a pass (an empty `tools/*/tests` would otherwise
# turn the step green while testing nothing).
step_pytools() {
  require python3 "install python3 >= 3.11" || return 1
  local ref base="" mb="" changed="" have_diff=0
  local candidates=()
  if [ -n "${PYTOOLS_BASE:-}" ]; then
    candidates=("$PYTOOLS_BASE")
  else
    candidates=(origin/main main)
  fi
  for ref in "${candidates[@]}"; do
    if git rev-parse --verify --quiet "$ref" >/dev/null 2>&1; then
      base="$ref"
      break
    fi
  done
  if [ -n "$base" ] && mb="$(git merge-base "$base" HEAD 2>&1)"; then
    # The merge base against the working tree covers the committed and the
    # uncommitted tracked changes; untracked files are not in `git diff` and
    # are listed separately (they only count once the diff sees them).
    local diff_rc=0 others_rc=0 others=""
    changed="$(git -c core.quotePath=false diff --name-only --no-renames "$mb" 2>&1)" || diff_rc=$?  # PLANT:quotediff
    others="$(git -c core.quotePath=false ls-files --others --exclude-standard 2>&1)" || others_rc=$?  # PLANT:quote
    if [ "$diff_rc" -ne 0 ] || [ "$others_rc" -ne 0 ]; then
      echo "pytools: git diff or ls-files failed; running the tests anyway"
      echo "$changed"
      echo "$others"
    else
      have_diff=1
      changed="$changed
$others"
    fi
  elif [ -n "$base" ]; then
    echo "pytools: git merge-base $base HEAD failed; running the tests anyway"
    echo "$mb"
  else
    echo "pytools: no base ref resolved (tried ${candidates[*]}); running the tests anyway"
  fi
  local grep_rc=0
  grep -q '^tools/' <<<"$changed" || grep_rc=$?  # PLANT:pipe
  if [ "$have_diff" = 1 ] && [ "$grep_rc" -eq 1 ]; then
    SKIP_REASON="pytools: no file under tools/ changed vs $base"
    STEP_SKIPPED=1
    return 0
  fi
  # tools/tests runs first, then every other directory under tools/ that holds a test_*.py file.
  local dirs=(tools/tests) dir rc=0 out="" status="" ran=""
  while IFS= read -r dir; do
    [ "$dir" = "tools/tests" ] || dirs+=("$dir")
  done < <(find tools -name 'test_*.py' -not -path '*/logs/*' -not -path '*/__pycache__/*' -printf '%h\n' | LC_ALL=C sort -u)  # PLANT:discover
  for dir in "${dirs[@]}"; do
    echo "--- python3 -m unittest discover -s $dir -p test_*.py"
    # dirs[0] is tools/tests, so this is the line that runs its unit tests, and
    # of every tools/*/tests directory that follows. Every run is collected into
    # rc (all of them run, like step_test): a non-zero status fails the step,
    # and so does a discovery that found no test - `Ran 0 tests`, or output with
    # no `Ran` line at all, means a green step would prove nothing.
    out="$(python3 -m unittest discover -s "$dir" -p 'test_*.py' 2>&1)"  # PLANT:pytools
    status=$?
    printf '%s\n' "$out"
    ran="$(printf '%s\n' "$out" | sed -n 's/^Ran \([0-9]*\) test.*/\1/p' | tail -n 1)"
    if [ -z "$ran" ] || [ "$ran" -eq 0 ]; then  # PLANT:emptyguard
      echo "FAIL pytools: $dir ran 0 tests"
      rc=1
    elif [ "$status" -ne 0 ]; then
      rc=1
    fi
  done
  return $rc
}

step_dup() {
  require npx "install Node.js/npm (https://nodejs.org); npx ships with npm" || return 1
  local rc=0
  timeout 300 npx --yes jscpd@4.3.0 || rc=$?
  if is_timeout_rc "$rc"; then
    echo "jscpd exceeded the 300s timeout"
    return 1
  fi
  return $rc
}

# Every step that runs a test binary is capped (deps, cycles, test, doctest,
# miri, loom, fuzz, mutants, coverage): a runaway test must die in its cgroup,
# not take the box (and the live router) down with the global OOM killer.
step_test() {
  require cargo-nextest "cargo install cargo-nextest --locked" || return 1
  # One workspace run covers the nvml feature because `flowtilla-server`
  # enables it on `flowtilla-hw` (`hw/tests/cuda_map.rs` is wholly
  # `#![cfg(feature = "nvml")]`); the tripwire below fails if that stops being
  # true. No GPU needed: the feature's tests cover the pure ordering half, and
  # libnvidia-ml is only dlopened at run time.
  local rc=0
  cargo_run CAPPED nextest run --workspace || rc=$?
  "$ROOT/tools/nvml_resolved.sh" || rc=$?
  return $rc
}

step_doctest() {
  require cargo "rustup: https://rustup.rs" || return 1
  local rc=0
  cargo_run CAPPED TIMEOUT 600 -- test --doc --workspace || rc=$?
  if is_timeout_rc "$rc"; then
    budget_hit_note "cargo test --doc --workspace" "600s timeout"
    return 1
  fi
  return $rc
}

step_miri() {
  local file="$ROOT/tools/miri-crates.txt"
  if [ ! -f "$file" ]; then
    echo "required input file is missing: tools/miri-crates.txt"
    echo "create it (one crate name per line; an empty file skips the step)"
    return 1
  fi
  read_crates "$file"
  if [ ${#CRATES[@]} -eq 0 ]; then
    SKIP_REASON="no crates listed in tools/miri-crates.txt"
    STEP_SKIPPED=1
    return 0
  fi
  require cargo "rustup: https://rustup.rs" || return 1
  local out
  if ! out="$(cargo_run +nightly miri --version 2>&1)"; then
    echo "cargo +nightly miri is not usable:"
    echo "$out"
    echo "install with: rustup toolchain install nightly && rustup component add miri --toolchain nightly"
    return 1
  fi
  local budget="${MIRI_BUDGET_S:-1800}"
  local c rc
  for c in "${CRATES[@]}"; do
    echo "--- miri test -p $c (budget ${budget}s)"
    rc=0
    # Capped: miri interpreter memory blow-ups are common, and this is a test
    # run - capped steps are never run uncapped.
    cargo_run CAPPED TIMEOUT -s INT --kill-after=30 "$budget" -- +nightly miri test -p "$c" || rc=$?
    if is_timeout_rc "$rc"; then
      budget_hit_note "miri test -p $c" "MIRI_BUDGET_S budget (${budget}s)"
      return 1
    fi
    if [ "$rc" -ne 0 ]; then
      rc=1
    fi
  done
  return $rc
}

step_mutants() {
  # A budget is a real bound: 0 is not "no bound" (timeout would kill the run
  # at once), and neither is anything else that is not a positive whole number.
  local budget="${MUTANTS_BUDGET_S:-1200}"
  case "$budget" in
    '' | *[!0-9]* | 0)
      echo "MUTANTS_BUDGET_S must be a positive whole number of seconds, got '$budget'."
      echo "0 meant an immediate timeout, not 'no bound'; unset it for the 1200s default."
      return 1
      ;;
  esac
  require cargo-mutants "cargo install cargo-mutants" || return 1
  require git "install git (https://git-scm.com)" || return 1
  # Mutants must NEVER run uncapped: cargo_run CAPPED below builds the cgroup
  # cap (cap_prefix prints the cap it chose and probes that it is enforced),
  # so a missing systemd-run, unreadable MemAvailable or an unenforced cap
  # fails the step before anything runs.
  local base
  if ! base="$(git merge-base main HEAD 2>&1)"; then
    echo "git merge-base main HEAD failed (is the branch 'main' present?):"
    echo "$base"
    return 1
  fi
  # Diff the merge base against the working tree, so committed and uncommitted
  # tracked changes are both covered. Untracked files are not in `git diff`;
  # they are covered only once added (docs/checks.md).
  local rs_changes
  rs_changes="$(git diff --name-only "$base" -- '*.rs' 2>&1)"
  if [ -z "$rs_changes" ]; then
    SKIP_REASON="no tracked Rust code changed vs merge-base of main and HEAD (untracked files are not covered until added)"
    STEP_SKIPPED=1
    return 0
  fi
  local diff_file="$TMP_DIR/mutants-in-diff.diff"
  if ! git diff "$base" >"$diff_file" 2>&1; then
    echo "git diff $base failed"
    return 1
  fi
  echo "total budget: ${budget}s (override with MUTANTS_BUDGET_S)"
  # A runaway mutant dies in its capped cgroup instead of eating the box.
  local rc=0
  cargo_run CAPPED TIMEOUT -s INT --kill-after=30 "$budget" -- \
    mutants --in-diff "$diff_file" --timeout 120 -o "$TMP_DIR/mutants" -j 2 || rc=$?
  if is_timeout_rc "$rc"; then
    budget_hit_note "cargo mutants" "MUTANTS_BUDGET_S total budget (${budget}s)"
    return 1
  fi
  return $rc
}

step_fuzz() {
  shopt -s nullglob
  local fuzz_dirs=("$ROOT"/crates/*/fuzz)
  shopt -u nullglob
  if [ ${#fuzz_dirs[@]} -eq 0 ]; then
    SKIP_REASON="no crate directory has a fuzz/ subdir"
    STEP_SKIPPED=1
    return 0
  fi
  require cargo-fuzz "cargo install cargo-fuzz" || return 1
  # Fuzz runs are cargo runs, so they are capped like test and mutants; the
  # cap_prefix inside cargo_run CAPPED is what refuses to run uncapped, this
  # require only names the step up front.
  require systemd-run "systemd provides systemd-run (a running user manager is needed for --user)" || {
    echo "fuzz is never run uncapped: refusing to run without the systemd-run --scope MemoryMax guard"
    return 1
  }
  local out
  if ! out="$(cargo_run CAPPED +nightly fuzz --version 2>&1)"; then
    echo "cargo +nightly fuzz is not usable:"
    echo "$out"
    echo "install with: rustup toolchain install nightly && cargo install cargo-fuzz"
    return 1
  fi
  local dir crate target t rc=0
  for dir in "${fuzz_dirs[@]}"; do
    crate="$(basename "$(dirname "$dir")")"
    shopt -s nullglob
    local targets=("$dir"/fuzz_targets/*.rs)
    shopt -u nullglob
    if [ ${#targets[@]} -eq 0 ]; then
      echo "no fuzz targets in $dir"
      rc=1
      continue
    fi
    for t in "${targets[@]}"; do
      target="$(basename "$t" .rs)"
      echo "--- fuzz run $target (crate $crate)"
      (cd "$(dirname "$dir")" && cargo_run CAPPED +nightly fuzz run "$target" -- -max_total_time=30) || rc=1
    done
  done
  return $rc
}

step_loom() {
  local file="$ROOT/tools/loom-crates.txt"
  if [ ! -f "$file" ]; then
    echo "required input file is missing: tools/loom-crates.txt"
    echo "create it (one crate name per line; an empty file skips the step)"
    return 1
  fi
  read_crates "$file"
  if [ ${#CRATES[@]} -eq 0 ]; then
    SKIP_REASON="no crates listed in tools/loom-crates.txt"
    STEP_SKIPPED=1
    return 0
  fi
  require cargo "rustup: https://rustup.rs" || return 1
  local budget="${LOOM_BUDGET_S:-1800}"
  local c rc
  for c in "${CRATES[@]}"; do
    echo "--- loom test -p $c (budget ${budget}s)"
    rc=0
    # Capped: loom's model exploration can grow; a test run is never uncapped.
    RUSTFLAGS="--cfg loom" cargo_run CAPPED TIMEOUT -s INT --kill-after=30 "$budget" -- test -p "$c" || rc=$?
    if is_timeout_rc "$rc"; then
      budget_hit_note "loom test -p $c" "LOOM_BUDGET_S budget (${budget}s)"
      return 1
    fi
    if [ "$rc" -ne 0 ]; then
      rc=1
    fi
  done
  return $rc
}

step_coverage() {
  require cargo-llvm-cov "cargo install cargo-llvm-cov --locked" || return 1
  # Capped (D-H6): llvm-cov runs the WHOLE workspace test suite, including the
  # config_file test binary that once reached 221 GB.
  cargo_run CAPPED llvm-cov nextest --workspace --summary-only
}

step_versions() {
  require cargo "rustup: https://rustup.rs" || return 1
  local file="$ROOT/tools/versions.txt"
  local unsorted="$TMP_DIR/versions.unsorted"
  local missing=0
  : >"$unsorted"
  record() {
    local name="$1" hint="$2"
    shift 2
    local out rc=0 first
    out="$("$@" 2>&1)" || rc=$?
    first="${out%%$'\n'*}"
    if [ "$rc" -ne 0 ] || [ -z "$first" ]; then
      printf '%s: MISSING (install: %s)\n' "$name" "$hint" >>"$unsorted"
      echo "ERROR: could not get the version of '$name' (rc=$rc): $first"
      missing=1
    else
      # Tools that print only a number (cargo-machete, jscpd) get the tool
      # name prepended so every line is labelled.
      case "$first" in
        [0-9]*) first="$name $first" ;;
      esac
      printf '%s\n' "$first" >>"$unsorted"
    fi
  }
  record rustc "rustup: https://rustup.rs" rustc --version
  record cargo "rustup: https://rustup.rs" cargo --version
  record "rustc +nightly" "rustup toolchain install nightly" rustc +nightly --version
  record clippy "rustup component add clippy" cargo clippy --version
  record rustfmt "rustup component add rustfmt" rustfmt --version
  record cargo-deny "cargo install cargo-deny" cargo deny --version
  record cargo-modules "cargo install cargo-modules" cargo modules --version
  record cargo-machete "cargo install cargo-machete" cargo machete --version
  record cargo-mutants "cargo install cargo-mutants" cargo mutants --version
  record cargo-fuzz "cargo install cargo-fuzz" cargo fuzz --version
  record cargo-nextest "cargo install cargo-nextest --locked" cargo nextest --version
  record cargo-llvm-cov "cargo install cargo-llvm-cov --locked" cargo llvm-cov --version
  record typos "cargo install typos-cli" typos --version
  record taplo "cargo install taplo-cli --locked" taplo --version
  record jscpd "install Node.js/npm (https://nodejs.org); npx ships with npm" npx --yes jscpd@4.3.0 --version
  record miri "rustup component add miri --toolchain nightly" cargo +nightly miri --version
  sort "$unsorted" >"$file"
  echo "wrote $file:"
  cat "$file"
  if [ "$missing" -ne 0 ]; then
    echo "one or more tools are missing (see $file)"
    return 1
  fi
}

# self_test_runner -- proves the OOM plumbing: cap_probe shows the cgroup
# memory cap is actually enforced (a systemd-run scope must read its own
# memory.max back as 64 MiB; MemoryMax is silently ignored without a delegated
# memory controller), and the OOM-score plumbing is read from
# /proc/self/oom_score_adj through the exact choom invocation cargo_run wraps
# every cargo call in. The score must print 1000; anything else means a
# runaway build would outrank the live LLM router at OOM-kill time.
self_test_runner() {
  require choom "util-linux: https://github.com/util-linux/util-linux (apt/dnf install util-linux)" || return 1
  require systemd-run "systemd provides systemd-run (a running user manager is needed for --user)" || return 1
  local score rc=0
  cap_probe || rc=$?
  score="$(choom -n 1000 -- sh -c 'cat /proc/self/oom_score_adj')" || rc=$?
  echo "oom_score_adj via runner: $score"
  if [ "$rc" -ne 0 ]; then
    echo "FAIL self-test-runner: the cap probe or choom exited $rc"
    return 1
  fi
  if [ "$score" != "1000" ]; then
    echo "FAIL self-test-runner: expected oom_score_adj 1000, got '$score'"
    return 1
  fi
  echo "PASS self-test-runner"
}

# ----------------------------------------------------------------- main ----

FAST_STEPS=(fmt clippy deny deps cycles machete typos paths cite manifest taplo allows owners dup pytools test doctest)
SLOW_STEPS=(deny-fetch miri mutants fuzz loom coverage)
ALL_STEPS=("${FAST_STEPS[@]}" "${SLOW_STEPS[@]}" versions)

usage() {
  cat <<'USAGE'
usage: tools/check.sh [fast|slow|all|versions] [--only STEP]...

  fast      fmt clippy deny deps cycles machete typos paths cite manifest taplo allows owners dup pytools test doctest   (default)
  slow      deny-fetch miri mutants fuzz loom coverage
  all       fast + slow
  versions  write tools/versions.txt with one version line per tool

  --only STEP   run only the named step(s); repeatable, overrides the mode

  --self-test-runner   run no steps; prove the runner path sets
                       oom_score_adj to 1000 (prints the number)

Each step prints "== STEP", then "PASS STEP (Ns)", "FAIL STEP (Ns)" or
"SKIP STEP: reason". Full output: logs/check/<step>.log (last 30 lines are
printed on FAIL). All steps run even after a failure; exit 1 if any failed.
A missing required tool is a FAIL naming the tool and how to install it.
USAGE
}

mode="fast"
only_steps=()
while [ $# -gt 0 ]; do
  case "$1" in
    fast | slow | all | versions)
      mode="$1"
      shift
      ;;
    --only)
      if [ $# -lt 2 ]; then
        echo "error: --only needs a STEP name" >&2
        usage >&2
        exit 2
      fi
      only_steps+=("$2")
      shift 2
      ;;
    --only=*)
      only_steps+=("${1#--only=}")
      shift
      ;;
    --self-test-runner)
      self_test_runner
      exit $?
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

steps=()
if [ ${#only_steps[@]} -gt 0 ]; then
  for s in "${only_steps[@]}"; do
    known=0
    for a in "${ALL_STEPS[@]}"; do
      [ "$a" = "$s" ] && known=1
    done
    if [ "$known" -eq 0 ]; then
      echo "error: unknown step: $s (known steps: ${ALL_STEPS[*]})" >&2
      exit 2
    fi
    steps+=("$s")
  done
else
  case "$mode" in
    fast) steps=("${FAST_STEPS[@]}") ;;
    slow) steps=("${SLOW_STEPS[@]}") ;;
    all) steps=("${FAST_STEPS[@]}" "${SLOW_STEPS[@]}") ;;
    versions) steps=(versions) ;;
  esac
fi

run_step() {
  local name="$1"
  local log="$LOG_DIR/$name.log"
  echo "== $name"
  : >"$log"
SKIP_REASON=""
# Steps signal a skip by setting STEP_SKIPPED=1 (not by exit code: tool exit
# codes can collide with any number we might pick).
STEP_SKIPPED=0

# Exit codes that mean "the run had to be killed": GNU coreutils exits 124;
# uutils coreutils (what is installed here) exits 137 (128+SIGKILL) when
# --kill-after is in play - and a cgroup OOM kill inside a capped step exits
# 137 too. Both FAIL the step; budget_hit_note picks the message from the
# scope's recorded memory.events oom_kill counter (LAST_OOM_KILL).
is_timeout_rc() {
  [ "$1" -eq 124 ] || [ "$1" -eq 137 ]
}
  local start=$SECONDS
  "step_$name" >>"$log" 2>&1
  local rc=$?
  local dur=$((SECONDS - start))
  # A step that set STEP_SKIPPED but still returned non-zero is a FAIL: the
  # skip flag never masks a failure.
  if [ "$rc" -ne 0 ]; then
    echo "FAIL $name (${dur}s)"
    echo "--- last 30 lines of $log ---"
    tail -n 30 "$log"
    return 1
  elif [ "$STEP_SKIPPED" = 1 ]; then
    echo "SKIP $name: $SKIP_REASON" | tee -a "$log"
  else
    echo "PASS $name (${dur}s)"
  fi
}

echo "flowtilla static checks: mode=$mode steps=${steps[*]}"
echo "log dir: $LOG_DIR"
failed=0
for s in "${steps[@]}"; do
  run_step "$s" || failed=$((failed + 1))
done
echo "---"
if [ "$failed" -gt 0 ]; then
  echo "$failed step(s) failed"
  exit 1
fi
echo "all selected steps passed or skipped"
