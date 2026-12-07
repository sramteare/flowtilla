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

# ---------------------------------------------------------------- steps ----

step_fmt() {
  require cargo "rustup: https://rustup.rs" || return 1
  require rustfmt "rustup component add rustfmt" || return 1
  cargo fmt --all -- --check
}

step_clippy() {
  require cargo "rustup: https://rustup.rs" || return 1
  require clippy-driver "rustup component add clippy" || return 1
  cargo clippy --workspace --all-targets -- -D warnings
}

step_deny() {
  require cargo-deny "cargo install cargo-deny" || return 1
  cargo deny check
}

step_deps() {
  require cargo "rustup: https://rustup.rs" || return 1
  require cargo-nextest "cargo install cargo-nextest --locked" || return 1
  # Never let a fixture env var bypass the real workspace check.
  unset FLOWTILLA_DEPS_METADATA
  cargo nextest run -p flowtilla-workspace-checks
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
  unset FLOWTILLA_DEPS_METADATA FLOWTILLA_CYCLE_MANIFEST FLOWTILLA_CYCLE_NAME
  timeout 300 cargo nextest run -p flowtilla-workspace-checks --test cycles
}

step_machete() {
  require cargo-machete "cargo install cargo-machete" || return 1
  cargo machete
}

step_typos() {
  require typos "cargo install typos-cli" || return 1
  typos
}

step_taplo() {
  require taplo "cargo install taplo-cli --locked" || return 1
  taplo fmt --check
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

step_test() {
  require cargo-nextest "cargo install cargo-nextest --locked" || return 1
  cargo nextest run --workspace
}

step_doctest() {
  require cargo "rustup: https://rustup.rs" || return 1
  local rc=0
  timeout 600 cargo test --doc --workspace || rc=$?
  if is_timeout_rc "$rc"; then
    echo "cargo test --doc --workspace exceeded the 600s timeout"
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
  if ! out="$(cargo +nightly miri --version 2>&1)"; then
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
    timeout -s INT --kill-after=30 "$budget" cargo +nightly miri test -p "$c" || rc=$?
    if is_timeout_rc "$rc"; then
      echo "miri test -p $c timed out: exceeded the MIRI_BUDGET_S budget (${budget}s)"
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
  local rc=0
  timeout -s INT --kill-after=30 "$budget" cargo mutants --in-diff "$diff_file" --timeout 120 -o "$TMP_DIR/mutants" || rc=$?
  if is_timeout_rc "$rc"; then
    echo "cargo mutants exceeded the total budget of ${budget}s (MUTANTS_BUDGET_S)"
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
  local out
  if ! out="$(cargo +nightly fuzz --version 2>&1)"; then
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
      (cd "$(dirname "$dir")" && cargo +nightly fuzz run "$target" -- -max_total_time=30) || rc=1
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
    RUSTFLAGS="--cfg loom" timeout -s INT --kill-after=30 "$budget" cargo test -p "$c" || rc=$?
    if is_timeout_rc "$rc"; then
      echo "loom test -p $c timed out: exceeded the LOOM_BUDGET_S budget (${budget}s)"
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
  cargo llvm-cov nextest --workspace --summary-only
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

# ----------------------------------------------------------------- main ----

FAST_STEPS=(fmt clippy deny deps cycles machete typos taplo dup test doctest)
SLOW_STEPS=(miri mutants fuzz loom coverage)
ALL_STEPS=("${FAST_STEPS[@]}" "${SLOW_STEPS[@]}" versions)

usage() {
  cat <<'USAGE'
usage: tools/check.sh [fast|slow|all|versions] [--only STEP]...

  fast      fmt clippy deny deps cycles machete typos taplo dup test doctest   (default)
  slow      miri mutants fuzz loom coverage
  all       fast + slow
  versions  write tools/versions.txt with one version line per tool

  --only STEP   run only the named step(s); repeatable, overrides the mode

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

# Exit codes that mean "timeout killed the command": GNU coreutils exits 124;
# uutils coreutils (what is installed here) exits 137 (128+SIGKILL) when
# --kill-after is in play. Treat both as a budget timeout.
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
