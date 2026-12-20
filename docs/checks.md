# Static checks

Run: `tools/check.sh [fast|slow|all|versions] [--only STEP]...` (default
`fast`). Every step prints `== STEP` then PASS/FAIL/SKIP; full output goes to
`logs/check/<step>.log` (last 30 lines are printed on FAIL). All steps run
even after a failure; the script exits 1 if any step failed. A missing
required tool is a FAIL naming the tool and how to install it.
`tools/check.sh versions` writes `tools/versions.txt`: one sorted version
line per tool.

Known state (phase 1): the prototype `basalt-*` crates under `prototype/` are
not workspace members (`crates/*` only), so no `cargo`-based step touches them
and the fast tier is green on the phase-1 tree. nextest does not run doctests;
the `doctest` step covers them.

| Step | Tier | Tool | What it catches | How to fix a failure |
| --- | --- | --- | --- | --- |
| fmt | fast | `cargo fmt --all -- --check` | Rust not formatted per `rustfmt.toml` (edition 2021, max_width 120) | Run `cargo fmt --all`, commit the result |
| clippy | fast | `cargo clippy --workspace --all-targets -- -D warnings`, then `tools/nvml_resolved.sh` | Lints: workspace denials (`unwrap_used`, `expect_used`, wildcard matches, `dbg!`, `todo!`, unsafe) and `clippy.toml` disallowed types (plan §7: no shared locks — `std`/`tokio`/`parking_lot` `Mutex`/`RwLock`). A crate-level `clippy.toml` REPLACES the root one for that crate, so it repeats the lock ban and adds its own methods: `flowtilla-router`, `flowtilla-api` and `flowtilla-config` also ban `std::process::Command::{new,spawn,output}` and `tokio::process::Command::new` (they never spawn processes); `flowtilla-hw`'s sets `disallowed-types = []`, so the lock ban does not reach it (`FakeHardware` keeps its scripted readings behind a `Mutex`; hw holds no router state). Those four are **every** crate-level `clippy.toml` in the workspace, and each one must stay registered with a reason in `tools/clippy-overrides.toml` — enforced by the `allows` step (plan review D-M8); a crate with no `clippy.toml` inherits the root (types only). The workspace run covers `hw/src/nvml.rs`, the first FFI module, because `flowtilla-server` enables `nvml` on `flowtilla-hw`; it needs no NVIDIA driver, `nvml-wrapper` dlopens libnvidia-ml at run time, so the feature only has to compile. `tools/nvml_resolved.sh` runs after the workspace lint and fails the step if that dependency edge stops resolving the feature | Fix the reported lint; never silence a deny locally without a plan change |
| deny | fast | `cargo deny --offline check` | RustSec advisories (from the local database: the fast tier never touches the network), licenses outside the allow list, wildcard deps, multiple versions (warn), non-crates.io sources | Update or replace the offending dependency; see `deny.toml`. No local database yet: run the `deny-fetch` step once |
| deny-fetch | slow | `cargo deny fetch db` (300 s bound) | Fetches the RustSec advisory database the offline `deny` step reads | Network or upstream problem: retry later |
| deps | fast | `cargo nextest run -p flowtilla-workspace-checks` | Runs the workspace self-checks: crate edges between `flowtilla-*` crates not allowed by `tools/deps-allowed.toml` and a `flowtilla-*` crate missing from the table (`tests/deps.rs`); the intra-crate module `use` graph of `flowtilla-router`, `flowtilla-api` and `flowtilla-server` (cargo-modules `uses` **and** a `crate::`/`super::` text scan of each module file) against `tools/router-layers.toml`, `tools/api-layers.toml` and `tools/server-layers.toml`, and the allowed-edge graph of each table itself must be acyclic apart from the edges waived for its crate (none for api and server) (`tests/layers.rs`; one test parameterized over all three crates, the router's behaviour unchanged; `FLOWTILLA_LAYERS_TOML` adds a table to the router check, never replaces it); the module-cycle mirror of the `cycles` step (`tests/cycles.rs`); the crate-name external rules — `nvml-wrapper`→`flowtilla-hw` only, `nix`/`libc`→`flowtilla-engine` only, no HTTP/transport stack (`axum`, `hyper`, `tower`, `http`, `h2`, `reqwest`, …) in `flowtilla-router` (`tests/externals.rs`); router purity — outside `src/actor` the router uses no tokio/async, clock reads, I/O, env, threads, randomness or logging, matched as whole tokens after comments and literals are blanked and whitespace between tokens is dropped, with every `use` tree expanded to full paths (grouped, nested, aliased and whole-module `std`/`std::sync` imports), each existing exception pinned to an exact count in `tools/router-purity.toml` (a count that drifts either way, a stale allow or a stale exempt module fails) (`tests/router_purity.rs`, task WC1); stale `[package.metadata.cargo-machete] ignored` entries (`tests/machete_ignores.rs`); the single owner of every kill and unload (`tests/single_owner.rs`, closing task A5); workspace lints and `publish = false` in every manifest (`tests/manifests.rs`); and other crates reaching the router only through `flowtilla_router::api` (`tests/router_api.rs`, closing task C1). Runs under the same run-time cgroup cap as `test` and refuses to run uncapped (these tests spawn cargo-modules/cargo metadata over every crate and can grow to multi-GB, plan review D-M6) | Fix the offending edge/module/ignore, or change plan §3 / `tools/deps-allowed.toml` / `tools/router-layers.toml` / `tools/api-layers.toml` / `tools/server-layers.toml` together in a reviewed patch |
| cycles | fast | `cargo nextest run -p flowtilla-workspace-checks --test cycles` | A cycle over two or more MODULES inside any `flowtilla-*` crate (plan §7.11): maps cargo-modules `uses` edges module->module and runs a Tarjan SCC. It does NOT use `cargo modules --acyclic` (that checks the item graph and ignores the `--no-*` filters). **lib targets only** (`--lib`), and the internal `mod` tree inside one module file is out of scope. Needs `cargo-modules`; a missing `cargo-modules` FAILS (never skips). Capped like `test` (this run spawns cargo-modules over every crate) and refuses to run uncapped | Break the cycle — the router layering rules in `tools/router-layers.toml` are the usual source |
| machete | fast | `cargo machete` | Unused dependencies in Cargo.toml files (stale ignore entries are caught by the `deps` step, `tests/machete_ignores.rs`) | Remove the unused dependency (or actually use it) |
| typos | fast | `typos` | Typos in tracked text (excludes per `_typos.toml`: conformance golden/fake-engine, test fixtures, logs, target) | Fix the typo; add to `_typos.toml` only if the spelling is intended |
| paths | fast | `python3 tools/paths_check.py` | Home-directory paths, the local guard script and the machine username in tracked files (patterns in tools/paths_check.py) | Reword the line; allowlist only in paths_check.py's ALLOW with a reason |
| taplo | fast | `taplo fmt --check` | Unformatted TOML: all Cargo.toml + `tools/*.toml` (`.taplo.toml`) | Run `taplo fmt`, commit the result |
| allows | fast | `python3 tools/lint_allows.py --self-test && python3 tools/lint_allows.py` (python3 ≥ 3.11, stdlib only; its lexer fixtures run first, then the gate) | Lint suppressions and unsafe code (plan §6 C2, §7 item 14): every `allow`/`expect` attribute in `crates/**/*.rs` (outer and inner, single- and multi-line, comments and strings blanked first) splits into (file, lint) pairs and each needs a `[[allow]]` entry in `tools/lint-allows.toml` (a glob wider than one file appears only for test directories); an entry that matches no attribute is stale; every `unsafe` block/fn/impl needs a `[[unsafe]]` path (the table is empty: there is no unsafe code, and every crate root has `#![forbid(unsafe_code)]` after its crate doc — a local allow cannot override the workspace `deny`); a suppression of the `unsafe_code` lint itself fails as its own error. `crates/*/target` is skipped. The step also gates **crate-level clippy configs** (plan review D-M8): every `crates/*/clippy.toml` needs an `[[override]]` entry with a non-empty reason in `tools/clippy-overrides.toml` (a crate-level file REPLACES the root config for that crate — without this gate a crate can empty the root's §7 lock ban or add `allow-*-in-tests` with no attribute to see), and an entry whose `clippy.toml` is gone is stale (the `[[override]]` table lists api, config, hw and router) | Fix the lint instead of suppressing it; a needed suppression means a reviewed entry in `tools/lint-allows.toml` with a real reason (plan §7: never silence a deny locally without a plan change); an unregistered `crates/*/clippy.toml` means deleting it or adding a reviewed `[[override]]` entry with a reason to `tools/clippy-overrides.toml` |
| dup | fast | `npx --yes jscpd@4.3.0` (`.jscpd.json`) | Rust duplicates of 12+ lines at the 0% threshold in `crates/`, **source code only**: `**/tests/**` is in the ignore list, so duplication *between test files* is out of the gate until the test-dedup followup lands (the 0% rule is about the single-source rule of plan §3, which integration tests do not break by repeating arrange/assert blocks). `maxLines: 20000` and `maxSize: 2mb` lift jscpd's default 1000-line file cap | Factor the duplicate into one place (plan §3: single sources) |
| pytools | fast | `python3 -m unittest discover -s tools/tests -p 'test_*.py'`, then the same command for every other directory under `tools/` that holds a `test_*.py` file (python3 >= 3.11, stdlib only) | A Python tool or its test broken: the `tools/*.py` checkers and their tests are the only tests of the python3 tooling, and no other step runs them. Diff-gated: the step runs only when a path under `tools/` changed (committed, working tree or untracked) against the merge base with the base ref (`PYTOOLS_BASE`, else the first of `origin/main` and `main` that resolves). Nothing under `tools/` changed = skip with a reason; no base resolves at all = the tests still run, a missing base never hides them. Every discovery must report at least one test, so a directory that runs none fails the step (`FAIL pytools: <dir> ran 0 tests`) rather than passing green | Run the same command and fix the tool |
| test | fast | `cargo nextest run --workspace`, then `tools/nvml_resolved.sh` | Failing or missing tests; bounded by `.config/nextest.toml` slow-timeout (30s period, 4 strikes). Does not run doctests — see `doctest`. The workspace run is what executes `hw/tests/cuda_map.rs`, because `flowtilla-server` enables `nvml` on `flowtilla-hw` (that file is wholly `#![cfg(feature = "nvml")]`); `tools/nvml_resolved.sh` runs after it and fails the step if that stops being true. Runs under `systemd-run --user --scope -p MemoryMax=<MemAvailable/4, 4..64>G` at OOM score 1000 (`choom`), and refuses to run uncapped (a runaway test binary reached 221 GB; the cgroup cap kills it at the cap, `CONSTRAINT_MEMCG`, instead of letting the global OOM kill the live router) | Fix the failing test |
| doctest | fast | `cargo test --doc --workspace` (timeout 600) | Failing doc examples (nextest does not run doctests). Runs under the same run-time cgroup cap and OOM score as `test`, and refuses to run uncapped. A 137 exit is attributed by the scope's `memory.events` `oom_kill`: the failure line says cgroup OOM kill when it advanced and the 600 s timeout only when it did not (D-L7) | Fix the failing doc example |
| miri | slow | `cargo +nightly miri test -p CRATE` | Undefined behaviour in crates listed in `tools/miri-crates.txt` (empty file = skip). Capped like `test` (miri interpreter memory blow-ups are common) with a `MIRI_BUDGET_S` timeout (default 1800 s), refuses to run uncapped, and a 137 exit says OOM kill or budget by the scope's `memory.events` `oom_kill` | Fix the UB Miri reports |
| mutants | slow | `cargo mutants --in-diff` vs `git diff $(git merge-base main HEAD)` | Surviving mutants in changed Rust code = tests too weak; covers tracked changes vs the merge base, working tree included — untracked files are not covered until added; total budget `MUTANTS_BUDGET_S` (default 1200s), per-mutant timeout 120s; runs under `systemd-run --user --scope -p MemoryMax=<MemAvailable/4, 4..64>G` at OOM score 1000 (`choom`), and refuses to run uncapped (a mutant once grew a test to 221 GB); a 137 exit says OOM kill or budget by the scope's `memory.events` `oom_kill`; no tracked Rust changes = skip | Strengthen the tests that missed the mutant |
| fuzz | slow | `cargo +nightly fuzz run TARGET -- -max_total_time=30` | Panics/UB found by fuzzing crates with a `fuzz/` subdir (none = skip) | Fix the crash the fuzzer found |
| loom | slow | `RUSTFLAGS="--cfg loom" cargo test` | Concurrency bugs in crates listed in `tools/loom-crates.txt` (empty file = skip). Capped like `test` (loom's model exploration can grow) with a `LOOM_BUDGET_S` timeout (default 1800 s), refuses to run uncapped, and a 137 exit says OOM kill or budget by the scope's `memory.events` `oom_kill` | Fix the interleaving loom found |
| coverage | slow | `cargo llvm-cov nextest --workspace --summary-only` | Untested code (summary only). Capped like `test` and refuses to run uncapped: this is the whole workspace suite (including the `config_file` binary that once reached 221 GB) under llvm-cov (D-H6) | Add tests for uncovered critical paths |
| owners | fast | `python3 tools/owners_check.py --task <id>` — **wired: `tools/check.sh` fast step `owners` (the table self-test always; the diff check on p1/, p2/ and lane-*/ branches, task id from the first path segment of the branch suffix — an exact owner or an owner plus a `-tail` like `p1/a2-fix` — or FLOWTILLA_TASK; never `integrator`; detached HEAD / other branches / a suffix naming no owner SKIP with a reason)** | A branch's diff against its merge base, judged with the table **at the merge base** (`git show <base>:tools/owners.toml`, plan §8a G5) so editing the table on the branch grants nothing; changes are listed with `--no-renames` so both sides of a `git mv` are checked; a file the task does not own, an `integrator` file a worker touched, a file no entry names, an ambiguous or duplicate table entry | Move the edit to the file's owner, run as `--task integrator` (requires `FLOWTILLA_INTEGRATOR=1`), or add the missing `tools/owners.toml` entry (the integrator lands table changes) |

Skips always state their reason. Scratch output lives under `logs/tmp/`.

The `nvml-wrapper`/`nix`/`libc` and HTTP-crate rules in `tests/externals.rs`
are **crate-name rules**: they match dependency names in `cargo metadata`, so
they catch honest edits, not a determined rename or a dependency pulled in
transitively under another name. They are a guardrail, not a sandbox.

Every cargo call in `tools/check.sh` goes through `cargo_run`, which runs it at `oom_score_adj` 1000 (`choom -n 1000`), the score the live router gives its engines, so a runaway build or test is the kernel's OOM victim instead of the router (plan §7). `tools/check.sh --self-test-runner` prints the score. The cargo calls of every step that runs a test binary — `deps`, `cycles`, `test`, `doctest`, `miri`, `loom`, `fuzz`, `mutants` and `coverage` — go through `cargo_run CAPPED` / `cap_prefix`, which additionally puts the whole `timeout`/`choom`/`cargo` tree in a `systemd-run --user --scope` with `MemoryMax=<MemAvailable/4, 4..64>G` and `MemorySwapMax=0`, prints the cap it chose and the full guarded command line, and FAILs without executing when `systemd-run` is missing, `MemAvailable` cannot be read, or the one-time **cap probe** shows the cap is not enforced: `systemd-run` silently ignores `MemoryMax` when the user manager has no delegated memory controller — containers, some distros — so the probe starts a 64 MiB scope and requires its own `memory.max` to read back `67108864` (D-M5; `--self-test-runner` runs the probe too). Capped steps are never run uncapped (choom only picks the victim; the cgroup cap contains the runaway). A capped run also records its scope's `memory.events` `oom_kill` counter from inside the scope before the scope dies, so an exit 137 is reported as a cgroup OOM kill or as the timeout expiring, whichever it was (D-L7) — the step FAILs either way.

## Gaps and planned gate changes (plan review 2026-12-07)

Nothing in this section is wired yet unless it says so. Each line names the plan item that owns it (plan §6
"Phase-1 closing tasks", §7.11, §8a).

- **dup (C4), done in `.jscpd.json`.** jscpd 4 skips files over 1000 lines by default and `.jscpd.json` set no
  `maxLines`, so the 19 largest files (among them `router/src/schedule.rs`, `actor/core_task.rs`, `core/types.rs`,
  `server/routes/chat.rs`, `engine/fake.rs`, `config/cli.rs`) were not checked: the last log saw 131 of 158 files.
  `maxLines: 20000` and `maxSize: 2mb` lift both caps, so the run sees all 155 files. Test duplication is **out of
  the gate**: the ignore list carries `**/tests/**`, because the 0% threshold encodes plan §3's single-source rule
  for *source* code, while integration tests legitimately repeat arrange/assert blocks between files. The exclusion
  took the report from 58 clones (954 duplicated lines, 1.32%) to 2 (29 lines, 0.1%); the 56 that went were every
  test↔test clone plus the two test↔source ones. A test-dedup task is the followup that would drop the exclusion and
  bring tests back under the gate. The 2 remaining are `router/src/schedule.rs`↔`schedule/swap.rs` and
  `schedule/fail.rs`↔`schedule/swap.rs`, both being removed by the schedule de-duplication run.
- **clippy and test with the nvml feature (C4), done in `tools/check.sh`.** Both steps ran without `--all-features`,
  so `hw/src/nvml.rs`, the first FFI module, was never linted and `hw/tests/cuda_map.rs` never ran (that file is
  wholly `#![cfg(feature = "nvml")]`, so the default-feature runs compile it to nothing). The second runs were dropped
  because the workspace runs already cover the feature: `flowtilla-server` depends on `flowtilla-hw` with
  `features = ["nvml"]`. `tools/nvml_resolved.sh` replaces them, running after each workspace run and failing the step
  if that dependency edge stops resolving the feature. Neither needs an NVIDIA driver: `nvml-wrapper` dlopens
  libnvidia-ml at run time, so the feature only has to compile, and its tested half is the pure PCI ordering.
- **fuzz under the memory cap (C4, G2), done in `tools/check.sh`.** The fuzz step now runs under the same run-time
  cap as `mutants` (and refuses to run uncapped). Plant scripts do not have it yet.
- **Every test run under a memory cap (G2), done for `tools/check.sh`.** `deps`, `cycles`, `test`, `doctest`,
  `miri`, `loom` and `coverage` joined `mutants` and `fuzz` under
  `systemd-run ... MemoryMax=<MemAvailable/4, 4..64>G` at OOM score 1000 (`choom`); the capped steps refuse to
  run when `systemd-run` is missing, `MemAvailable` cannot be read, or the one-time cap probe shows `MemoryMax`
  is not enforced (D-M5), and a capped run's exit 137 is reported as an OOM kill or a timeout from the scope's
  recorded `memory.events` `oom_kill` (D-L7). Runs outside
  `check.sh` (plant scripts) are not covered yet. A `config_file` test binary grew to 90-221 GB and caused the
  OOM kills on the live router at 01:26, 01:53 and 08:08 (plan §6 closing task A3).
- **Heavy-job lock (G2), planned.** At most 2 heavy cargo jobs (test, mutants, fuzz soak) machine-wide, through one
  `flock` in `tools/check.sh`.
- **miri, loom, fuzz (B3), planned.** `tools/miri-crates.txt` and `tools/loom-crates.txt` are empty and no crate has
  a `fuzz/` directory, so these steps skip. Planned: miri and loom on the id counters (`Arc<AtomicU64>` shared
  between handlers and the core, `core/types.rs`) and the actor channels, and a cargo-fuzz target for the Basalt
  wire codec. Until they run, plan §7.11 calls them "planned".
- **Suppressions (C2), done in `tools/check.sh` (step `allows`), `tools/lint-allows.toml`, `tools/lint_allows.py`.**
  Every `allow`/`expect` attribute and every `unsafe` in `crates/` is checked against `tools/lint-allows.toml`; an
  unlisted one fails and a stale entry fails too. The engine fakes keep their `#![allow(clippy::disallowed_types)]`
  (`fake.rs`, `fake_api.rs`), now listed with the reason "the fakes share state across tasks with a std Mutex; not
  router code". Every crate root (`crates/*/src/lib.rs`, `server/src/main.rs`) carries `#![forbid(unsafe_code)]`
  after its crate doc; the workspace lint was `deny`, which a local `allow` overrode. The `[[unsafe]]` table is
  empty: `grep -w unsafe crates/` finds no unsafe code. Future low-level modules carry their own documented allow
  plus an `[[unsafe]]` entry (plan §7).
- **Router public API (C1), done.** Other crates use only `flowtilla_router::api`; the router's other modules are
  `pub` only under its `internals` feature, for its own tests. `server/src/testing.rs` and `api/src/errors.rs` import
  `flowtilla_router::api`.
   The intra-crate layer gate (`tests/layers.rs`, one test over three crates) now covers the router, `flowtilla-api`
   and `flowtilla-server` (C5: `tools/api-layers.toml`, `tools/server-layers.toml`); the cross-crate check that other
   crates reach the router only through `flowtilla_router::api` is `tests/router_api.rs` (C1).
- **File ownership (G5), gate built by C6; the `check.sh` step is wired: `tools/check.sh` fast step `owners` (the table self-test always; the diff check on p1/, p2/ and lane-*/ branches, task id from the first path segment of the branch suffix — exact owner or owner plus a `-tail`, `p1/a2-fix` → A2 — or FLOWTILLA_TASK; a detached HEAD, a branch outside those lanes and a suffix naming no owner SKIP with a reason, printed as SKIP).**
  `tools/owners_check.py` fails when a branch's diff against its merge base touches a file the
  task does not own (`--task <id>`; `--self-test` validates the working-tree table: duplicate
  globs, unknown keys, owners that are neither the `integrator` role nor a task id in the plan
  §6 tables). The table that DECIDES the diff check is the base's own
  `git show <base>:tools/owners.toml`, so a branch cannot grant itself files by editing the
  table; the diff and status listings run with `--no-renames`, so both sides of a committed
  `git mv` are checked; `**` is a whole-segment wildcard (`openai/**` never matches
  `openai_extra.rs`, `a/**/b` always matches `a/b`); `--task integrator` is a human decision
  and requires `FLOWTILLA_INTEGRATOR=1` — never derived from a branch name.
  **Approved hooks (the documented exemption):** a task sometimes needs a one-line change in a file
  it does not own (a `pub mod` line, a manifest dependency, a doc line on a shared type, a P1
  method another task needs). The integrator approves each one in writing; the worker lands it as
  its own commit titled `hooks (integrator-approved): ...`, and the `owners` step on that task
  branch FAILS naming exactly those files - expected, and listed in the hand-over. The integrator
  checks that the listed files equal the approved hooks before merging. On the integration branch
  (`phase1`, later `main`) the step validates the table and SKIPs the diff check, so it is green
  there.
  The base is `git merge-base main HEAD`, falling back to
  `git merge-base phase1 HEAD` where a `phase1` ref still exists and `main` is older (phase 1
  integrated through `phase1` until its last merge to `main`, #225 on 2026-12-19); the run prints
  which base it chose and why.
  Tests: `python3 -m unittest discover -s tools/tests`; the plant script
  `tools/tests/plant_owners_check.py` shows each test failing on a planted bug in the checker.

## Lane pre-check (`tools/precheck.sh`)

A lane's own quick check before it hands a change over; it is not the gate (the gate is
`tools/check.sh` plus the integrator's trial gate). It runs the tests a change needs: the selected packages and, always, `flowtilla-workspace-checks`, whose tests scan every crate's source and manifests (layering, single owner, manifests) and so depend on all of them without a dependency edge.

    tools/precheck.sh [--base REF] [--plan]

`--base REF` defaults to `origin/main`; the diff base is `git merge-base REF HEAD` (so upstream
drift never over-selects) and the diff includes uncommitted and untracked files. `--plan` prints
the plan and runs nothing: `precheck: mode=<mode> base=<sha> packages=<list>` and the nextest
`filter=`.

`tools/precheck_map.py` maps the changed paths to a mode, by these rules (the golden table in
`tools/tests/test_precheck_map.py` pins each one):

| changed path | mode | tests run |
| --- | --- | --- |
| `crates/<c>/tests/<file>.rs` (top of `tests/` only) | `package` | that package, plus any package whose sources name the file (`#[path]`, `include!`, `include_str!`, a relative `join(...)` read) (+ `flowtilla-workspace-checks`) |
| anything else under `crates/<c>/tests/` (`data/**`, `support/**`, any subdirectory, non-`.rs` files) | `full` | the whole workspace: these files are read across crates (the server's `basalt_c2_chat_binary` reads the engine's `tests/data/basalt_le4/render_corpus.json` and `tests/basalt_la4/tee_engine.py`) |
| `crates/<c>/src/**`, `crates/<c>/Cargo.toml`, other files of the crate | `rdeps` | the package and every workspace package that depends on it (`rdeps(<pkg>)`) (+ `flowtilla-workspace-checks`) |
| anything outside `crates/` (`Cargo.toml`, `Cargo.lock`, `tools/`, `.config/`, `docs/`), an unknown crate directory | `full` | the whole workspace |
| no change against the base | `none` | nothing, exit 0 |

Four steps run, all of them even after one fails, each logging to `logs/precheck/<name>.log`:
`cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` (always the
whole workspace); `cargo nextest run -E '<filter>'` (or `--workspace` in `full`); and
`cargo test --doc -p <pkg>...` for the selected packages that have a lib. A nextest run that
executed 0 tests fails the step (`nextest ran 0 tests ... refusing to call that a pass`):
testing nothing is not a pass. The script prints `precheck: nextest ran N tests (mode <m>)` and
ends `precheck: PASS (mode <m>)` or `precheck: FAIL (<failed steps>)`, exit 1.

It takes no test slot and never runs `choom` or `systemd` itself: wrap it in `logs/test-slot.sh`
like any full run. Tests: `python3 -m unittest discover -s tools/tests`; the plant scripts
`tools/tests/plant_precheck_map.py` and `tools/tests/plant_precheck_sh.py` show each rule failing
on a planted bug.
