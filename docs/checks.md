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
| clippy | fast | `cargo clippy --workspace --all-targets -- -D warnings` | Lints: workspace denials (`unwrap_used`, `expect_used`, wildcard matches, `dbg!`, `todo!`, unsafe) and `clippy.toml` disallowed types (plan §7: no shared locks — `std`/`tokio`/`parking_lot` `Mutex`/`RwLock`). A crate-level `clippy.toml` REPLACES the root one for that crate, so it repeats the lock ban and adds its own methods: `flowtilla-router`, `flowtilla-api` and `flowtilla-config` also ban `std::process::Command::{new,spawn,output}` and `tokio::process::Command::new` (they never spawn processes); the other crates inherit the root (types only) | Fix the reported lint; never silence a deny locally without a plan change |
| deny | fast | `cargo deny --offline check` | RustSec advisories (from the local database: the fast tier never touches the network), licenses outside the allow list, wildcard deps, multiple versions (warn), non-crates.io sources | Update or replace the offending dependency; see `deny.toml`. No local database yet: run the `deny-fetch` step once |
| deny-fetch | slow | `cargo deny fetch db` (300 s bound) | Fetches the RustSec advisory database the offline `deny` step reads | Network or upstream problem: retry later |
| deps | fast | `cargo nextest run -p flowtilla-workspace-checks` | Runs the workspace self-checks: crate edges between `flowtilla-*` crates not allowed by `tools/deps-allowed.toml` and a `flowtilla-*` crate missing from the table (`tests/deps.rs`); the router's intra-crate module `use` graph (cargo-modules `uses` **and** a `crate::`/`super::` text scan of each module file) against `tools/router-layers.toml`, and the allowed-edge graph of that table itself must be acyclic apart from the edges waived in `KNOWN_CYCLE_EDGES` (`tests/layers.rs`; `FLOWTILLA_LAYERS_TOML` adds a table to check, never replaces it); the module-cycle mirror of the `cycles` step (`tests/cycles.rs`); the crate-name external rules — `nvml-wrapper`→`flowtilla-hw` only, `nix`/`libc`→`flowtilla-engine` only, no HTTP/transport stack (`axum`, `hyper`, `tower`, `http`, `h2`, `reqwest`, …) in `flowtilla-router` (`tests/externals.rs`); and stale `[package.metadata.cargo-machete] ignored` entries (`tests/machete_ignores.rs`) | Fix the offending edge/module/ignore, or change plan §3 / `tools/deps-allowed.toml` / `tools/router-layers.toml` together in a reviewed patch |
| cycles | fast | `cargo nextest run -p flowtilla-workspace-checks --test cycles` | A cycle over two or more MODULES inside any `flowtilla-*` crate (plan §7.11): maps cargo-modules `uses` edges module->module and runs a Tarjan SCC. It does NOT use `cargo modules --acyclic` (that checks the item graph and ignores the `--no-*` filters). **lib targets only** (`--lib`), and the internal `mod` tree inside one module file is out of scope. Needs `cargo-modules`; a missing `cargo-modules` FAILS (never skips) | Break the cycle — the router layering rules in `tools/router-layers.toml` are the usual source |
| machete | fast | `cargo machete` | Unused dependencies in Cargo.toml files (stale ignore entries are caught by the `deps` step, `tests/machete_ignores.rs`) | Remove the unused dependency (or actually use it) |
| typos | fast | `typos` | Typos in tracked text (excludes per `_typos.toml`: conformance golden/fake-engine, test fixtures, logs, target) | Fix the typo; add to `_typos.toml` only if the spelling is intended |
| taplo | fast | `taplo fmt --check` | Unformatted TOML: all Cargo.toml + `tools/*.toml` (`.taplo.toml`) | Run `taplo fmt`, commit the result |
| dup | fast | `npx --yes jscpd@4` (`.jscpd.json`) | Rust duplicates of 12+ lines over 3% in `crates/` | Factor the duplicate into one place (plan §3: single sources) |
| test | fast | `cargo nextest run --workspace` | Failing or missing tests; bounded by `.config/nextest.toml` slow-timeout (30s period, 4 strikes). Does not run doctests — see `doctest` | Fix the failing test |
| doctest | fast | `cargo test --doc --workspace` (timeout 600) | Failing doc examples (nextest does not run doctests) | Fix the failing doc example |
| miri | slow | `cargo +nightly miri test -p CRATE` | Undefined behaviour in crates listed in `tools/miri-crates.txt` (empty file = skip) | Fix the UB Miri reports |
| mutants | slow | `cargo mutants --in-diff` vs `git diff $(git merge-base main HEAD)` | Surviving mutants in changed Rust code = tests too weak; covers tracked changes vs the merge base, working tree included — untracked files are not covered until added; total budget `MUTANTS_BUDGET_S` (default 1200s), per-mutant timeout 120s; runs under `systemd-run --user --scope -p MemoryMax=<MemAvailable/4, 4..64>G` at OOM score 1000 (`choom`), and refuses to run uncapped (a mutant once grew a test to 221 GB); no tracked Rust changes = skip | Strengthen the tests that missed the mutant |
| fuzz | slow | `cargo +nightly fuzz run TARGET -- -max_total_time=30` | Panics/UB found by fuzzing crates with a `fuzz/` subdir (none = skip) | Fix the crash the fuzzer found |
| loom | slow | `RUSTFLAGS="--cfg loom" cargo test` | Concurrency bugs in crates listed in `tools/loom-crates.txt` (empty file = skip) | Fix the interleaving loom found |
| coverage | slow | `cargo llvm-cov nextest --workspace --summary-only` | Untested code (summary only) | Add tests for uncovered critical paths |

Skips always state their reason. Scratch output lives under `logs/tmp/`.

The `nvml-wrapper`/`nix`/`libc` and HTTP-crate rules in `tests/externals.rs`
are **crate-name rules**: they match dependency names in `cargo metadata`, so
they catch honest edits, not a determined rename or a dependency pulled in
transitively under another name. They are a guardrail, not a sandbox.

Every cargo call in `tools/check.sh` goes through `cargo_run`, which runs it at `oom_score_adj` 1000 (`choom -n 1000`), the score the live router gives its engines, so a runaway build or test is the kernel's OOM victim instead of the router (plan §7). `tools/check.sh --self-test-runner` prints the score.
