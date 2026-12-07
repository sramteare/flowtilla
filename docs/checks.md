# Static checks

Run: `tools/check.sh [fast|slow|all|versions] [--only STEP]...` (default
`fast`). Every step prints `== STEP` then PASS/FAIL/SKIP; full output goes to
`logs/check/<step>.log` (last 30 lines are printed on FAIL). All steps run
even after a failure; the script exits 1 if any step failed. A missing
required tool is a FAIL naming the tool and how to install it.
`tools/check.sh versions` writes `tools/versions.txt`: one sorted version
line per tool.

Known state: the fast tier is red on main until the prototype `basalt-*`
crates are replaced — `fmt`, `clippy`, `taplo` (unformatted Cargo.tomls),
`test` (basalt-models template-corpus test vs the Python reference) and
`deny` (its only failures are the basalt crates' version-less path deps:
`allow-wildcard-paths` exempts private crates only, and the prototype crates
are public) all fail on prototype code; `deps`, `machete`, `typos` and `dup`
pass. nextest does not run doctests; the `doctest` step covers them.

| Step | Tier | Tool | What it catches | How to fix a failure |
| --- | --- | --- | --- | --- |
| fmt | fast | `cargo fmt --all -- --check` | Rust not formatted per `rustfmt.toml` (edition 2021, max_width 120) | Run `cargo fmt --all`, commit the result |
| clippy | fast | `cargo clippy --workspace --all-targets -- -D warnings` | Lints: workspace denials (`unwrap_used`, `expect_used`, wildcard matches, `dbg!`, `todo!`, unsafe) and `clippy.toml` disallowed types (plan §7: no shared locks) | Fix the reported lint; never silence a deny locally without a plan change |
| deny | fast | `cargo deny check` | RustSec advisories, licenses outside the allow list, wildcard deps, multiple versions (warn), non-crates.io sources | Update or replace the offending dependency; see `deny.toml` |
| deps | fast | `cargo test -p flowtilla-workspace-checks` | Edges between `flowtilla-*` crates not allowed by `tools/deps-allowed.toml` (plan §3); a `flowtilla-*` crate missing from the table | Move the code to satisfy the layering, or change plan §3 and the table together |
| machete | fast | `cargo machete` | Unused dependencies in Cargo.toml files | Remove the unused dependency (or actually use it) |
| typos | fast | `typos` | Typos in tracked text (excludes per `_typos.toml`: conformance golden/fake-engine, test fixtures, logs, target) | Fix the typo; add to `_typos.toml` only if the spelling is intended |
| taplo | fast | `taplo fmt --check` | Unformatted TOML: all Cargo.toml + `tools/*.toml` (`.taplo.toml`) | Run `taplo fmt`, commit the result |
| dup | fast | `npx --yes jscpd@4` (`.jscpd.json`) | Rust duplicates of 12+ lines over 3% in `crates/` | Factor the duplicate into one place (plan §3: single sources) |
| test | fast | `cargo nextest run --workspace` | Failing or missing tests; bounded by `.config/nextest.toml` slow-timeout (30s period, 4 strikes). Does not run doctests — see `doctest` | Fix the failing test |
| doctest | fast | `cargo test --doc --workspace` (timeout 600) | Failing doc examples (nextest does not run doctests) | Fix the failing doc example |
| miri | slow | `cargo +nightly miri test -p CRATE` | Undefined behaviour in crates listed in `tools/miri-crates.txt` (empty file = skip) | Fix the UB Miri reports |
| mutants | slow | `cargo mutants --in-diff` vs `git diff $(git merge-base main HEAD)` | Surviving mutants in changed Rust code = tests too weak; covers tracked changes vs the merge base, working tree included — untracked files are not covered until added; total budget `MUTANTS_BUDGET_S` (default 1200s), per-mutant timeout 120s; no tracked Rust changes = skip | Strengthen the tests that missed the mutant |
| fuzz | slow | `cargo +nightly fuzz run TARGET -- -max_total_time=30` | Panics/UB found by fuzzing crates with a `fuzz/` subdir (none = skip) | Fix the crash the fuzzer found |
| loom | slow | `RUSTFLAGS="--cfg loom" cargo test` | Concurrency bugs in crates listed in `tools/loom-crates.txt` (empty file = skip) | Fix the interleaving loom found |
| coverage | slow | `cargo llvm-cov nextest --workspace --summary-only` | Untested code (summary only) | Add tests for uncovered critical paths |

Skips always state their reason. Scratch output lives under `logs/tmp/`.
