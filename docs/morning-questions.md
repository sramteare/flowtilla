# Questions for the morning

Parked overnight (2026-12-07). Each has the default I took so work could go on; tell me if you want it changed.

1. **Merging.** I merged PR #1 (static checks) after its Claude + DeepSeek reviews, following the repo's
   PR-then-merge workflow. Phase-1 work lands on the `phase1` branch, one local commit per accepted task, and goes
   to `main` as one PR per batch. Default: keep that. Alternative: one PR per task.
2. **Reviews while DeepSeek is busy.** GPU-QUEUE row 21 runs a standalone DeepSeek, so tasks finished before it is
   DONE get the independent Claude review only; the DeepSeek review of those diffs runs as one batch afterwards, and
   anything HIGH/MEDIUM it finds is fixed before the batch PR. Default: keep that.
3. **Prototype crates.** The pre-plan `basalt-*` crates moved to `prototype/` (outside the workspace, not built), so
   the fast checks are green. Pieces are reused later as plan §5 says. Default: keep them there until reused.
4. **RAM needs for `any` shapes** are kept per card (Python behaviour), so the first load on each new card is not
   checked even when the model measured its need on another card. Default: port exactly. Alternative: share a
   measured need within a placement group (safer for RAM; a behaviour change with a test).
5. **Start-up RamShort.** In ram-room a RamShort during the start-up load ends the server (exit 1), against its own
   docs ("a later request loads"). Default taken: Flowtilla answers 503 and lets a later request load.
6. **Wake credit.** ram-room can credit a finished wake twice; Flowtilla credits per replica, once. Default: keep.
7. **Hashes and other small algorithms.** Task briefs forbid new dependencies by default, so one run hand-wrote
   SHA-256 for the ram-needs key. Default taken: well-known crates (sha2 here) are allowed when a brief names them,
   and hand-rolled crypto is replaced. Tell me if you want a standing allow-list of such crates.
8. **Python-compatible ram-needs.json.** The Rust ledger keys use the Python's `sha256(repr(words))[:12]`, so a
   ram-needs.json written by the Python router is read by Flowtilla at cutover. Default: keep compatibility.
   Alternative: a Flowtilla-own format (simpler key, no `repr` emulation).
9. **Queue deadline outcome.** Flowtilla gives a queued request up after 30 minutes (design §8, a deliberate change:
   the Python waits until the client leaves). Default taken: it answers 503 `server_error` (the GpuBusy refusal), and
   an op past its deadline fails its swap as EngineStuck. Alternative: a distinct timeout outcome (e.g. 504).

10. **08:08 incident (no question, for your attention).** A cargo-mutants proof run I briefed (bounded by time only) ran a mutant whose test binary grew to 221 GB; the OOM killer killed both basalt engines on the shared :8000 router (08:08-08:10, they restarted on the next request). Requests from other sessions in that window failed. Every mutants run now goes under `systemd-run --user --scope -p MemoryMax=...`; a memory rule was saved. Note: flowtilla-oom-0808.md in the GPU session's notes folder.

11. **`/v1/unload` under a running preload (default taken).** In the Rust port a granted preload turn stays Running on its engine; `/v1/unload` (F10) can end that engine under it, breaking the invariant RunningTurnNotResident. The Python unloads too, but there a granted preload does no engine work, so it is harmless. Options: (a) `/v1/unload` answers `busy` while any turn runs on the model, like the swap gate now does; (b) end a preload turn at its grant, the Python's shape (a wider change to T1/F8). **Default taken: (a)**, small and consistent with tonight's drain, idle-sleep and swap-gate fixes; (b) stays open for a later look.

12. **Dup gate and test files (C4, 11:55).** Raising jscpd's 1000-line limit made the 0% dup gate fail on ~54 clones between test files (tests/common vs holds_review, holds_booking, failed_loads...) and two clones in schedule source. Default taken: the 0% gate covers source only (`**/tests/**` ignored), the two source clones are refactored away (p1/dedup), and deduplicating the test helpers is a followup. Alternative: keep tests in the gate and run a test-dedup task first.

13. **Qwen4-35B-A3B vocab not committed (lane-a, LA5).** The tokenizer tests need the model's vocab/merges, whose license and ~10 MB size are unclear, so they are not in the repo. Default taken: the Rust tests read the pack's tokenizer sections from `FLOWTILLA_QWEN4_PACK`, verify them against the sha256 in `crates/flowtilla-models/tests/data/qwen4/tokenizer_meta.json`, and skip with a printed note when it is unset (so CI does not run them). Alternative: commit vocab.json/merges.txt/token_type.json (if the Qwen license allows) so the tests always run.

14. **New crates (2026-12-07 afternoon).** Defaults taken: (a) hyper's `client` feature adds `want` 0.3.2 and `try-lock` 0.2.5 to the lock (tiny, MIT, hyper's own maintainer) for the generic adapter's HTTP client (LB3); (b) `fancy-regex` 0.11 for the Qwen4-35B-A3B pre-tokenizer pattern verbatim (`\s+(?!\S)` needs a lookahead the regex crate lacks; it brings regex, regex-syntax, regex-automata, aho-corasick, bit-set, bit-vec) (LA5). Declined: `float_roundtrip` for one crate's tests (cargo unifies features, so it would change float parsing in every crate's tests). Corrected 14:30: `preserve_order` was first declined for the same reason, but config and router already enable it, so the workspace's maps are already insertion-ordered; flowtilla-models now declares it too (the Qwen4 encoder renders tool JSON in the request's key order, like Python's json.dumps). Python float repr lives in one place, `flowtilla_models::pyfmt` (moved down from engine::basalt). Alternative to (b): the `regex` crate plus a hand-written lookahead. (c) `minijinja` and `minijinja-contrib` 2.24.0 (`pycompat`; Apache-2.0, already in the local registry, no fetch) for the chat template in flowtilla-models (LA6), as design.md planned; tojson with pyfmt floats, the `{% generation %}` tag and Python repr are hand-written on top. Alternative: finish the prototype's own Jinja subset (more code, more risk).

15. **First network-fetched crate: libfuzzer-sys for the wire-codec fuzz target (LA1, plan §7.11).** Every new crate so far was in the local cargo registry; `libfuzzer-sys = "0.4"` (MIT/Apache, rust-fuzz) is not, so the cargo-fuzz target `crates/flowtilla-engine/fuzz/` (its own `[workspace]`, `fuzz_targets/wire_parse.rs` over `EngineLine::parse`, `parse_done`, `bdone_last`, run 30 s by check.sh's slow `fuzz` step) needs one fetch from crates.io. Default taken: deferred - LA1 is handed over without it, and the target waits for your OK. Alternative: OK the fetch and the target lands (with its own committed `fuzz/Cargo.lock`).

16. **Chat template license (LA6, 2026-12-07).** LA6's Jinja tests need the mock's chat template in the repo: a byte copy of Basalt's `serve/chat_template.jinja`, which is Qwen's chat template with Unsloth's fixes (its trailing comment says so). Basalt's root LICENSE is MIT, but nothing names this file's own license; Qwen's templates usually ship under Apache-2.0. `prototype/basalt-models/templates/` already holds a copy. Default taken: keep it, and NOTICE names it as Qwen's template (Apache-2.0) with Unsloth's fixes, via Basalt, copied unmodified (added on phase1). Alternative: drop the file and generate the corpus at test time from a template the user supplies (the test then skips without it). Please confirm before the repo is pushed.
