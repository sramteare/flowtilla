# Modular engine architecture plan

Started 2026-12-20 (the user); revised the same day after two independent reviews (an agent that read only this plan
and the code, and Claude), before any implementation. Goal: make a Basalt release or a new model family a local,
predictable change instead of edits spread across shared files, without losing the compile-time checks the code has
today. Separate from `docs/plan.md`'s phases. It takes over phase 4's model-family rows (P4.3-P4.6, deferred to phase 4
here) and tracks the engine-update work as phase E, which is built on the engine upgrade track (EU).

## Why

On 2026-12-19/20 three changes showed where the cost of a change sits:
- the Muse Glimmer 1.5 dialect (#223) modified 13 existing source files, added 2, and modified 6 test files;
- merging Gemma 4 (phase4) with Glimmer (main) gave 38 conflict blocks in those same files (#228);
- Basalt 0.10.0 changed one reply word (PMATCH `:turn`); #224 ported it in `wire.rs` and `session/board.rs`, and also
  in the batch session (`batch_meet.rs`, `batch.rs`, `batch_admit.rs`, `batch_solo.rs`).

The router is engine-agnostic (it talks only to `ReplicaBackend`; the one literal is `owned_by: "basalt"` in the
router's `registry/slots.rs`). The dispatch points for one model family today (production code, not counting tests or
comments):

| Where | Dispatch on the family |
| --- | --- |
| `engine/basalt/pack/dialect.rs` | the selector: `DialectKind`, `dialect_for` (Python's ordered chain), `NOT_PORTED`, `video_pad`, `video_max_tokens` |
| `server/main.rs` | one 5-arm kit `match`, one dialect-only launch check (Glimmer's in-engine vision) |
| `server/basalt_kit.rs` | one shape-model builder per family, `render_of`'s `match` |
| `engine/basalt/render.rs` and `render/*.rs` | three `match`es on `RenderTemplate`, one render module per family |
| `engine/basalt/vision/prompt.rs` | one `MediaDialect` constant per family, plus family-specific hooks (`image_wrap`) |
| `engine/shaping/{close,shaper,parse_seam}.rs` | one constructor per family; a parser impl per family; `PState` grows per family (Glimmer's `Header`) |
| `models/*_dialect.rs` | the family's constants and parser; same names as Python's `Dialect` attributes, but types differ per module (for example `CALL_NEWLINES` is i32, usize or i64) |

A new family also often needs new shared capability, which no registry removes: Glimmer needed a pre-tokenizer pattern
(`models/bpe.rs`), Jinja's `{% generation %}` (`models/jinja.rs`), a JSON writer (`models/parse.rs`), a parser state
and an image-wrap hook. One friction stays whatever the architecture: Flowtilla re-implements Basalt's Python
`serve/` layer, so each `serve/` change is a port; EU1 (`engine-delta`) finds them, and this plan makes each port local.

## Design decisions (fixed by the review)

1. **Mirror Python's `Dialect` base class.** Basalt's `serve/models/__init__.py` defines `Dialect`: about 25 attributes
   with defaults (stop texts, reasoning close and wrap-up, answer lead, call newlines, image and video tokens, effort
   rules, caps) and about 9 overridable methods (template, parser, effort level, literal tags, image ids, video text,
   forced opening, template and format kwargs). Each family is one Python file overriding them. The Rust `Dialect` trait
   has one method per Python attribute or method, with Python's base value as the default, so a port reads side by side
   with its Python file.
2. **What stays shared, keyed by data, not by family:** the pre-tokenizer table in `bpe.rs` (Python keys it on the
   pack's `tokenizer.ggml.pre`, and families share patterns), the Jinja engine, the JSON writers. A family that needs a
   new shared capability gets it in its own PR first.
3. **Registry mechanism.** The generic `ShapeModel<T, P>` is already erased at `shaper_sinks` into a `SinkMaker`, so the
   registry needs no per-token dynamic dispatch: each entry is a static struct of plain function pointers (`matches`,
   `build_sinks`, `render_model`, `media`, ...) with the family's generics kept inside. One `dialects! { ... }` macro in one
   file writes both the `mod` lines and the static list, so registering a family is one line.
4. **Keep the compile-time guarantee.** Today a missing `match` arm is a compile error (the workspace denies
   `wildcard_enum_match_arm`); a list loses that. Its replacement: a test that every architecture in Basalt's
   `dialect_for` (v0.10.0, including `mistral5`, which `NOT_PORTED` lacks today) resolves to a registered dialect, to
   `NotPorted` or to `NoDialect`, and a test that every registered entry is reachable. Selection keeps Python's order
   (DeepSeek41 and the named families first, the Qwen family as the fallback, `py_repr` in the errors).
5. **Not now:** an `EngineAdapter` contract. The `Backend` trait already carries capabilities, health and metrics;
   `BackendKind` lives in `flowtilla-config`; there are two engine kinds and Python has no reference for a third. Phase
   3 below is a pure move instead. The contract is revisited when a third engine kind is real.

## Rules for every task

- **No behaviour change** in phases 2 and 3: every golden corpus stays byte-identical (checked by hash, not only by
  passing tests), and conformance and parity rows pass unchanged. A task that needs a golden changed is wrong.
- **Test churn kept out of the proof:** through phase 2 the per-family public functions stay as thin wrappers, so
  tests change only imports and constructors; the wrappers are deleted in a separate PR after the canary.
- One PR per task against `main`, each with an independent agent review, a DeepSeek check, `tools/precheck.sh` green
  and `typos` clean on touched files. Coding through opencode with local models (CLAUDE.md).
- A task on the live path ends with a canary on a spare card (EU4 once it exists) for DeepSeek, Glimmer and Qwen4. Plain
  Qwen and Gemma 4 are not live: they are covered by their goldens only.
- Claims: before starting a task, mark it CLAIMED here with the session and branch (no home paths).

## Ordering and dependencies

- Phase 1 can start now; it edits only `docs/` and a script.
- Phase 2's T2.1-T2.4 touch `models/`, `engine/basalt/render*`, `vision/prompt.rs` and `shaping/`; they may run while
  the EU lanes run. **T2.5 and phase 3 are blocked until EU2 and EU3 are merged** (they edit `server/main.rs`,
  `basalt_kit.rs`, `wire.rs` and `argv.rs`, which EU2 and EU3 are changing now).
- The engine-update tasks (phase E) are built on the EU track; T2.5 and phase 3 wait for E2-E4 (EU2 and EU3).

## Phase 1: Design and inventory

- [ ] T1.1 Inventory script: lists every dispatch point on the family (a `match`/`if` on `DialectKind` or
  `RenderTemplate`, a per-family constructor, impl or constant) in production code, and separately the shared
  capabilities each family uses. Diffed against Basalt v0.10.0's `dialect_for`, not only 0db0a4faa.
- [ ] T1.2 Design note `docs/modular-design.md`: the `Dialect` trait derived attribute by attribute from Python's base
  class (decision 1), with today's types normalised (one `EffortInput`, one integer type per attribute); the static
  registry entry and the `dialects!` macro (decision 3); the replacement for the compile-time check (decision 4); what
  stays shared (decision 2); the order of migration; and the cost against today's code.

Gate: the inventory covers every file #223 touched and every file the parked ERNIE work touches; the design note is
reviewed by the user and by DeepSeek.

## Phase 2: Dialect registry

- [ ] T2.1 The `Dialect` trait, the registry entry type, the `dialects!` macro and the coverage tests (decision 4), with
  today's five families registered through adapters over their existing code (no code moved yet).
- [ ] T2.2 Move Qwen and Qwen4 behind the trait (render, shaping texts, media values, kit), keeping their public
  functions as wrappers.
- [ ] T2.3 Move DeepSeek41.
- [ ] T2.4 Move Gemma 4 and Muse Glimmer.
- [ ] T2.5 (blocked until EU2 and EU3 merge) Replace the per-family `match`es in `server/main.rs`, `basalt_kit.rs`,
  `render.rs`, `vision/prompt.rs` and `shaping/*.rs` with registry lookups; `PState`'s family-specific states become
  part of the family's parser.
- [ ] T2.6 Delete the wrappers, after the canary, in their own PR.
- [ ] T2.7 Acceptance: port ERNIE from its parked commit (`p4/ernie`, ERNIE-only, on top of main) onto the registry.

Gate: goldens byte-identical through T2.6; canary green on the three live models; in T2.7, ERNIE lands as one models
module, one engine module, one registry line and its test data, with any new shared capability in a separate,
earlier PR.

## Phase 3: Basalt launch out of `main.rs` (pure move)

- [ ] T3.1 (blocked until EU2 and EU3 merge) Move `basalt_backend` and its helpers from `server/main.rs` (6.9k lines)
  into `server/src/basalt_launch.rs`. No logic change.

Gate: the diff is a move (checked with `git diff --color-moved`); precheck green.

## Phase 4: Model families on the registry (on demand)

Each family is done only when the user decides to serve that model, as a dialect module per phase 2's gate.

- [ ] T4.1 ERNIE 5.5 Flash (was P4.3): done by T2.7.
- [ ] T4.2 GLM-5.3-Flash (was P4.4): its parked commit on `p4/glm` (GLM-only, on top of main) is the starting reference.
- [ ] T4.3 Hy4-flash (was P4.5).
- [ ] T4.4 Inkling 2 (was P4.6).
- [ ] T4.5 Mistral 5 (in Basalt v0.10.0's `dialect_for`; not yet in Flowtilla's not-ported list).

Gate (per family): Python-made goldens for render, parser and tokenizer; one real-model GPU check.

## Phase E: Engine updates (tracked here, built on the engine upgrade track)

The engine side of the same goal: a Basalt release reaches a live model only after its changes are found, ported,
gated, canaried and promoted one model at a time. These tasks are built on the EU track (`docs/plan.md`, "Engine
upgrade track") by the session that claims those rows; this plan tracks them so the whole picture is in one place, and
phases 2 and 3 above depend on E2-E4 merging first. Tick a task here when its EU row is DONE.

- [ ] E1 Detect what a release changed: `engine-delta` (EU1) re-runs every golden generator against the new tag and
  classifies the `serve/` diff into must-port, shared and per-family changes.
- [ ] E2 Version gate (EU2, first PR): the adapter reads the engine version at launch, refuses an unverified newer engine
  unless the model allows it, and counts reply words it does not understand on `/metrics`.
- [ ] E3 Wire reading by protocol (EU2, second PR): prefer additive parsing plus E2's gate; split into per-protocol codecs
  only where one word means different things in two versions, keyed on a protocol id so EU7's handshake can replace
  version sniffing.
- [ ] E4 Per-model engine binary (EU3): an `engine-bin` key per model in the config, replacing the live wrapper script.
- [ ] E5 Launch-flag probe (EU8): wire the ported `--list-flags` probe (`engine/basalt/probe.rs`) into launch, so the
  argv follows what each engine binary supports. Today `server/main.rs` passes `None`, so production never probes and
  the live engines run without `--grammar on` although the 0.7.2 binary supports it (checked 2026-12-20). This changes
  the launched argv: it is a behaviour fix, checked on a canary first. (It replaces this plan's first draft's hand-kept
  flag table, which contradicted both Basalt and the ported probe.)
- [ ] E6 Canary (EU4): one model on the candidate engine on a spare card, checked and compared against the current engine.
- [ ] E7 Promotion and rollback (EU5): move one model by config, roll back in one step, with an automatic rollback signal.
- [ ] E8 The 0.10.0 catch-up (EU6), the pipeline's first run: `context_kv_room` as a 400, union-schema tool decoding,
  the slot hint, the slot-choice log line, and a decision on the media cache.
- [ ] E9 Versioned wire handshake (EU7, phase 6): engine and router agree a protocol at launch; the engine half lands
  upstream in Basalt first.

Gate: one Basalt release goes from tag to one promoted live model through E1-E7, with its delta report, canary report
and a rehearsed rollback; E8 is that first run.

## Moved out of this plan

- **Engine profiles** (P4.12): data files for the generic adapter, not adapters; back in `docs/plan.md` as independent
  work.
