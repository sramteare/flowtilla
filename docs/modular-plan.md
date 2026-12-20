# Modular engine architecture plan

Started 2026-12-20 (the user). Revision 3, the same day, before any implementation. It folds in four reviews: an
independent Claude agent that read only the plan and the code; Claude's own; Muse Glimmer 1.5 (through opencode, read
only); and Claude Fable 5.2, which was shown only the code and `docs/plan.md` as they stood before this plan existed
and reached the same architecture on its own. A DeepSeek review is still to be folded in.

Goal: make a Basalt release, or a new model family, a local and safe change. Today one family is spread over about a
dozen shared files, and the Basalt wire contract has no version. The fix keeps the compile-time checks the code has
now. This plan is separate from `docs/plan.md`'s phases. It takes over phase 4's family rows (P4.3-P4.6) and tracks the
engine-update work as phase E, which is built on the engine upgrade track (EU).

## Why

- The Muse Glimmer 1.5 dialect (#223) modified 13 existing source files, added 2 and modified 6 test files.
- Merging Gemma 4 (phase4) with Glimmer (main) gave 38 conflict blocks in 11 files (#228). Every one was two branches
  appending an arm to the same closed list: the workspace denies `wildcard_enum_match_arm`, and each family adds a
  variant to `DialectKind` and `RenderTemplate`.
- Basalt 0.10.0 added a `:turn` suffix to PMATCH entries. Every follow-up turn failed until #224, which touched six
  source files (`wire.rs`, `session/board.rs`, `batch_meet.rs`, `batch.rs`, `batch_admit.rs`, `batch_solo.rs`).
  Python goldens could not have caught it: the line comes from Basalt's C++ engine (`src/program/serve/commands.cpp`),
  and Python's own reader gives the same result on old lines.

What holds: the crate edges are enforced, and the router talks only to `ReplicaBackend`, which is blanket-implemented
for every `Backend`. The router has no code-level Basalt reference; its only Basalt literal is the placeholder row's
`owned_by: "basalt"` (`registry/slots.rs`), and the server also writes that literal in two places.

### Where one family lives today (production code)

| Python `Dialect` member | Rust location |
| --- | --- |
| `dialect_for`, `video_pad`, `video_max_tokens` | `DialectKind` and the selector, `engine/basalt/pack/dialect.rs` |
| `reasoning_close`, `reasoning_wrap_up`, `answer_lead`, `call_newlines` | `DialectTexts::<family>()`, `engine/shaping/close.rs` |
| `stop_texts`, `reasoning_ban`, `forced_call_ends_reply`, `nothink_lead` | `ShapeDialect::<family>()`, `engine/shaping/shaper.rs` (three constructors; Qwen and Qwen4 inline in `server/basalt_kit.rs`) |
| `image_pad`, `image_start`, `video_*` | five `MediaDialect` constants, `engine/basalt/vision/prompt.rs`; the Glimmer-only `image_wrap` stands in for Python's `image_ids()` |
| `template()`, `template_kwargs`, `effort_level`, `forced_opening`, `literal_tags`, `caps` | the `RenderTemplate` enum and `RenderModel`, `engine/basalt/render.rs` (three per-family `match`es: `media_dialect`, `join_text`, `render_text`); three render modules (`render/deepseek41.rs`, `gemma4.rs`, `museglimmer.rs`; Qwen and Qwen4 are inline); `caps_json` per module |
| `parser()` | one `impl ShapeParser` per family, `engine/shaping/parse_seam.rs`; the family's own states map into the shared `PState` |
| assembly | one kit function per family, `server/basalt_kit.rs`; `render_of`; stop-text constants and marks |
| wiring | a five-arm `match` with near-identical bodies, `server/main.rs`; `template_source_of`; a Glimmer-only vision check (`museglimmer_vision_check`) |
| media at request time | `media_dialect(&model.template)`, `engine/basalt/backend/session_run_media.rs` |
| pre-tokenizer | an `if pre == ...` chain, `models/bpe.rs` |
| the family's constants and parser | `models/<family>_dialect.rs`. Python's attribute names, but types differ: `CALL_NEWLINES` is i32, usize or i64; `effort_level` returns `EffortInput`, `String` or `Result<String, String>`; `EffortInput` is defined twice |

A new family also often needs new shared capability, which no registry removes. Glimmer needed a pre-tokenizer
pattern, Jinja's `{% generation %}`, a JSON writer and an image-wrap hook. One friction stays whatever the architecture:
Flowtilla re-implements Basalt's Python `serve/` layer, so each `serve/` change is a port. Phase E makes those ports
easy to find and check.

## Design decisions

1. **The `Family` trait mirrors Python's `Dialect` class.** Python's base class (`serve/models/__init__.py`) has 24
   attributes with defaults and 10 methods; each family is one file overriding them.
   - In Rust the data attributes become one `DialectSpec` struct with Python's names and one type per attribute (one
     `EffortInput`, one integer type for `call_newlines`). Fields have no defaults unless Python's base class gives one,
     so a missing value is a compile error in the family's own file.
   - The behaviour members become trait methods: `parser`, the renderer, `effort_level`, `forced_opening`,
     `literal_tags`, `image_ids` and `video_text`.
   - Two Python members have no per-family Rust counterpart: `format_kwargs` (the JSON writer is shared) and
     `parser_for_prompt` (the parser factory signature covers it). These are stated exceptions, not "one method per".

2. **Signatures are fixed in T1.2, before any phase-2 task.** The sketch:
   - `trait Family { type Parser: ShapeParser; fn spec(&self) -> &DialectSpec; fn parser(...) -> Self::Parser;
     fn build(&self, sections, settings) -> Result<Built, KitError>; fn check_pack(...) -> Result<(), String>; ... }`.
   - An object-safe `DynFamily` with a blanket impl erases the parser type once per request into the existing
     `SinkMaker`, as `shaper_sinks` does today. The per-token loop stays monomorphised: the same pattern as
     `Backend` to `ReplicaBackend`.
   - **One build per model, one tokenizer leak.** `build` returns the sink maker, the leaked `&'static Bpe` and the
     renderer from that same tokenizer. A second `tokenizer_of` call per model is not allowed. Today each kit leaks its
     `Bpe` once and `main.rs` hands that same reference to `render_of`.
   - **The renderer is `dyn`** and returns the rendered text. It runs once per request, so dispatch cost does not
     matter. `RenderTemplate` and its three `match`es are deleted, including the media lookup in
     `session_run_media.rs`; otherwise the registry would only add a layer.
   - **`PState` stays the Shaper's shared vocabulary.** Each family's mapping into it moves with its parser impl.

3. **Where a family's code lives.** Recommended: `crates/flowtilla-engine/src/basalt/families/<name>/` holds the
   render, parser impl, spec, media and kit pieces. The pure constants and the parser state machine stay in
   `flowtilla-models`, which keeps depending on no other flowtilla crate, so plan §3's rule ("models only if shared")
   still holds.
   - The alternative is to move `ShapeParser` and `PState` down into models, so a family is one directory. That puts
     render code in models and changes §3's wording.
   - **Open decision for the user.** Default: the engine-crate directory.

4. **The registry is an ordered selector, not a set of booleans.**
   - `pub static FAMILIES: &[&dyn DynFamily]` is an explicit list in one file, one line per family. No link-time
     registration (`inventory` or `linkme`): detection order is semantic, and a list is easier to debug.
   - Each entry's `claims(arch, template, protocol)` returns a discriminated result (named, Qwen4-by-template,
     Qwen fallback). The selector walks entries in Python's `dialect_for` order: named architectures first; Qwen4 by
     its protocol or by rendering the template and checking the `<think></think>` ending; the Qwen family as the
     fallback. The error texts keep `py_repr`.
   - The not-ported list stays a list, separate from the registry.

5. **Keep the compile-time guarantee.** A missing `match` arm is a compile error today, and a list loses that. The
   replacements:
   - required trait methods and `DialectSpec` fields;
   - a coverage test against Basalt's `dialect_for` with three outcomes kept distinct. Ported architectures resolve to
     `Ok`. Known-but-unported ones resolve to `NotPorted`: `ernie55`, `glm5next`/`glm5-next`, `hy4flash`/`hy_v4_flash`,
     `inkling2`, and `mistral5`, which is missing from `NOT_PORTED` today, so it currently comes out as `NoDialect`.
     Unknown ones resolve to `NoDialect`. The architecture list is generated from the pinned Python, not hand-kept;
   - a test that reaches Qwen4 through its template probe;
   - a registry-driven test that requires `tests/data/<family>/{render,parser,tokenizer}_corpus.json` for every entry.
     It replaces the exhaustive-match and case-count tests that conflicted in #228.

6. **Shared capabilities stay shared, keyed by data.**
   - `bpe.rs`'s `if pre == ...` chain becomes a `PRE_TOKENIZERS` table (name, patterns, `ignore_merges`), mirroring
     Python's dict and set.
   - Jinja and the JSON writers stay shared.
   - A family that needs a new capability gets it in its own PR first.

7. **Not now: an engine-adapter contract.** The `Backend` trait already carries capabilities, health and metrics;
   `BackendKind` lives in `flowtilla-config`; there are two engine kinds. Phase 3 is a move plus a facts
   consolidation, and the contract is revisited when a third engine kind is real.

## Rules for every task

- **No behaviour change** in phases 2 and 3. Every golden corpus stays byte-identical, checked by
  `git diff --exit-code` over `tests/data/**` and the fixture outputs, not only by passing tests. Conformance and
  parity rows pass unchanged. A task that needs a golden changed is wrong.
- **Wrappers call the registry.** Through phase 2 the per-family public functions stay as thin wrappers that call the
  registry, not the other way round, so the live path goes through the registry from T2.2. A test asserts the registry
  entry is exercised. Tests change only imports and constructors; the wrappers are deleted in their own PR after the
  canary.
- One PR per task against `main`, each with an independent agent review, a DeepSeek check, `tools/precheck.sh` green
  and `typos` clean on touched files. Coding through opencode with local models (CLAUDE.md).
- **Canary:** a task on the live path ends with one on a spare card for DeepSeek, Glimmer and Qwen4. Use EU4 once it
  exists; before then, the GPU check used for #223 and #224. Plain Qwen and Gemma 4 are not live: their goldens cover
  them.
- **Claims:** before starting a task, mark it CLAIMED here with the session and branch (no home paths).

## Ordering, dependencies and freezes

- Phase 1 can start now. It edits `docs/` and adds one inventory script under `tools/`.
- Phase E's E1-E5 run on the EU track now; they don't touch family files.
- **Phase 2 runs in a quiet window, not as a parallel lane.** While T2.1-T2.5 run, the shared family files (the table
  above) are frozen for other work. A refactor running beside family work causes the same conflicts it removes. The
  parked ERNIE and GLM work waits until after T2.5.
- **T2.5 and phase 3 are blocked until EU2 and EU3 merge.** They edit `server/main.rs`, `basalt_kit.rs`, `wire.rs` and
  `argv.rs`, which EU2 and EU3 are changing now.
- Phase-2 canaries need EU4, or the interim GPU check.

## Phase 1: Design and inventory

- [ ] T1.1 Inventory script (`tools/`): lists every dispatch point on the family in production code (a `match` or `if`
  on `DialectKind` or `RenderTemplate`, a per-family constructor, impl, constant or kit function), and separately the
  shared capabilities each family uses. Its universe is production `src/`; tests and data are listed apart. Its
  reference is Basalt v0.10.0's `dialect_for`, not only `0db0a4faa`.
- [ ] T1.2 Design note `docs/modular-design.md`: decisions 1-7 written out, with the full `Family`, `DynFamily` and
  `DialectSpec` definitions (every field and method signature), the built type, the selector's result type, the
  unified `EffortInput` and integer types, the crate home (decision 3, after the user's call), the coverage tests, the
  migration order, and the cost against today's code.

Gate:
- The inventory covers every production file #223 touched, and every file the parked ERNIE commit touches. That
  commit is on the local branch `p4/ernie` (`cfd1aafa`); it is not on GitHub.
- The design note is reviewed by the user and by DeepSeek.

## Phase 2: Family registry (a quiet window)

- [ ] T2.1 `DialectSpec`, the `Family` and `DynFamily` traits, the ordered selector, the `PRE_TOKENIZERS` table and the
  coverage tests (decision 5), with `mistral5` added to the not-ported list. The five families are registered beside
  the existing enums.
- [ ] T2.2 Move Qwen and Qwen4 behind the trait (spec, parser impl and `PState` mapping, renderer, media, kit). Their
  old public functions become wrappers over the registry.
- [ ] T2.3 Move DeepSeek41.
- [ ] T2.4 Move Gemma 4 and Muse Glimmer.
- [ ] T2.5 (blocked until EU2 and EU3 merge) Delete `DialectKind`, `RenderTemplate` and every per-family dispatch:
  - the `match`es in `server/main.rs` and `basalt_kit.rs`, and `template_source_of`;
  - the render arms in `render.rs` and the media lookup in `session_run_media.rs`;
  - the `DialectTexts` and `ShapeDialect` constructors;
  - the per-family `ShapeParser` impls in `parse_seam.rs`;
  - the stop-text constants and marks;
  - the effort hooks and `caps_json`.

  Glimmer's vision check becomes its `check_pack`.
- [ ] T2.6 Delete the wrappers, after the canary, in their own PR.
- [ ] T2.7 Acceptance: port ERNIE from its parked commit onto the registry.

Gate:
- Goldens byte-identical through T2.6.
- Canary green on the three live models.
- In T2.7, ERNIE lands as one family directory, its pure models module, one registry line and its test data. Any new
  shared capability arrives in a separate, earlier PR.
- "One family directory" contains the spec, the parser impl and its `PState` mapping, the renderer, the media values,
  the caps, the effort hook, the kit and `check_pack`.

## Phase 3: Basalt launch out of `main.rs`

- [ ] T3.1 (blocked until EU2 and EU3 merge) Move the Basalt launch code out of `server/main.rs` (6.9k lines) into a
  module in `flowtilla-server`, as a move with no logic change.
  - What moves: `basalt_backend` and its helpers (`template_source_of`, `grammar_on`, `kit_settings`,
    `basalt_cache_dir` and the rest of that block), plus `CheckedBackend` and the Basalt arm of `check_model`.
  - Tests follow their functions, and visibility is set explicitly.
- [ ] T3.2 Consolidate the per-model facts. A `ModelFacts` type replaces `CheckedBackend` and the five per-model maps
  on `EngineFacts`. The unread feature fields of `Capabilities` (vision, tools, grammar, logprobs) are either read by
  the routes or deleted; keeping them unread is the worst option.

Gate:
- T3.1's diff is a move, checked with `git diff --color-moved`.
- Precheck green.
- T3.2 changes no response, checked by the conformance scenarios.

## Phase 4: Model families on the registry (on demand)

Each family is done only when the user decides to serve that model, as a family directory under phase 2's gate.

- [ ] T4.1 ERNIE 5.5 Flash (was P4.3): done by T2.7.
- [ ] T4.2 GLM-5.3-Flash (was P4.4): starting reference is the parked commit on the local branch `p4/glm` (`181b264f`),
  which has hand-written tests only, no Python goldens.
- [ ] T4.3 Hy4-flash (was P4.5).
- [ ] T4.4 Inkling 2 (was P4.6).
- [ ] T4.5 Mistral 5 (in Basalt v0.10.0's `dialect_for`).

Gate (per family): Python-made goldens for render, parser and tokenizer; one real-model GPU check.

## Phase E: Engine updates (tracked here, built on the engine upgrade track)

A Basalt release reaches a live model only after its changes are found, ported, gated, canaried and promoted one
model at a time. The EU session that claims the rows in `docs/plan.md` builds these. This plan tracks them, so the
whole picture is in one place; phases 2 and 3 wait for E3-E5.

Ticking: a task here is ticked when its EU row (or, for E3 and E4, its EU2 PR) is DONE.

### Detect

- [ ] E1 **Release delta** (EU1): re-run every golden generator against the new tag and classify the `serve/` diff.
- [ ] E2 **Parity tooling** (EU9):
  - one reference-pin file that every fixture script reads, instead of about 25 scripts each naming their own commit;
  - one golden runner (`--ref <tag> [--check] [--family X]`);
  - a manifest that lists, for each golden, the Python symbols it exercises and the Rust module that owns the port;
  - `engine-delta` hashing Python function bodies at the old and new refs, so it reports changed symbols with their
    Rust owners. That survives upstream file splits: `service.py` went from 2,743 to 636 lines and `process.py` from
    2,240 to 902.
  - New and touched Rust code cites `serve/x.py::Symbol` instead of line numbers. The roughly 2,400 existing line
    citations are not mass-rewritten.
- [ ] E3 **Wire tap and replay corpus** (EU10): a `--wire-tap` option records the engine's real stdin and stdout per
  model. Transcripts are stored per engine version under `tests/data/wire/<version>/` and replayed through the wire
  reader and the session state machines, asserting nothing is left not understood. This is the only check that covers
  the C++ emitter, and it is part of every promotion.

### Read the wire safely

- [ ] E4 **Parse PMATCH once, typed** (EU11): `EngineLine::Pmatch` carries entries `{ matched, held, turn }`;
  `SlotBoard` takes them. Delete the re-serialising in `batch_meet.rs` (`pmatch_fields`) and the second string parser
  in `board.rs`, the stricter one that broke on `:turn`. The turn flag folds into each slot's match value instead of a
  parallel `turns` list. Small, and it comes before E6.
- [ ] E5 **Version gate** (EU2, first PR): the adapter reads the engine version at launch and refuses one outside the
  verified range unless that model allows it; the allowance shows per model on `/metrics`. Reply words that aren't
  understood are counted per model.
- [ ] E6 **Wire profile** (EU2, second PR): a `WireProfile` built at READY from the engine version and the engine's
  `INFO` flags (fields such as `pmatch_turn`, `context_kv_room`, `media_cache`), with the verified version ranges in
  one file.
  - Parsing is **strict inside the verified range**: known forms only, both of them when a release adds one, never a
    lenient skip of unknown words, whose meaning could shift silently.
  - Separate per-protocol code only where one word means different things in two versions, keyed on a protocol id so
    E12's handshake can replace version sniffing.
- [ ] E7 **Per-model engine binary** (EU3).
- [ ] E8 **Launch-flag probe** (EU8): wire the ported `--list-flags` probe into launch. Today production passes
  `None`, so the live engines run without `--grammar on`, although the 0.7.2 binary supports it (checked 2026-12-20).
  It needs these decisions:
  - probe once per distinct binary and cache the result;
  - refuse when the engine has no flag list; run unchecked when the probe can't run;
  - a timeout;
  - also wire `check_engine_flags`, which is uncalled in production too.

  It changes the launched argv, so it goes on a canary first.

### Promote

- [ ] E9 **The 0.10.0 catch-up** (EU6), the pipeline's first run: `context_kv_room` as a 400, union-schema tool
  decoding, the slot hint, the slot-choice log line, and a decision on the media cache. It comes before E10 and E11 for
  that run, because a model can't be promoted onto 0.10.0 before 0.10.0 is ported.
- [ ] E10 **Canary** (EU4): one model on the candidate engine on a spare card, compared against the current engine,
  plus E3's replay corpus.
- [ ] E11 **Promotion and rollback** (EU5).

### Later

- [ ] E12 **Versioned wire handshake** (EU7, phase 6). Ask Basalt upstream now that every reply-format change comes
  with an `INFO` flag; that is what E6 reads in the meantime.

Gate: one Basalt release goes from tag to one promoted live model through E1-E11, with its delta report, its replay
corpus, its canary report and a rehearsed rollback. E9 is that first run.

## Later (phase 6): swap policy

With three models, two cards and one model that needs a whole card, the ported rule ("the queue head alone decides the
next model", `docs/design-rules-scheduling.md` S4) swaps often by design: 73 swaps in one evening on 2026-12-20. The
architectural part is to make the victim and ordering choice one pure function in the router core that weighs the
conversations a swap would lose (from `CONV` and the slot table), with the Python rule as the default. The rest is
policy and configuration.

## Moved out of this plan

- **Engine profiles** (P4.12): data files for the generic adapter. They are back in `docs/plan.md` as independent work.
