# Modular engine architecture plan

Started 2026-12-20 (the user). Revision 4, the same day, before any implementation. It folds in five reviews: an
independent Claude agent that read only the plan and the code; Claude's own; Muse Glimmer 1.5 and DeepSeek V4.1 Flash
(both through opencode, read only); and Claude Fable 5.2, which was shown only the code and `docs/plan.md` as they
stood before this plan existed and reached the same architecture on its own. Revision 4 adds the user's crate layout
(decision 3: a `flowtilla-families` crate) and DeepSeek's findings (explicit ordering, checkable gates, ERNIE's file
list, the pre-tokenizer key, a smaller trait).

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
| pre-tokenizer | an allow-list and an `if pre == ...` chain, `models/bpe.rs` (keyed on the `pre` field of the pack's `tokenizer.json`, default `qwen35`, read in `server/basalt_kit.rs`) |
| the family's constants and parser | `models/<family>_dialect.rs`. Python's attribute names, but types differ: `CALL_NEWLINES` is i32, usize or i64; `effort_level` returns `EffortInput`, `String` or `Result<String, String>`; `EffortInput` is defined twice |

A new family also often needs new shared capability, which no registry removes. Glimmer needed a pre-tokenizer
pattern, Jinja's `{% generation %}`, a JSON writer and an image-wrap hook. One friction stays whatever the architecture:
Flowtilla re-implements Basalt's Python `serve/` layer, so each `serve/` change is a port. Phase E makes those ports
easy to find and check.

## Design decisions

1. **The `Family` trait mirrors Python's `Dialect` class, for the members Rust uses.** Python's base class
   (`serve/models/__init__.py`) has 24 attributes with defaults and 10 methods; each family is one file overriding
   them. It is the reference for names and defaults, not a list to port in full.
   - `DialectSpec` holds the data attributes that a Rust code path reads today, with Python's names and one type per
     attribute (one `EffortInput`, one integer type for `call_newlines`). Fields have no defaults unless Python's base
     class gives one, so a missing value is a compile error in the family's own file.
   - The behaviour members Rust executes become trait methods: `parser`, the renderer, `effort_level`,
     `forced_opening`, `literal_tags`, `image_ids` and `video_text`.
   - Members with no Rust consumer stay out until one appears: `uses_template_source`, `format_kwargs` (the JSON writer
     is shared), `parser_for_prompt` (the parser factory signature covers it) and `marked_controls`. T1.2 lists each one
     and why. Where a port's signature differs from Python's (Glimmer's `image_ids` takes `(start, end, pad, rows)`,
     Python's takes `(tok, pad, rows)`), T1.2 records the difference.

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

3. **Where a family's code lives (decided by the user, 2026-12-20): a `flowtilla-families` crate.** All shared code
   stays in `flowtilla-models`; each model gets one directory, with its engine-specific part inside it:

   ```
   crates/flowtilla-models/      shared only: BPE tokenizer and the pre-tokenizer table, Jinja, JSON writers, pyfmt
   crates/flowtilla-engine/      family-agnostic machinery: shaping, sessions, wire, and the Family/DynFamily/Renderer traits
   crates/flowtilla-families/
       src/<model>/mod.rs              the shared part: DialectSpec values, parser state machine, effort, forced opening
       src/<model>/engines/basalt.rs   Basalt's part: Family impl, PState mapping, renderer, media, kit, check_pack
       src/registry.rs                 the ordered list of families, and dialect_for
   ```

   - **Dependencies:** models <- engine <- families <- server, with no cycle. `tools/deps-allowed.toml` gains
     `flowtilla-families = ["flowtilla-config", "flowtilla-engine", "flowtilla-models"]`, and the server gains
     `flowtilla-families`. The build enforces which side of the line a file is on.
   - **What moves:** today's `models/<family>_dialect.rs` (and their encoding/tool helpers, such as
     `deepseek41_encoding.rs`), the render modules `engine/basalt/render/<family>.rs`, the per-family `ShapeParser`
     impls, the `DialectTexts`/`ShapeDialect` constructors and `MediaDialect` constants, the kit functions in
     `server/basalt_kit.rs`, and `dialect_for` with its not-ported list.
   - **The engine needs no registry.** Its only runtime family dispatch is the media lookup in
     `session_run_media.rs`, through `RenderModel`'s template. `RenderModel` instead holds the family's
     `Arc<dyn Renderer>`, which also answers the media values, so the engine reads them from the model it was handed.
     The server picks the family through `families::registry` and hands the built model to the engine.
   - **Cost:** the engine's public surface widens where family code used crate-private items (for example
     `shaping/shaper.rs` has 26 `pub(crate)` items, `render/messages.rs` and `vision/prompt.rs` one each). T1.2 lists
     the items that become public and keeps that list short.
   - Plan §3 changes from "flowtilla-models (only if shared)" to "flowtilla-models holds shared infrastructure;
     flowtilla-families holds per-model code".

4. **The registry is an ordered selector, not a set of booleans.**
   - `pub static FAMILIES: &[&dyn DynFamily]` is an explicit list in `flowtilla-families/src/registry.rs`, one line per
     family. No link-time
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
   - a registry-driven test: each family entry names its Python-made render, parser and tokenizer corpora (wherever they
     sit today, for example `flowtilla-models/tests/data/qwen4/`), and the test requires them to exist and pass for
     every entry. The corpora are not moved, so the golden check stays a plain diff. It replaces the exhaustive-match
     and case-count tests that conflicted in #228.

6. **Shared capabilities stay shared, keyed by data.**
   - `bpe.rs`'s allow-list and `if pre == ...` chain become a `PRE_TOKENIZERS` table (name, patterns,
     `ignore_merges`), mirroring Python's `PRE_PATTERNS` (`tools/tokenizer.py`). The key is the `pre` field of the
     pack's `tokenizer.json` (default `qwen35`), as in Python's `serve/server.py`. T2.1 converts today's four entries
     (`qwen4`, `qwen35`, `joyai-llm`, `museglimmer`); Python also has `mistral5`, `tekken`, `hy_v4`, `inkling2`, `glm4`,
     `glm5` and `gemma4`, which phase 4 adds (T4.0).
   - Jinja and the JSON writers stay shared.
   - A family that needs a new capability gets it in its own PR first.

7. **Not now: an engine-adapter contract.** The `Backend` trait already carries capabilities, health and metrics;
   `BackendKind` lives in `flowtilla-config`; there are two engine kinds. Phase 3 is a move plus a facts
   consolidation, and the contract is revisited when a third engine kind is real.

## Rules for every task

- **No behaviour change** in T2.1-T2.6 and phase 3. T2.7 and phase 4 add a family; that adds behaviour and is
  outside this rule. Conformance and parity rows pass unchanged. A task that needs an existing golden changed is wrong.
- **Wrappers call the registry.** Through phase 2 the per-family public functions stay as thin wrappers that call the
  registry, not the other way round, so the live path goes through the registry from T2.2. A test asserts the registry
  entry is exercised. Tests change only imports and constructors; the wrappers are deleted in their own PR after the
  canary.
- One PR per task against `main`, each with an independent agent review and a DeepSeek check. Coding through opencode
  with local models (CLAUDE.md).
- **Every gate is a command,** and the PR description carries its output:
  - `tools/precheck.sh` green (fmt, clippy, nextest, doctests);
  - `tools/check.sh fast` green, which also runs `typos` and the paths check (`precheck.sh` does not run `typos`);
  - **goldens unchanged:** every fixture script run with `--check` against the pin, then
    `git diff --exit-code origin/main -- 'crates/*/tests/data/**'` (the corpora are spread over each crate's
    `tests/data/`, for example `flowtilla-models/tests/data/qwen4/` and `flowtilla-engine/tests/data/basalt_qwen/`);
  - **a move is a move** (T3.1, and the code moves in T2.2-T2.4): `git diff --color-moved=plain
    --color-moved-ws=allow-indentation-change` with every non-moved added or removed line either in an allow-list
    (`mod`, `use`, `pub`, paths) or explained in the PR.
- **Canary:** a task on the live path ends with one on a spare card for DeepSeek, Glimmer and Qwen4. Use EU4 once it
  exists; before then, the GPU check used for #223 and #224. Plain Qwen and Gemma 4 are not live: their goldens cover
  them.
- **Claims:** before starting a task, mark it CLAIMED here with the session and branch (no home paths).

## Ordering, dependencies and freezes

EU1-EU6 are claimed by the Claude session `engine-upgrade` ("do not start, redo or edit this row's work elsewhere";
`docs/plan.md`, Lane claims), and it has taken EU8 and EU11 as well. This plan never edits those rows' files while
they are claimed; it waits for them to merge.

| Task | Waits for | Why |
| --- | --- | --- |
| T1.1, T1.2 | nothing | docs and one `tools/` script |
| T2.1-T2.4 | T1.2 reviewed; EU6 merged, or EU6's owner confirms it is done in `models/`, `render*`, `shaping/` and `vision/prompt.rs` | EU6's owned files are "as each item needs" and may touch the files these tasks move |
| T2.5 | T2.4; EU2, EU3 **and** EU8 merged | they edit `server/main.rs` (EU2 also `backend/**`, EU3 the launch, EU8 `basalt_backend` and `argv.rs`) |
| T2.6 | T2.5; a canary (EU4, or the interim GPU check) | the canary proves the registry on the live models |
| T2.7 | T2.6; the shared-capability PRs ERNIE needs | see T2.7 |
| T3.1 | T2.5; EU2, EU3 and EU8 merged | it moves `basalt_backend`, which EU8 changes |
| T3.2 | T3.1 | |
| Phase 4 | T2.7; T4.0 for the pre-tokenizers it needs | |

- **Phase 2 runs in a quiet window, not as a parallel lane.** While T2.1-T2.5 run, the shared family files (the table
  above) are frozen for other work: a refactor running beside family work causes the same conflicts it removes. The
  parked ERNIE and GLM work waits until after T2.6.

## Phase 1: Design and inventory

- [x] T1.1 Inventory script (`tools/`): lists every dispatch point on the family in production code (a `match` or `if`
  on `DialectKind` or `RenderTemplate`, a per-family constructor, impl, constant or kit function), and separately the
  shared capabilities each family uses. Its universe is production `src/`; tests, test data and tools are listed
  apart. Its reference is Basalt v0.10.0's `dialect_for`, not only `0db0a4faa` (`pack/dialect.rs` still cites
  `0db0a4faa`). It also lists the members of `DialectSpec`/`Family` that each dispatch point needs (decision 1). CLAIMED (2026-12-20) by Claude session `modular-p1` (branch `claude/modular-p1-bf8084`).
- [x] T1.2 Design note `docs/modular-design.md`: decisions 1-7 written out, with the full `Family`, `DynFamily` and
  `DialectSpec` definitions (every field and method signature), the built type, the selector's result type, the
  unified `EffortInput` and integer types, the `flowtilla-families` layout and the engine items that become public
  (decision 3), the Python members left out and why (decision 1), the coverage tests, the migration order, and the
  cost against today's code. CLAIMED (2026-12-20) by Claude session `modular-p1` (branch `claude/modular-p1-bf8084`).

Gate:
- The inventory's production list includes every production `src/` file that #223 (`0e617a6b`) and the parked ERNIE
  commit touch: checked by comparing its output with `git diff --name-only` for each. The ERNIE commit is on the local
  branch `p4/ernie` (`cfd1aafa`); it is not on GitHub.
- The design note is reviewed by the user and by DeepSeek.

## Phase 2: Family registry (a quiet window)

- [x] T2.1 Create `flowtilla-families` (with its `deps-allowed.toml` entry and the plan §3 wording). Add
  `DialectSpec`, the `Family`, `DynFamily` and `Renderer` traits in the engine, the ordered selector, the
  `PRE_TOKENIZERS` table and the coverage tests (decision 5), with `mistral5` added to the not-ported list. The five
  families are registered beside the existing enums. Done: #262, live in checkpoint 5.
  - The registry's corpus test needs a Python-made corpus for every family. Gemma 4 has hand-written tests only
    (`flowtilla-families/tests/basalt_gemma4_render.rs`), so its render and parser goldens are made first, in their own
    PR (P4.2's open gate).
- [x] T2.1b Switch the engine off the family modules (added by the design note, section 14: T2.2's order did not
  compile while engine files still imported family modules). `RenderModel` renders through `Arc<dyn Renderer>`;
  `RenderTemplate`, `media_dialect` and `template_source_of` are gone. Done: #270, live in checkpoint 7.
- [x] T2.2 Move Qwen and Qwen4 into `flowtilla-families` (`qwen/`, `qwen4/`: spec, parser and `PState` mapping,
  renderer, media, kit). Their old public functions become wrappers over the registry. Done: #276, live in
  checkpoint 8 (the models-crate paths got no wrappers, since models cannot depend on families; every user moved).
- [x] T2.3 Move DeepSeek41. Merged into integration as #294 (2026-12-20), live with checkpoint 10.
- [x] T2.4 Move Gemma 4 and Muse Glimmer. Merged into integration as #301 (2026-12-21), with the manifest rust paths; goes live with checkpoint 11.
- [x] T2.5 Merged as #308 (2026-12-21), with its clippy fix #312; live with checkpoint 11. The pin test on the three live packs passes; the start-up log names each dialect by its spec name. (EU2, EU3 and EU8 are done) Delete `DialectKind`, `RenderTemplate` and every per-family dispatch:
  - the `match`es in `server/main.rs` and `basalt_kit.rs`, and `template_source_of`;
  - the render arms in `render.rs` and the media lookup in `session_run_media.rs`;
  - the `DialectTexts` and `ShapeDialect` constructors;
  - the per-family `ShapeParser` impls in `parse_seam.rs`;
  - the stop-text constants and marks;
  - the effort hooks and `caps_json`.

  Glimmer's vision check becomes its `check_pack`.
- [x] T2.6 Delete the wrappers, after the canary, in their own PR. Merged as #346 (2026-12-21): the five basalt_kit wrappers and the two EffortInput re-exports are gone; no test assertion changed.
- [x] T2.7 Acceptance: port ERNIE from its parked commit onto the registry. Merged as #339 (2026-12-21); phase 2 complete. The shared `ToolCall.arguments: Value` gap (NaN, Infinity, 1e400, big ints, -0) is declared and has a docs/followups.md entry. Earlier status (2026-12-21): goldens from v0.10.0 (52 render, 144 parser cases), fix round 1 done (Python-JSON values), check.sh fast green, waiting on its DeepSeek review. This adds a family, so it is outside the
  no-behaviour rule.
  - Allowed files: `crates/flowtilla-families/src/ernie55/**`, one line in `families/src/registry.rs`, one `mod` line
    in `families/src/lib.rs`, ERNIE's test data, and its family test. Any other file fails T2.7.
  - Shared pieces the parked commit adds elsewhere land first, each in its own PR: the JSON writer
    `py_json_dumps_value` in `models/parse.rs` (once `py_json_dumps_text_value`; the duplicate was removed in #343), and any tokenizer or Jinja addition.

Gate:
- T2.1-T2.6: goldens unchanged (the command in the rules); a canary green on the three live models before T2.6.
- T2.7: `git diff --name-only` against the allowed files above; ERNIE's Python-made goldens pass; one real-model GPU
  check if an ERNIE pack is available, otherwise a synthetic pack boot.
- "One family directory" contains the spec, the parser and its `PState` mapping, the renderer, the media values, the
  caps, the effort hook, the kit and `check_pack`.

## Phase 3: Basalt launch out of `main.rs`

- [x] T3.1 Merged as #327 (2026-12-21), live with checkpoint 12: the launch code moves to `crates/flowtilla-server/src/launch.rs`. (waits for T2.5; EU2, EU3 and EU8 are done) Move the Basalt launch code out of `server/main.rs` (6.9k lines) into a
  module in `flowtilla-server`, as a move with no logic change.
  - What moves: `basalt_backend` and its helpers (`template_source_of`, `grammar_on`, `kit_settings`,
    `basalt_cache_dir` and the rest of that block), plus `CheckedBackend` and the Basalt arm of `check_model`.
  - Tests follow their functions, and visibility is set explicitly.
- [x] T3.2 Done: merged as #350 (2026-12-21, in `main` with checkpoint 13, #353): `ModelFacts` replaces `CheckedBackend` and the per-model maps, and the four unread `Capabilities` fields are deleted (Python has no such refusal). Consolidate the per-model facts. A `ModelFacts` type replaces `CheckedBackend` and the five per-model maps
  on `EngineFacts`. The unread feature fields of `Capabilities` (vision, tools, grammar, logprobs) are either read by
  the routes or deleted; keeping them unread is the worst option.

Gate:
- T3.1's diff is a move (the move check in the rules).
- The rules' command gates.
- T3.2 changes no response, checked by the conformance scenarios.

## Phase 4: Model families on the registry (on demand)

Each family is done only when the user decides to serve that model, as a family directory under T2.7's gate.

- [x] T4.0 (2026-12-26: every listed pre-tokenizer is in Rust, and Gemma 4's SentencePiece path is ported with Python goldens over synthetic vocabularies (#428, live in checkpoint 22, main 4472aab3). 2026-12-30: checked against the real Gemma 4 vocabulary with no divergence: a release tokenizer corpus (73 special and control tokens as single ids, 51 texts, 8 chat prompts rendered with the checkpoint's own template) made by Python from a pack that Basalt v0.10.0's converter built from `google/gemma-4-12B-it`, replayed by `flowtilla-families --test gemma4_tokenizer`. 2026-12-21: for Mistral 5, the `mistral5` and `tekken` pre-tokenizers (#320), `none_effort` (#328) and `py_json_dumps_value` (#330) are merged; `response_format` now reaches the renderer and the text routes (#334, #335). The capabilities the other families need remain. Earlier: the pre-tokenizers are merged as #320, with Python goldens, and checked against the real Mistral 5 Nano pack; the rest remain) Shared capabilities for the remaining families, each in its own PR, before the family that needs it: the
  `PRE_TOKENIZERS` entries Python has and Rust lacks (`mistral5`, `tekken`, `hy_v4`, `inkling2`, `glm4`, `glm5`, and
  Gemma 4's SentencePiece path if it is not already covered), and any Jinja or JSON writer feature a family's goldens
  need. Basalt v0.10.0 ports shared by every family on a 0.10.0 binary, each with Python-made goldens (in `main` with checkpoint 15, #387): #381 (a non-strict tool's parameters are opened in the grammar, Basalt #1795) and #386 (`logit_bias` values as `%.9g` on the engine line). Two more ports belong to DeepSeek's 0.10.0 move rather than to a phase 4 family: #383 (orphan DSML parameters dropped when tools are offered, Basalt #3119) and #388 (the DeepSeek and Qwen4 renderer goldens pinned to v0.10.0, data identical; checkpoint 16).
- [x] T4.1 ERNIE 5.5 Flash (was P4.3): done by T2.7 (#339).
- [x] T4.2 GLM-5.3-Flash (was P4.4). Code merged (#403 pre-tokenizers, #408 the family with Python goldens for render, parser and tokenizer; in `main` with checkpoint 17). GPU check passed 2026-12-24: Unsloth's UD-IQ1_S GGUF converted to a pack, on Basalt 0.11.0 through checkpoint 17's router, with chat, reasoning, a tool call and its result, a forced call and streaming all correct. Known gap: `continued_reply` with thinking off, not ported for any family yet.
- [x] T4.3 Hy4-flash (was P4.5). Done, live in checkpoint 21 (main a3bbf063). Code: (#424: the `hy_v4` pre-tokenizer and the family, with Python goldens for render, parser and tokenizer split; #426: the release tokenizer corpus). GPU check passed 2026-12-24: the official `Hy4-flash-NVFP4.basalt` on a v0.10.0 engine built with `-DBASALT_MODELS=hy4flash`, beside the live models under a 29 GB memory cap (Basalt left about half the experts in the file); chat, reasoning on and off, a tool call and its result, a forced call, streaming, an image, and all 22 tags as single ids. Named divergences: one Hy4 suffix per process; the `vision/mmproj` refusal is not ported.
- [x] T4.4 Inkling 2 (was P4.6). Done, live in checkpoint 21 (main a3bbf063). Code: (#423: the `inkling2` pre-tokenizer and the family, with Python goldens for render, parser, tokenizer split and vision; #425: the release tokenizer corpus). GPU check passed 2026-12-24: `Inkling-2-Mini-NVFP4-MX8.basalt` on a v0.10.0 engine built with `-DBASALT_MODELS=inkling2`, on card 1 beside NemoChonk; chat, reasoning on and off (effort `none` still writes a short thinking block, as Basalt's doc says), a tool call and its result, a forced call, streaming, an image, and all 16 dialect tokens as single ids. Named divergence: `force_call_on_reopen` is not ported.
- [x] T4.5 Mistral 5 (in Basalt v0.10.0's `dialect_for`). Code complete and registered (#331, #337, #340); live as `nemochonk` on card 1, and since 2026-12-21 the coder for every lane, with a 512k window (`max-context` 524288) and a 55,000 MiB budget. The forced tool-call bug is fixed for every non-Qwen family (#351: each family's own forced opening, live in checkpoint 13), and Glimmer's forced call with thinking on is fixed as a deliberate divergence (#355, Python has the same bug). The soft stops (empty answers after reasoning at long context) are fixed (#418, live in checkpoint 20): a reader 64 events behind was cancelled silently and the client saw an empty `stop`; the token channel now holds 4096 and a cut-off ends as a 503. Checked on live: about 8,650 NemoChonk requests on checkpoint 20 with no `flowtilla::empty_written` or `flowtilla::too_slow` line. NemoChonk's mistakes are logged in its own doc.

Gate (per family): Python-made goldens for render, parser and tokenizer; one real-model GPU check.

## Phase E: Engine updates (tracked here, built on the engine upgrade track)

A Basalt release reaches a live model only after its changes are found, ported, gated, canaried and promoted one
model at a time. The EU session that claims the rows in `docs/plan.md` builds these. This plan tracks them, so the
whole picture is in one place. Which of these phases 2 and 3 wait for is in the ordering table above (EU2, EU3, EU6
and EU8; EU4 for the canary).

Ticking: a task here is ticked when its EU row (or, for E5 and E6, its EU2 PR) is DONE.

### Detect

- [x] E1 **Release delta** (EU1): re-run every golden generator against the new tag and classify the `serve/` diff.
- [x] E2 **Parity tooling** (EU9):
  - one reference-pin file that every fixture script reads, instead of about 25 scripts each naming their own commit;
  - one golden runner (`--ref <tag> [--check] [--family X]`);
  - a manifest that lists, for each golden, the Python symbols it exercises and the Rust module that owns the port;
  - `engine-delta` hashing Python function bodies at the old and new refs, so it reports changed symbols with their
    Rust owners. That survives upstream file splits: `service.py` went from 2,743 to 636 lines and `process.py` from
    2,240 to 902.
  - New and touched Rust code cites `serve/x.py::Symbol` instead of line numbers. The roughly 2,400 existing line
    citations are not mass-rewritten.
  - Status (2026-12-20): pin file and runner (#274), symbol delta (#278) and manifest (#283) merged; the `cite`
    gate (move- and copy-aware) followed. On the real 0.7 to 0.10 delta the manifest names goldens and Rust
    owners for 89 of 515 changed symbols, including the `context_kv_room` backport. Done: the `cite` step is in
    `tools/check.sh fast` (#292, move- and copy-aware), so new citations use `serve/x.py::Symbol`.
- [x] E3 **Wire tap and replay corpus** (EU10): a `--wire-tap` option records the engine's real stdin and stdout per
  model. Transcripts are stored per engine version under `tests/data/wire/<version>/` and replayed through the wire
  reader and the session state machines, asserting nothing is left not understood. This is the only check that covers
  the C++ emitter, and it is part of every promotion. Done: tap and replay #273, canary `--wire-tap` #279, real
  0.7.2 and 0.10.0 transcripts #282 (synthetic probes only, never live traffic), replaying with zero unknown words.

### Read the wire safely

- [x] E4 **Parse PMATCH once, typed** (EU11): `EngineLine::Pmatch` carries entries `{ matched, held, turn }`;
  `SlotBoard` takes them. Delete the re-serialising in `batch_meet.rs` (`pmatch_fields`) and the second string parser
  in `board.rs`, the stricter one that broke on `:turn`. The turn flag folds into each slot's match value instead of a
  parallel `turns` list. Small, and it comes before E6.
- [x] E5 **Version gate** (EU2, first PR): the adapter reads the engine version at launch and refuses one outside the
  verified range unless that model allows it; the allowance shows per model on `/metrics`. Reply words that aren't
  understood are counted per model.
- [x] E6 **Wire profile** (EU2, second PR): a `WireProfile` built at READY from the engine version and the engine's
  `INFO` flags (fields such as `pmatch_turn`, `context_kv_room`, `media_cache`), with the verified version ranges in
  one file.
  - Parsing is **strict inside the verified range**: known forms only, both of them when a release adds one, never a
    lenient skip of unknown words, whose meaning could shift silently.
  - Separate per-protocol code only where one word means different things in two versions, keyed on a protocol id so
    E12's handshake can replace version sniffing.
- [x] E7 **Per-model engine binary** (EU3).
- [x] E8 **Launch-flag probe** (EU8): wire the ported `--list-flags` probe into launch. Today production passes
  `None`, so the live engines run without `--grammar on`, although the 0.7.2 binary supports it (checked 2026-12-20).
  The policy, following the ported probe's two failure results:
  - probe once per distinct binary, with a timeout, and cache the result;
  - `Err(NoFlagList)` (the binary ran but listed no flags, or exited non-zero): refuse to start that model, with a
    named error;
  - `Ok(None)` (the binary could not be run, or timed out): start unchecked, as Python does, with a warning in the log
    and an "unchecked flags" mark on `/metrics`;
  - also wire `check_engine_flags`, which is uncalled in production too;
  - launch tests with a fake engine that lists `--grammar` and one that does not, replacing today's `known = None`
    tests.

  It changes the launched argv, so it goes on a canary first. T2.5 and T3.1 wait for it.

### Promote

- [x] E9 **The 0.10.0 catch-up** (EU6), the pipeline's first run: `context_kv_room` as a 400, union-schema tool
  decoding, the slot hint, the slot-choice log line, and a decision on the media cache. It comes before E10 and E11 for
  that run, because a model can't be promoted onto 0.10.0 before 0.10.0 is ported.
- [x] E10 **Canary** (EU4): one model on the candidate engine on a spare card, compared against the current engine,
  plus E3's replay corpus.
- [x] E11 **Promotion and rollback** (EU5).

### Later

- [ ] E12 **Versioned wire handshake** (EU7, phase 6). Ask Basalt upstream now that every reply-format change comes
  with an `INFO` flag; that is what E6 reads in the meantime.

Gate: one Basalt release goes from tag to one promoted live model through E1-E11, with its delta report, its replay
corpus, its canary report and a rehearsed rollback. E9 is that first run.
Gate status (2026-12-20): met for Basalt 0.10.0 on Qwen4. Delta report (E1), canary PASS on
the second run (the first found the 0.10.0 build lacked Qwen4), rehearsed rollback (E11), replay corpus (E3), and
Qwen4 promoted live with a clean 30-minute rollback watch.

## Swap policy and card sharing: moved to the main plan

Swap policy and card sharing are router behaviour, not modular architecture, so they are tracked in the main plan:
[plan.md](plan.md) §6, "Phase-6 task table" (P6.1-P6.10), with the rest of phase 6 "Beyond parity". Card sharing was
pulled forward on 2026-12-20; its design is `docs/card-share-design.md`.

## Moved out of this plan

- **Engine profiles** (P4.12): data files for the generic adapter. They are back in `docs/plan.md` as independent work.
