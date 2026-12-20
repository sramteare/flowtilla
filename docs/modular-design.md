# Modular engine architecture: design note (T1.2)

Started 2026-12-20 by the Claude session `modular-p1`, for `docs/modular-plan.md` revision 4, task T1.2. This note fixes
the types and signatures phase 2 builds. It is written from the code on `main` at `07ae6151` and from the inventory
`tools/family_inventory.py` (T1.1), whose output is summarised in "Inventory" below. Python names and line numbers are
Basalt v0.10.0 (`a4cfc94f7`). Every Rust signature quoted as "today" was checked against the source at that commit.

Status: proposal. Its gate is the user's review and a DeepSeek review (plan, phase 1 gate).

## 1. Inventory (from T1.1)

`python3 tools/family_inventory.py` on `main` (`07ae6151`, merged with the integration branch) lists **86 dispatch
points** in production `src/`, plus 69 references (`use` and `mod` lines, const bodies) kept in a separate section:

| Kind | Count | What |
| --- | --- | --- |
| `enum-match` | 7 | `DialectKind::video_pad`, `video_max_tokens`, `media_dialect`, the render `match` in `render_text`, `render_of`, the five-arm `match` in `basalt_backend`, `template_source_of` |
| `enum-test` | 6 | the `join_text` `matches!` in `render_text` (4 variants), `dialect == DialectKind::MuseGlimmer` in `basalt_backend`, `dialect == DialectKind::Qwen4` in `qwen4_render_of` |
| `enum-construct` | 7 | `Ok(DialectKind::X)` in the selector (5), `RenderTemplate::Qwen4`/`Jinja` in the two Qwen render-model fns (the other families build theirs inside their render modules) |
| `family-fn` | 21 | the eight `DialectTexts`/`ShapeDialect` constructors, the five `*_shape_model` kits, `qwen_render_model`, `qwen4_render_model`, `qwen4_render_of`, `museglimmer_vision_check`, `qwen4_effort_hook`, `qwen_effort`, `qwen4_forced_opening`, `is_qwen4_template` |
| `family-impl` | 5 | the five `impl ShapeParser for` (one per family) |
| `family-const` | 11 | the five `MediaDialect` constants, the three named stop-text constants, `MUSEGLIMMER_PATTERN`, `QWEN_ARCHS`, `QWEN4_PROTOCOL` |
| `family-module` | 13 | whole files: `models/<family>_*.rs` (10) and `render/<family>.rs` (3) |
| `pretokenizer-key` | 8 | `bpe.rs`'s allow-list and `if pre == ...` chain (`qwen4`, `qwen35`, `joyai-llm`, `museglimmer`) |
| `string-key` | 4 | string-keyed family tables: `PROTOCOL_PRETOKENIZERS` (`pack/file.rs`), `NOT_PORTED`, `QWEN_ARCHS`, `QWEN4_PROTOCOL` |
| `dispatch-call` | 4 | calls of `dialect_for` (`basalt_backend`, `pack_dialect`) and `media_dialect` (`session_run_media.rs`, twice) |

The 30 production files, by role: 11 with dispatch (`pack/dialect.rs`, `pack/file.rs`, `render.rs`,
`vision/prompt.rs`, `backend/session_run_media.rs`, `shaping/{close,parse_seam,shaper}.rs`, `models/bpe.rs`,
`server/basalt_kit.rs`, `server/main.rs`), 13 family modules, 1 reference only (`models/lib.rs`), and 5 shared files
that family modules import (`jinja.rs`, `parse.rs`, `pyfmt.rs`, `literals.rs`, `outcome.rs`). Its gate passes: every
production file touched by #223 (`0e617a6b`) and by the parked ERNIE commit (`cfd1aafa`) is in the list (ERNIE's change
to `vision/video.rs` is test-only).

Three family constants carry no family name, so the script does not find them; they are added here by hand and
listed as a T1.1 follow-up: `STOP_TEXTS` and `MARKED_TAGS` in `server/basalt_kit.rs` (Qwen and Qwen4) and
`QWEN35_PATTERN`/`JOYAI_PATTERNS` in `models/bpe.rs` (pre-tokenizer patterns, which decision 6 turns into the
`PRE_TOKENIZERS` table).

What the inventory adds to the plan's table ("Where one family lives today"):

- `ShapeDialect` has constructors for DeepSeek41, Gemma 4 and Muse Glimmer only; the Qwen and Qwen4 kits build the
  struct literally (`server/basalt_kit.rs`, in `qwen_shape_model` and `qwen4_shape_model`).
- `join_text` in `render.rs` is not a function but a `matches!` over four `RenderTemplate` variants inside
  `render_text`: a fourth per-family dispatch beside `media_dialect`, the render `match` and `template_source_of`.
- The family is chosen twice per model: `basalt_backend` calls `dialect_for` (`server/main.rs`), and `render_of`
  calls it again through `pack_dialect`, re-reading the pack (`server/basalt_kit.rs`). A third read is
  `dialect.video_pad()` for `reads_video` in `basalt_backend`.
- The pre-tokenizer key `pre` is read once, in `tokenizer_of` (`server/basalt_kit.rs`); only `qwen4_shape_model` checks
  it (`pre != "qwen4"` refuses with `KitError::NoDialect`). The other four kits ignore it.
- `SinkMaker` is defined in `engine/basalt/backend/session_task.rs`, `shaper_sinks` in `engine/shaping/sink.rs`, and
  `ShapeModel` in `engine/shaping/sink/config.rs`. `ReplicaBackend` and its blanket impl over `Backend` are in
  `flowtilla-router` (`actor/backend.rs`), not in the engine.
- `PState::Between` is read by the Shaper (`shaper_pass.rs`, `shaper_token.rs`) but no parser maps to it today; only
  Glimmer maps `Header`.
- The parsers disagree on two signatures: `OutputParser` and `Qwen4Parser` take `feed(delta, final_)` and
  `buf(&mut self)`; `DeepseekParser`, `Gemma4Parser` and `GlimmerParser` take `feed(delta)` and `buf(&self)` and have no
  `ends_in_a_quote` (the seam answers `false`). The `ShapeParser` impls absorb this, and they stay the adapter.
- `pack/file.rs` has a string-keyed family table the plan's table does not name: `PROTOCOL_PRETOKENIZERS`
  (`[("qwen4", "qwen4")]`), which ties a pack's chat protocol to its pre-tokenizer. It moves into Qwen4's directory.
- Basalt diff (`dialect_for`, v0.10.0): `mistral5` is in Python's selector and in neither Rust list, so it answers
  `NoDialect` today instead of `NotPorted`.

## 2. Unified types

Decision 1 asks for one type per Python attribute. Today:

| Python | Rust today | Unified |
| --- | --- | --- |
| `effort_level(level)` input | `qwen4_dialect::EffortInput { Int(i64), Str(String) }`, used by qwen, qwen4, gemma4, museglimmer and the kits; `deepseek41_dialect::EffortInput { Null, Int(i64), Str(String) }` | one `EffortInput { Null, Int(i64), Str(String) }` in `flowtilla-models/src/effort.rs` (shared). `Null` is Python's `None`, which only DeepSeek41's identity passes through; the other families answer it as Python does for a non-string (their port decides). The two old names stay as `pub use` until T2.6 |
| `effort_level(level)` output | `Result<String, String>` (qwen, qwen4, gemma4), `EffortInput` (deepseek41, identity), `String` (museglimmer, never fails) | the family's own `mod.rs` keeps the Python-shaped function its goldens test. The engine-facing hook is one type, the one `RenderModel` already uses: `fn(&str) -> Result<String, String>` |
| `call_newlines` | `i32` (qwen), `usize` (gemma4), `i64` (museglimmer), none (qwen4, deepseek41); `DialectTexts.call_newlines: usize`, hard-coded in each constructor | `usize`, the consumer's type. Values are 0 or 2 |
| `video_max_tokens` | `i32` (qwen `VIDEO_MAX_TOKENS`), `i64` (qwen4, `MediaDialect`, `DialectKind::video_max_tokens`) | `i64` |
| `caps` | `qwen_dialect::Caps` (5 bools) per family; `caps_json` per render module | `Caps` moves to `flowtilla-models/src/caps.rs`; one `caps_json(&Caps)` (it exists in `render.rs`) |

## 3. `DialectSpec`

Engine crate, `flowtilla-engine/src/family.rs`. A plain `'static` value per family, written in the family's
`engines/basalt.rs`. It holds the Python data attributes that a Rust code path reads today, with Python's names. No
field has a Rust default: a family that forgets one does not compile. Where Python's base class has a default, the
family writes it out (the base default is named in the comment so the reviewer can check it).

```rust
/// The data half of Python's `Dialect` (serve/models/__init__.py, class Dialect), for the attributes Rust reads.
#[derive(Debug)]
pub struct DialectSpec {
    /// `name`.
    pub name: &'static str,
    /// `stop_texts`: texts that end the model's turn (the kit turns them into stop ids).
    pub stop_texts: &'static [&'static str],
    /// `reasoning_close`.
    pub reasoning_close: &'static str,
    /// `reasoning_wrap_up`.
    pub reasoning_wrap_up: &'static str,
    /// `answer_lead`.
    pub answer_lead: &'static str,
    /// `reasoning_ban`.
    pub reasoning_ban: &'static str,
    /// `forced_call_ends_reply`.
    pub forced_call_ends_reply: bool,
    /// `nothink_lead`.
    pub nothink_lead: &'static str,
    /// `call_newlines` (base 2).
    pub call_newlines: usize,
    /// `thinks_in_blocks` (base false).
    pub thinks_in_blocks: bool,
    /// `minimal_effort` (base false). `RenderModel::minimal_off` is `!minimal_effort`.
    pub minimal_effort: bool,
    /// `image_pad` (base `<|image_pad|>`).
    pub image_pad: &'static str,
    /// `image_start` (base `<|vision_start|>`).
    pub image_start: &'static str,
    /// `video_pad` (base `""`: the model reads no video).
    pub video_pad: &'static str,
    /// `video_marker` (base `""`).
    pub video_marker: &'static str,
    /// `video_max_tokens` (base 0: the server's).
    pub video_max_tokens: i64,
    /// `vision_layers_key` (base `""`): read by Glimmer's `check_pack` today.
    pub vision_layers_key: &'static str,
    /// `marked_controls` (base `()`): the control tokens the parser reads by id. Qwen4's kit builds its marks from
    /// them (`MARKED_TAGS` today), so this is a consumer, not a member left out.
    pub marked_controls: &'static [&'static str],
    /// `caps`.
    pub caps: Caps,
}
```

`DialectTexts` and `ShapeDialect` are built from the spec by two engine functions (`DialectTexts::of(&DialectSpec)` and
`ShapeDialect::of(&DialectSpec, stop_ids)`), which replace the eight per-family constructors. `MediaDialect` keeps its
shape (it holds the `video_text` hook and `image_wrap`); the family's renderer returns it (section 5).

## 4. The `Family` trait

Engine crate, `flowtilla-engine/src/family.rs`. One impl per family, in `flowtilla-families/src/<model>/engines/basalt.rs`.

```rust
pub trait Family: Send + Sync + 'static {
    /// The family's reply parser; the per-token loop is monomorphised over it.
    type Parser: ShapeParser + Send + 'static;

    /// The data attributes.
    fn spec(&self) -> &'static DialectSpec;

    /// Does this family take a pack with these values? (selector, section 6)
    fn claims(&self, arch: Option<&str>, template: Option<&str>, protocol: Option<&str>) -> Claim;

    /// `parser(thinking, tools, stream_tools)`. An associated function, not a method: `ShapeModel::parser` is a
    /// plain `fn(bool, Option<&Value>, bool) -> P` pointer today and stays one.
    fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser;

    /// The kit: the shape model over the pack's tokenizer sections. The one tokenizer leak per model happens here
    /// (today `tokenizer_of`).
    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError>;

    /// The renderer over the same tokenizer and the pack's sections (today `render_of`, which re-reads the pack).
    /// `None` keeps today's answer for a pack whose template is missing or does not compile.
    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel>;

    /// A refusal of this pack before launch (today Glimmer's `museglimmer_vision_check`). Default: accept.
    fn check_pack(&self, vision: Option<&str>, meta: &Value) -> Result<(), String> {
        let _ = (vision, meta);
        Ok(())
    }

    /// `effort_level`, as the engine calls it.
    fn effort_level(&self, level: &str) -> Result<String, String>;

    /// `forced_opening(name)`.
    fn forced_opening(&self, name: Option<&str>) -> String;

    /// `literal_tags(controls)`, as `(text, mark)` pairs in Python's order.
    fn literal_tags(&self, controls: &[&str]) -> Vec<(String, char)>;

    /// `video_text(times, rows)`. Families that read no video answer `""` (their `video_pad` is `""`, so the route
    /// refuses before calling it).
    fn video_text(&self, times: &[f64], rows: usize) -> String;
}
```

Two Python members become fields of other types instead of methods, because their only consumers are fields today:
`image_ids` is `MediaDialect::image_wrap: Option<(&str, &str)>` (Glimmer is the only family that wraps; Python's
signature is `image_ids(tok, pad, rows)`, Glimmer's Rust port is `image_ids(start, end, pad, rows) -> Vec<u32>`, and the
engine expands through `image_wrap`), and `template()` is `render_model` plus the `Renderer` trait (section 5).

Why the trait has no `build`: the plan's sketch had `build(&self, sections, settings) -> Result<Built, KitError>` on
`Family`. Splitting it into `shape_model` and `render_model` lets the blanket `DynFamily` impl do the build in one
place, so every family gets the "one build, one leak" rule from the same code instead of each repeating it.

`KitSettings` and `KitError` move from `server/basalt_kit.rs` to the engine's `family.rs` (the trait names them, and the
engine cannot see the server or the families crate). Their definitions do not change:

```rust
pub struct KitSettings { pub thinking_loop_tokens: i64, pub reasoning_budget_tokens: Option<i64>, pub answer_room: AnswerRoom }
pub enum KitError {
    Unreadable { file: PathBuf, source: std::io::Error },
    Missing(Vec<String>),
    BadJson { file: PathBuf, message: String },
    UnsupportedPre(String),
    NoDialect(String),
    Tokenizer(BpeError),
    TagNotControl(String),
}
```

The shared kit helpers (`tokenizer_of`, `stop_ids_of`, the `TOKENIZER_NEEDED` list) move to
`flowtilla-families/src/kit.rs`.

## 5. The `Renderer` trait and `RenderModel`

`RenderTemplate` and its four dispatches (`media_dialect`, the `join_text` `matches!`, the render `match` in
`render_text`, `template_source_of` in `server/main.rs`) are replaced by one object per model:

```rust
/// One family's prompt renderer (Python's `template()` object). Runs once per request, so it is `dyn`.
pub trait Renderer: Send + Sync + std::fmt::Debug {
    /// The family's media values (today `media_dialect(&model.template)`).
    fn media(&self) -> MediaDialect;
    /// Whether a message's text parts reach the template joined (today the `join_text` matches!): true for every
    /// family but Qwen4, whose encoder reads the per-part list.
    fn joins_text(&self) -> bool;
    /// The template source `/props` answers (today `template_source_of`).
    fn source(&self) -> &str;
    /// The family's part of `render_text`: the prompt text with its plain spans and cut points.
    fn render(&self, model: &RenderModel, input: &RenderInput<'_>) -> Result<Rendered, EngineError>;
}

/// What `render_text` has computed before the family's part (today the locals passed to each arm).
pub struct RenderInput<'a> {
    pub messages: &'a Value,
    pub tools: Option<&'a Value>,
    pub thinking: bool,
    pub effort: Option<&'a str>,
    pub preserve: Option<bool>,
}

/// Unchanged: the tuple each render module returns today.
pub type Rendered = (String, Vec<(usize, usize)>, Vec<usize>);
```

`RenderModel` keeps every field it has today except `template`, which becomes `renderer: Arc<dyn Renderer>`. The other
fields (`tok`, `no_think_lead`, `forced_opening: fn(Option<&str>) -> String`, `fit_max_tokens`,
`effort_level: fn(&str) -> Result<String, String>`, `minimal_off`, `literal_tags`, `caps`) stay as they are, so the
shared steps of `render_text` (messages JSON, forced call, `minimal_off`, effort) do not change. Each arm of today's
`match` becomes one `Renderer` impl with the arm's body. Glimmer's `utc_today()` moves inside its renderer.

`session_run_media.rs` calls `model.renderer.media()` where it calls `media_dialect(&model.template)` today (two
places). This is the engine's only runtime family dispatch, so the engine needs no registry (decision 3).

## 6. The selector

```rust
/// One entry's answer to `claims`.
pub enum Claim {
    /// Not this family.
    No,
    /// The architecture names this family (deepseek41, gemma4, museglimmer).
    Named,
    /// A Qwen architecture (or none) whose protocol is `qwen4` or whose template ends thinking-off as
    /// `<think></think>` (`is_qwen4_template`).
    Qwen4,
    /// A Qwen architecture (or none) with no Qwen4 signal: the fallback.
    QwenFallback,
}

/// `flowtilla-families/src/registry.rs`.
pub static FAMILIES: &[&dyn DynFamily] = &[&DEEPSEEK41, &GEMMA4, &MUSEGLIMMER, &QWEN4, &QWEN];

/// Known to Python, not ported here (refuses that model only). `mistral5` is added (missing today).
pub const NOT_PORTED: &[&str] = &["ernie55", "glm5next", "glm5-next", "hy4flash", "hy_v4_flash", "mistral5", "inkling2"];

/// Python's `dialect_for`, in its order.
pub fn dialect_for(
    arch: Option<&str>,
    template: Option<&str>,
    protocol: Option<&str>,
) -> Result<Selected, PackError>;

pub struct Selected {
    pub family: &'static dyn DynFamily,
    /// How it was chosen; tests assert it (the Qwen4 template probe in particular).
    pub claim: Claim,
}
```

Order: `NOT_PORTED` first (its names are disjoint from every ported one, so this cannot shadow an entry), then the
entries in list order, first non-`No` claim wins. Named architectures come first, Qwen4 before Qwen, so Qwen4's template
probe runs only for Qwen architectures, as in Python. An architecture nothing claims answers
`PackError::NoDialect { arch: py_repr(arch) }`, unchanged. `PackError` keeps its two variants (`NotPorted { arch }`,
`NoDialect { arch }`); the `Result` plus `Claim` keeps the three coverage outcomes distinct (decision 5).

`claims` takes the template source because Qwen4's probe renders it. The probe (`is_qwen4_template`) and `py_repr`
move with the selector to `registry.rs`.

## 7. `DynFamily` and the built model

```rust
/// What one build of one model answers (decision 2: one build, one leak).
pub struct Built {
    /// The per-request sink factory over the family's parser (today `shaper_sinks(Arc::new(kit))`).
    pub sinks: SinkMaker,
    /// The leaked tokenizer: the same reference the renderer was built from.
    pub tok: &'static Bpe,
    /// The renderer, `None` as `render_of` answers today.
    pub render: Option<Arc<RenderModel>>,
}

/// Object-safe view of a family, for the registry and the server.
pub trait DynFamily: Send + Sync {
    fn spec(&self) -> &'static DialectSpec;
    fn claims(&self, arch: Option<&str>, template: Option<&str>, protocol: Option<&str>) -> Claim;
    fn build(&self, sections: &BTreeMap<String, Vec<u8>>, settings: KitSettings) -> Result<Built, KitError>;
    fn check_pack(&self, vision: Option<&str>, meta: &Value) -> Result<(), String>;
}

impl<F: Family> DynFamily for F {
    fn spec(&self) -> &'static DialectSpec { Family::spec(self) }
    fn claims(&self, a: Option<&str>, t: Option<&str>, p: Option<&str>) -> Claim { Family::claims(self, a, t, p) }
    fn build(&self, sections: &BTreeMap<String, Vec<u8>>, settings: KitSettings) -> Result<Built, KitError> {
        let kit = self.shape_model(sections, settings)?;
        let tok = kit.tok;
        let render = self.render_model(tok, sections).map(Arc::new);
        Ok(Built { sinks: shaper_sinks(Arc::new(kit)), tok, render })
    }
    fn check_pack(&self, v: Option<&str>, m: &Value) -> Result<(), String> { Family::check_pack(self, v, m) }
}
```

`shaper_sinks` keeps its signature (`fn shaper_sinks<T, P>(model: Arc<ShapeModel<T, P>>) -> SinkMaker`); it is the one
place the parser type is erased, as today. In `server/main.rs` the five-arm `match` (`basalt_backend`), the second
`dialect_for` inside `render_of`, the `museglimmer_vision_check` call and `template_source_of` become:

```rust
let selected = families::registry::dialect_for(arch, template, protocol)?;
selected.family.check_pack(vision_mode, &meta)?;
let built = selected.family.build(&info.tokenizer, kit_settings(model))?;
let reads_video = Some(!selected.family.spec().video_pad.is_empty());
```

`render_of` stops re-reading the pack: the build has the sections already (`info.tokenizer` holds
`chat_template.jinja`). The behaviour is the same because `pack_info` and `render_of` read the same section of the same
file. T2.5's PR shows that with the conformance rows.

## 8. The `flowtilla-families` crate

```
crates/flowtilla-families/
    Cargo.toml                      deps: flowtilla-config, flowtilla-engine, flowtilla-models, serde_json
    src/lib.rs                      pub mod registry; pub mod kit; one `pub mod <model>;` per family
    src/registry.rs                 FAMILIES, NOT_PORTED, dialect_for, is_qwen4_template, py_repr
    src/kit.rs                      tokenizer_of, stop_ids_of, TOKENIZER_NEEDED
    src/qwen/mod.rs                 today's models/qwen_dialect.rs (constants, effort_level, template_kwargs,
                                    forced_opening, video_text, literal_tags, QwenTemplate)
    src/qwen/engines/basalt.rs      QWEN: Family; its DialectSpec; the Jinja renderer; MediaDialect QWEN; the kit
    src/qwen4/mod.rs                models/qwen4_dialect.rs and qwen4_encoding.rs
    src/qwen4/engines/basalt.rs     QWEN4; the segment-encoder renderer; MediaDialect QWEN4; MARKED_TAGS marks
    src/deepseek41/mod.rs           models/deepseek41_{dialect,encoding,completion,images,tools}.rs
    src/deepseek41/engines/basalt.rs  engine/basalt/render/deepseek41.rs; DEEPSEEK41 media; kit
    src/gemma4/mod.rs               models/gemma4_dialect.rs
    src/gemma4/engines/basalt.rs    engine/basalt/render/gemma4.rs; GEMMA4 media; kit
    src/museglimmer/mod.rs          models/museglimmer_dialect.rs
    src/museglimmer/engines/basalt.rs  engine/basalt/render/museglimmer.rs; MUSEGLIMMER media; kit; check_pack
```

`OutputParser` (the Qwen family's parser) stays in `flowtilla-models/src/parse.rs`: it is shared machinery that other
parsers build on (`Event`, `ParserState`, the JSON writers), so only its `ShapeParser` impl moves to
`qwen/engines/basalt.rs`. The `ShapeParser` impls move out of `engine/shaping/parse_seam.rs`, each with its
`PState` mapping; `parse_seam.rs` keeps the trait and `PState`.

`tools/deps-allowed.toml` gains `flowtilla-families = ["flowtilla-config", "flowtilla-engine", "flowtilla-models"]`, and
`flowtilla-server` gains `flowtilla-families`. The models crate keeps the shared pieces: `bpe.rs` (with the
`PRE_TOKENIZERS` table, decision 6), `jinja.rs`, `parse.rs`, `literals.rs`, `pyfmt.rs`, `byte_tok.rs`, `vision/`, plus
the new `effort.rs` and `caps.rs`.

### Engine items that become public

Family code moves out of the engine crate, so whatever it uses that is crate-private today has to become `pub`. The
inventory's shared-capabilities list gives the uses. The list, kept short:

- `basalt/render/messages.rs`: nothing. Only `messages_json` is `pub(super)`, and it is called by the shared
  `render_text`, which stays in the engine.
- `basalt/vision/prompt.rs`: nothing. Its one `pub(crate)` item, `sampling_of`, is not used by family code.
- `shaping/shaper.rs`: nothing. Its 26 `pub(crate)` items are the `PassBreak` enum and 25 fields of `Shaper`; no
  family code reads them. The families need `ShapeParser`, `PState`, `ShapeDialect`, `DialectTexts`, `ShapeModel`,
  `ShapeCaps`, `AnswerRoom` and `shaper_sinks`, which are already `pub`.
- `basalt/render.rs`: `RenderModel`, `caps_json`, `qwen4_effort_hook` are already `pub`. The render modules' private
  helpers (`tie_tool_results`, `wrap_tools`, `expand_image_pads`, `renderer_pass`, `civil_from_days`) move with their
  module, so they stay private.
- New `pub` items: the `family` module (`DialectSpec`, `Family`, `DynFamily`, `Renderer`, `RenderInput`, `Rendered`,
  `Built`, `Claim`, `KitSettings`, `KitError`), `DialectTexts::of`, `ShapeDialect::of`, and the render helpers the
  arms share today if T2.2 finds any (`request_error`, used by every arm, is the likely one).

So the widening the plan feared (decision 3, "Cost") is small in practice. The real surface change is the new
`family` module.

## 9. Python members left out, and why

| Member | Why not now |
| --- | --- |
| `uses_template_source` | Rust gets the same effect from the renderer: `render_model` reads the template section or does not. Nothing reads the flag. |
| `format_kwargs` | Only Mistral 5 overrides it (a phase-4 family). Response-format JSON goes through the shared writer. |
| `parser_for_prompt` | No Rust consumer: the server always calls `parser`. **But** v0.10.0's Gemma 4 overrides it: with thinking on and a JSON grammar, the parser starts with `reply_opens_think` unless the prompt already ends with `<|channel>thought\n`. Rust has no `reply_opens_think`. Production runs without grammar today (EU8), so nothing differs yet. It becomes a consumer when grammar is on, and then it is a trait method with a default that calls `parser`. Recorded as a follow-up. |
| `template_kwargs` | Each renderer applies its family's version inside `Renderer::render`; there is no shared caller to hand it to. |
| `effort_turn` | Base `""`, no Rust reader. |
| `grammar_bans_thinking` | Gemma 4 sets it; Rust has no grammar path in production (EU8). It joins `DialectSpec` with the grammar work. |
| `in_engine_vision` | No Rust reader; the vision path does not branch on it. |
| `none_effort` | Base false, no Rust reader. |
| `image_ids` (as a method) | Kept as `MediaDialect::image_wrap` (section 4). Signature difference recorded: Python `(tok, pad, rows)`, Rust port `(start, end, pad, rows)`. |
| `template()` (as a method) | Becomes `Family::render_model` and the `Renderer` trait. |

## 10. Coverage tests (decision 5)

They replace the exhaustive matches and the case-count tests that conflicted in #228. All live in
`flowtilla-families/tests/`.

1. **Selector against Python.** A generated list of `(arch, template, protocol, expected)` rows made from the pinned
   Python's `dialect_for` (an extra section in a fixture script, so it is regenerated and checked like the other
   goldens). Each row is `Ok(name)`, `NotPorted` or `NoDialect`. It includes every architecture in Python's
   `dialect_for`, `None`, and one unknown name. On v0.10.0 that is 6 ported names plus `None`, 7 not-ported (with
   `mistral5`), and the unknown one.
2. **Qwen4 by template.** A Qwen architecture with no protocol and a template ending `<think></think>` selects Qwen4
   with `Claim::Qwen4`; Qwen3.5's template (newlines inside) selects Qwen with `Claim::QwenFallback`.
3. **Corpus per entry.** A table in the test names each entry's render, parser and tokenizer corpora by path (where
   they sit today, for example `flowtilla-models/tests/data/qwen4/`). The test fails if an entry has no row, or a row
   names a file that does not exist. The corpora's own tests stay where they are and keep running; this test only
   makes a missing corpus a failure. Gemma 4 has render and parser corpora after P4.2's corpus PR, and no tokenizer
   corpus (there is no Gemma 4 pack on this machine). Its row records that gap with a reason, so the hole is visible
   rather than silent.
4. **Wrappers reach the registry.** Through phase 2, each old public function (`qwen4_shape_model`, `render_of`, ...)
   is a wrapper. A test builds through the wrapper and through `FAMILIES`, and asserts the same `DialectSpec` pointer
   and the same rendered text for one case.
5. **Spec against Python.** Each family's `DialectSpec` values are compared with the Python dialect's attributes
   (an extra section in each fixture script). This replaces the per-family constant tests.

## 11. Migration order

As in the plan, with what each step moves:

| Task | Moves / adds | Leaves |
| --- | --- | --- |
| T2.1 | the crate, `family.rs` (all types above), `registry.rs`, `kit.rs`, `effort.rs`, `caps.rs`, `PRE_TOKENIZERS`, coverage tests 1-3 and 5; the five families registered by impls that call today's functions | every enum and match |
| T2.2 | Qwen and Qwen4 into `qwen/`, `qwen4/`; their kit fns and `render_of` arms become wrappers over the registry | DialectKind, RenderTemplate |
| T2.3 | DeepSeek41 | |
| T2.4 | Gemma 4, Muse Glimmer | |
| T2.5 | `RenderModel::renderer` replaces `template`; delete `DialectKind`, `RenderTemplate`, `media_dialect`, the `join_text` matches!, the main.rs match, `template_source_of`, `museglimmer_vision_check` (now Glimmer's `check_pack`), the second `dialect_for` in `render_of`, the eight `DialectTexts`/`ShapeDialect` constructors, the stop-text constants, the per-family `caps_json` | wrappers |
| T2.6 | delete the wrappers, after the canary | |

T2.1 must not change `RenderModel` yet: until T2.5 the families' `render_model` still fills `template`. The
`Renderer` impls arrive in T2.2-T2.4 beside the old arms, unused until T2.5 switches the field.

## 12. Cost against today's code

| | Today | After |
| --- | --- | --- |
| Files touched to add a family | 13 modified + 2 added for Glimmer (#223) | one directory, one registry line, one `mod` line, its test data (T2.7's gate) |
| Closed enums | `DialectKind` (5 variants), `RenderTemplate` (5) | none |
| Per-family dispatch points | 86 in 11 dispatch files plus 13 family modules (T1.1) | the registry list; `NOT_PORTED` |
| Engine public surface | | + the `family` module and two `of` constructors (section 8) |
| Crates | 9 | 10 |
| Runtime | `match` per model build; enum `match` per request in render and media | one `dyn` call per request for render and media (the per-token loop stays monomorphised) |

What it does not remove: a family that needs a new shared capability (a pre-tokenizer, a Jinja feature, a JSON writer)
still touches `flowtilla-models` in its own PR first (decision 6), and each Basalt `serve/` change is still a port.

## 13. Decisions taken in this note

- `Family::build` split into `shape_model` and `render_model`, with the build in the blanket `DynFamily` impl
  (section 4). Same contract as the plan's sketch, enforced in one place.
- `marked_controls` goes into `DialectSpec`, not into the left-out list: Qwen4's kit reads it (section 3).
- `KitSettings` and `KitError` move to the engine (the trait needs them, and the engine cannot see the families crate).
- The selector's result is `Result<Selected, PackError>` with a `Claim`, not a new three-way enum: `PackError` already
  has the two error outcomes, and the server already maps it.
- `EffortInput` takes DeepSeek41's three-variant shape, since it is the superset.
- Gemma 4's `parser_for_prompt` is a known gap, recorded as a follow-up (section 9), not ported in phase 2 (phase 2
  changes no behaviour).
