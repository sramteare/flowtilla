# Modular engine architecture: design note (T1.2)

Started 2026-12-20 by the Claude session `modular-p1`, for `docs/modular-plan.md` revision 4, task T1.2. This note fixes
the types and signatures phase 2 builds. It is written from the code on the integration branch (`integration/2026-12-21`, cut from `main` at `07ae6151`, with
#240's `models/src/dialect_shared.rs`) and from the inventory
`tools/family_inventory.py` (T1.1), whose output is summarised in "Inventory" below. Python names and line numbers are
Basalt v0.10.0 (`a4cfc94f7`). Every Rust signature quoted as "today" was checked against the source at that commit.

Status: proposal, revised twice: after an independent Opus review, then after a DeepSeek review. Its gate is the user's review
(plan, phase 1 gate). Section 14 lists where this note departs from the plan; each needs the user's agreement.

## 1. Inventory (from T1.1)

`python3 tools/family_inventory.py` on the integration branch lists **86 dispatch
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

The 31 production files, by role: 11 with dispatch (`pack/dialect.rs`, `pack/file.rs`, `render.rs`,
`vision/prompt.rs`, `backend/session_run_media.rs`, `shaping/{close,parse_seam,shaper}.rs`, `models/bpe.rs`,
`server/basalt_kit.rs`, `server/main.rs`), 13 family modules, 1 reference only (`models/lib.rs`), and 6 shared files
that family modules import (`jinja.rs`, `parse.rs`, `pyfmt.rs`, `literals.rs`, `dialect_shared.rs`, `outcome.rs`). Its gate passes: every
production file touched by #223 (`0e617a6b`) and by the parked ERNIE commit (`cfd1aafa`) is in the list (ERNIE's change
to `vision/video.rs` is test-only).

Four family constants carry no family name, so the script does not find them; they are added here by hand and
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
  (`[("qwen4", "qwen4")]`), which ties a pack's chat protocol to its pre-tokenizer. `pack_info` uses it to fill
  `PackInfo::chat_protocol` from `tokenizer.ggml.pre`, and the selector then reads that protocol, so it stays in the
  engine's pack layer as data (the engine cannot see the families crate). Moving the protocol derivation into the
  selector is possible later; it is not part of phase 2.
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
| `caps` | `qwen_dialect::Caps` (5 bools) per family; `caps_json` per render module. The Qwen and Qwen4 render models answer an empty map today (`basalt_kit.rs`, `qwen_render_model`, `qwen4_render_model`) although `qwen_dialect::CAPS` exists and Python's Qwen caps are all true | `Caps` moves to the shared base module (below); one `caps_json(&Caps)` (it exists in `render.rs`). `DialectSpec.caps` holds Python's value; what `RenderModel.caps` answers does not change in phase 2, so Qwen and Qwen4 keep the empty map (section 3) |

Python's base class also carries helpers several families share. In Rust they live in `qwen_dialect.rs` today and are
imported by other families: `Caps` and `literal_tags` (by `deepseek41_dialect.rs`, `gemma4_dialect.rs` and
`museglimmer_dialect.rs`) and `template_kwargs` (by `gemma4_dialect.rs`; DeepSeek41 has its own). They are
base-class behaviour, not Qwen's, so they move to a shared `flowtilla-models/src/dialect_base.rs` (beside `effort.rs`
and #240's `dialect_shared.rs`), not into `qwen/`. `video_text`, which Qwen4 also imports, is not one of them: Python's
base `Dialect.video_text` raises `NotImplementedError` and the real one is `Qwen.video_text`, which `Qwen4` inherits, so
it stays with Qwen (corrected in T2.1, #262).

## 3. `DialectSpec`

The type is in the engine crate (`flowtilla-engine/src/family.rs`); each family's value is a plain `'static` in the
family's shared part, `src/<model>/mod.rs`, as the plan's layout (decision 3) puts it: these are Python's dialect
attributes, not Basalt's. It holds the Python data attributes that a Rust code path reads today, with Python's names
(`name` is the exception: nothing reads it in production today; the registry's coverage tests and its log line name
the selected family by it). No
field has a Rust default: a family that forgets one does not compile. Where Python's base class has a default, the
family writes it out (the base default is named in the comment so the reviewer can check it).

```rust
/// The data half of Python's `Dialect` (serve/models/__init__.py, class Dialect), for the attributes Rust reads.
#[derive(Debug)]
pub struct DialectSpec {
    /// `name` (read by the coverage tests and the selection log line).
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
shape and is built from the spec too, `MediaDialect::of(&DialectSpec, video_text, image_wrap)`, so the media values are
not written twice; the family's renderer returns it (section 5).

**Caps exception.** Through phase 2, `RenderModel.caps` keeps today's value: `caps_json(&spec.caps)` for DeepSeek41,
Gemma 4 and Glimmer, and the empty map for Qwen and Qwen4. Filling Qwen's caps would change `/props` on the live Qwen4,
which phase 2 must not do. Coverage test 5 marks those two `rust_differs` with this reason, and porting them is a
follow-up with its own PR.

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

    /// `effort_level`, as the engine calls it. Associated functions from here on, like `parser`: their consumers are
    /// `fn` pointers today (`RenderModel::effort_level`, `RenderModel::forced_opening`, `MediaDialect::video_text`),
    /// and a `&self` method cannot fill one.
    fn effort_level(level: &str) -> Result<String, String>;

    /// `forced_opening(name)`.
    fn forced_opening(name: Option<&str>) -> String;

    /// `literal_tags(controls)`, as `(text, mark)` pairs in Python's order.
    fn literal_tags(controls: &[&str]) -> Vec<(String, char)>;

    /// `video_text(times, rows)`. Families that read no video answer `""` (their `video_pad` is `""`, so the route
    /// refuses before calling it).
    fn video_text(times: &[f64], rows: usize) -> String;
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
`PackError::NoDialect { arch: py_repr(arch) }`, unchanged. `PackError` keeps its two selector variants (`NotPorted { arch }`,
`NoDialect { arch }`; it has 15 in all); the `Result` plus `Claim` keeps the three coverage outcomes distinct (decision 5).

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
        // Today's `pack_dialect` refuses the render for a template section that is not UTF-8 (section 7).
        let template_ok = sections.get("chat_template.jinja").is_none_or(|b| std::str::from_utf8(b).is_ok());
        let render = if template_ok { self.render_model(tok, sections).map(Arc::new) } else { None };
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
`chat_template.jinja`, `pack/file.rs` `TOKENIZER_SECTIONS`). One difference has to be kept by hand: `pack_dialect`
refuses the whole render when that section is present but not UTF-8 (`String::from_utf8(..).ok()?`), for every family,
while Qwen4's and DeepSeek41's `render_model` never read the template. So the blanket `build` answers `render: None`
when `chat_template.jinja` is present and not UTF-8, before calling `render_model`, with a test per family (a
non-UTF-8 section gives no renderer). T2.5's PR also shows the conformance rows unchanged.

## 8. The `flowtilla-families` crate

```
crates/flowtilla-families/
    Cargo.toml                      deps: flowtilla-config, flowtilla-engine, flowtilla-models, serde_json, fancy-regex
                                    (Glimmer's and DeepSeek41's tool parsers use it, as flowtilla-models does)
    src/lib.rs                      pub mod registry; pub mod kit; one `pub mod <model>;` per family
    src/registry.rs                 FAMILIES, NOT_PORTED, dialect_for, is_qwen4_template, py_repr
    src/kit.rs                      tokenizer_of, stop_ids_of, TOKENIZER_NEEDED
    src/qwen/mod.rs                 today's models/qwen_dialect.rs (constants, effort_level, template_kwargs,
                                    forced_opening, video_text, literal_tags, QwenTemplate)
    src/qwen/engines/basalt.rs      QWEN: Family; the Jinja renderer; MediaDialect QWEN; the kit (its DialectSpec value is in mod.rs)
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
parsers build on (`Event`, `ParserState`, the JSON writers). Its `ShapeParser` impl therefore stays in
`engine/shaping/parse_seam.rs`: the trait is the engine's and the type is the models crate's, so the orphan rule allows
the impl in either of those two crates and not in `flowtilla-families`. The other four parsers move to the families
crate with their family, and each one's `impl ShapeParser` (with its `PState` mapping) moves with its type in the same
PR, which the orphan rule then allows. `parse_seam.rs` keeps the trait, `PState` and the one `OutputParser` impl.

`tools/deps-allowed.toml` gains `flowtilla-families = ["flowtilla-config", "flowtilla-engine", "flowtilla-models"]`, and
`flowtilla-server` gains `flowtilla-families`. The models crate keeps the shared pieces: `bpe.rs` (with the
`PRE_TOKENIZERS` table, decision 6), `jinja.rs`, `parse.rs`, `literals.rs`, `pyfmt.rs`, `byte_tok.rs`, `vision/`, plus
the new `effort.rs` and `dialect_base.rs` (which holds `Caps`).

### Engine items that become public

Family code moves out of the engine crate, so whatever it uses that is crate-private today has to become `pub`. The
inventory's shared-capabilities list gives the uses. The list, kept short:

- `basalt/render/messages.rs`: `marked_messages` (`pub(super)` today), used by the DeepSeek41 and Gemma 4 render
  modules. `messages` is a private module of `render`, so it becomes reachable as `pub use messages::marked_messages;`
  in `render.rs` (path `flowtilla_engine::basalt::render::marked_messages`). `messages_json` stays `pub(super)`: only the shared `render_text` calls it.
- `basalt/render.rs`: `request_error` (used by all three render modules) and `engine_error` (used by Glimmer's), both
  private today.
- `basalt/vision/prompt.rs`: `no_video_text` (private; backs the DeepSeek41 and Gemma 4 `MediaDialect` values). Its one
  `pub(crate)` item, `sampling_of`, is not used by family code.
- `shaping/shaper.rs`: nothing. Its 26 `pub(crate)` items are the `PassBreak` enum and 25 fields of `Shaper`; no
  family code reads them. The families need `ShapeParser`, `PState`, `ShapeDialect`, `DialectTexts`, `ShapeModel`,
  `ShapeCaps`, `AnswerRoom` and `shaper_sinks`, which are already `pub`.
- `basalt/render.rs`, already `pub`: `RenderModel`, `caps_json`, `qwen4_effort_hook`. The render modules' private
  helpers (`tie_tool_results`, `wrap_tools`, `expand_image_pads`, `renderer_pass`, `civil_from_days`) move with their
  module, so they stay private.
- New `pub` items: the `family` module (`DialectSpec`, `Family`, `DynFamily`, `Renderer`, `RenderInput`, `Rendered`,
  `Built`, `Claim`, `KitSettings`, `KitError`), `DialectTexts::of`, `ShapeDialect::of`, `MediaDialect::of`.

The models crate widens too, because the parsers that move use its crate-private helpers: 6 `pub(crate)` items in
`dialect_shared.rs` (`feed_loop`, `hold_back` and the rest #240 extracted) and 7 in `parse.rs` (`py_strip`, the
`py_json_dumps_*` writers and others). They become `pub`, each with a doc line. So the engine gains four items and the
`family` module, and the models crate gains 13; both stay small.

## 9. Python members left out, and why

| Member | Why not now |
| --- | --- |
| `uses_template_source` | Rust gets the same effect from the renderer: `render_model` reads the template section or does not. Nothing reads the flag. |
| `format_kwargs` | Only Mistral 5 overrides it (a phase-4 family). Response-format JSON goes through the shared writer. |
| `parser_for_prompt` | No Rust consumer: the server always calls `parser`. **But** v0.10.0's Gemma 4 overrides it: with thinking on and a request grammar of kind `json_schema` or `json_object` (Python keys it on the request's sampling grammar, `serve/service.py`, not on the engine's `--grammar` flag), the parser starts with `reply_opens_think` unless the prompt already ends with `<|channel>thought\n`. Rust has no `reply_opens_think`. Whether Rust forwards a response-format grammar today was not checked here; if it does, Gemma 4 with JSON output differs now. Recorded as a follow-up (a trait method with a default that calls `parser`), outside phase 2's no-behaviour rule. |
| `template_kwargs` | Each renderer applies its family's version inside `Renderer::render`; there is no shared caller to hand it to. |
| `effort_turn` | Base `""`, no Rust reader. |
| `grammar_bans_thinking` | Qwen sets it (`serve/models/qwen.py`; Qwen4 inherits it) and Gemma 4 does. Rust carries it on `ShapeModel`, set by each family's kit (`GRAMMAR_BANS_THINKING` in `qwen/dialect.rs` and `gemma4/dialect.rs`), and `shaping::think_guard` reads it: the thinking-off grammar guard of `serve/service.py` 57-64. It is not on `DialectSpec`. |
| `in_engine_vision` | Python reads it at load (`modelfile.py`) for DeepSeek41, Gemma 4 and Glimmer; Rust has only Glimmer's vision check (`museglimmer_vision_check`), a known gap. It joins `DialectSpec` when that check is generalised into `check_pack`. |
| `none_effort` | Base false, no Rust reader. |
| `image_ids` (as a method) | Kept as `MediaDialect::image_wrap` (section 4). Signature difference recorded: Python `(tok, pad, rows)`, Rust port `(start, end, pad, rows)`. |
| `template()` (as a method) | Becomes `Family::render_model` and the `Renderer` trait. |

## 10. Coverage tests (decision 5)

They replace the exhaustive matches and the case-count tests that conflicted in #228. Tests 1-3 and 5 live in
`flowtilla-families/tests/`; test 4 in `flowtilla-server/tests/`.

1. **Selector against Python.** A generated list of `(arch, template, protocol, expected)` rows made from the pinned
   Python's `dialect_for` (an extra section in a fixture script, so it is regenerated and checked like the other
   goldens). Each row is `Ok(name)`, `NotPorted` or `NoDialect`. It includes every architecture in Python's
   `dialect_for`, `None`, and one unknown name. On v0.10.0 that is 6 ported names plus `None`, 7 not-ported (with
   `mistral5`), and the unknown one.
2. **Qwen4 by template.** A Qwen architecture with no protocol and a template ending `<think></think>` selects Qwen4
   with `Claim::Qwen4`; Qwen3.5's template (newlines inside) selects Qwen with `Claim::QwenFallback`.
3. **Corpus per entry.** A table in the test names each entry's render, parser and tokenizer corpora by path (where
   they sit today, for example `flowtilla-models/tests/data/qwen4/`). The test fails if an entry has no row, or a row
   names a file that does not exist or holds no case. It also names, per corpus, the test target that checks it
   (`flowtilla-models --test qwen4_dialect`, ...), and fails if that target is missing from `cargo test --list`'s
   output in the same run. Those tests stay where they are; that they pass is enforced by their own run in the same
   gate, not re-run here. The plan says "exist and pass"; this test covers "exist", and the gate's nextest run covers
   "pass" (section 14). A family with no corpus of a kind gets a gap with a reason in its row, so the hole is visible
   rather than silent. Gemma 4's tokenizer corpus came last: it is made from a pack converted from Google's
   `gemma-4-12B-it` checkpoint (T4.0), and its replay runs only where that pack's tokenizer sections are present.
4. **Wrappers reach the registry.** Through phase 2, each old public function stays as a wrapper. A typed kit
   wrapper (`qwen4_shape_model -> ShapeModel<Bpe, Qwen4Parser>`) cannot go through `&dyn DynFamily`, because `Built`
   erases the parser type, so "the wrapper calls the registry" means: the wrapper calls the family's `Family` impl
   (`<Qwen4 as Family>::shape_model`), and that impl is the static the registry lists. The test asserts, per family,
   that `dialect_for` on that family's architecture selects an entry whose `spec()` is the same `&'static DialectSpec`
   (pointer equality) as the wrapper's family, and that `render_of` (an untyped wrapper) and `Built::render` give the
   same rendered text for one case. The wrappers live in the server (`basalt_kit.rs`), which depends on the families
   crate, so this test lives in `flowtilla-server/tests/`, not with the others.

   The plan's rule says the live path goes through the registry from T2.2. Until T2.5 it cannot, fully: `main.rs`
   (frozen for EU2, EU3 and EU8) still calls the engine's `dialect_for` and the five-arm match. What does go through
   family code from T2.1 is the build: the match calls the `basalt_kit.rs` wrappers, and they call the families'
   impls. The registry's selection becomes live in T2.5. Section 14 records this.
5. **Spec against Python.** Each family's `DialectSpec` values are compared with the Python dialect's attributes
   (an extra section in each fixture script). This replaces the per-family constant tests. `DialectSpec.caps` is
   compared like every other field (it holds Python's value). The render caps are checked by a separate assertion:
   `RenderModel.caps` equals `caps_json(&spec.caps)` for every family except Qwen and Qwen4, whose render caps are
   asserted empty, marked `rust_differs` with the reason in section 3.

**Where today's tests go.** About 40 engine test files and in-`src` test modules name `RenderTemplate`,
`DialectKind` or a family module (for example `tests/basalt_{gemma4,ds41,museglimmer}_render.rs`,
`basalt_mv1b_media.rs`, `basalt_pk1_pack.rs`). The engine cannot dev-depend on `flowtilla-families` (it would be a
cycle for the build checks), so: a test about one family moves to `flowtilla-families/tests/` in that family's PR and
keeps reading its corpus at the same path (`../flowtilla-engine/tests/data/...` through `CARGO_MANIFEST_DIR`), so the
golden diff stays plain; a test of engine machinery (media splicing, the render seam, sessions) uses a stub `Renderer`
and stub spec in the engine's own test support (`tests/data/basalt_le4/render_models.rs` already holds a stand-in
tokenizer). Each moved test is listed in its PR's move check.

## 11. Migration order

The plan's order (T2.1 types, T2.2-T2.4 moves, T2.5 deletions) does not compile as written: the engine imports family
modules from `flowtilla-models` in nine production files (`render.rs` and the three `render/<family>.rs`,
`vision/prompt.rs`, `shaping/{close,shaper,parse_seam}.rs`, `pack/dialect.rs`), and the engine cannot depend on the
families crate. Moving `models/qwen4_*` in T2.2 while `render.rs` still has its `RenderTemplate::Qwen4` arm breaks the
build. So the engine stops naming family modules **before** any family moves. This note proposes one extra step,
**T2.1b**, between T2.1 and T2.2 (a change to the plan's task list, for the user's review):

| Task | Moves / adds | Files | Leaves |
| --- | --- | --- | --- |
| T2.1 | the crate, `family.rs` (all types above), `registry.rs`, `kit.rs`, `models/{effort,dialect_base}.rs`, `PRE_TOKENIZERS`, coverage tests 1-3 and 5. The kit assembly moves from `server/basalt_kit.rs` into the families crate (the five `*_shape_model` bodies, `qwen_render_model`, `qwen4_render_model`, `tokenizer_of`, `stop_ids_of`), because the families' impls must call it and the families crate cannot see the server; `basalt_kit.rs` keeps its public functions as wrappers and re-exports `KitSettings`/`KitError` so `main.rs` needs no change. The five families are registered by impls over that code and the engine's public render functions | new crate, `models/` (new files), `bpe.rs`, `deps-allowed.toml`, `server/basalt_kit.rs` (not `main.rs`) | every enum and match |
| T2.1b | the engine switch, behaviour unchanged: first extract the inline Qwen and Qwen4 render arms of `render_text` into `render/qwen.rs` and `render/qwen4.rs` (a move); then `RenderModel` gains `renderer: Arc<dyn Renderer>` (the `Renderer` impls live in the families crate and call the `render/<family>.rs` functions); `media_dialect` and the `join_text` `matches!` become `renderer.media()`/`joins_text()`; `DialectTexts::of`, `ShapeDialect::of`, `MediaDialect::of` replace the eight constructors and five constants; `DialectKind::video_pad`/`video_max_tokens` read a small table in `pack/dialect.rs`, pinned to the families' specs by a families test. `main.rs` reads `render.template` in `template_source_of`, so `RenderModel::template` is replaced there by `render.renderer.source()` and `template_source_of` is deleted: a small change in `main.rs`. T2.1b therefore waits for EU2, EU3 and EU8 like T2.5 | engine `render.rs`, `render/*.rs`, `session_run_media.rs`, `close.rs`, `shaper.rs`, `vision/prompt.rs`, `pack/dialect.rs`; server `basalt_kit.rs`, `main.rs` (`template_source_of` only) | `DialectKind`, the `main.rs` match |
| T2.2 | Qwen and Qwen4 into `qwen/`, `qwen4/`: `models/qwen4_*`, the Qwen4 render path, `Qwen4Parser` with its `impl ShapeParser`, the Qwen kits. `qwen_dialect.rs`'s base-class helpers already went to `dialect_base.rs` in T2.1; `OutputParser` and its impl stay (section 8). Old public functions become wrappers | pure moves plus wrappers | |
| T2.3 | DeepSeek41 the same way (`models/deepseek41_*`, `render/deepseek41.rs`, `DeepseekParser` and impl, kit) | | |
| T2.4 | Gemma 4 and Muse Glimmer the same way | | |
| T2.5 | (waits for EU2, EU3, EU8) `server/main.rs`: the five-arm match becomes `families::registry::dialect_for` + `build`; `template_source_of` becomes `renderer.source()`; `museglimmer_vision_check` becomes Glimmer's `check_pack`; delete `DialectKind`, the second `dialect_for` in `render_of`, the stop-text constants | `main.rs`, `pack/dialect.rs`, `basalt_kit.rs` | wrappers |
| T2.6 | delete the wrappers, after the canary | | |

After T2.1b the engine's production code names no family module except the ones T2.2-T2.4 move out whole
(`render/<family>.rs`, the four parser impls), so each later PR is a move plus wrappers and passes the plan's move
check. T2.1b is not a move; it is the one phase-2 PR with real logic change in the engine, and it carries the
no-behaviour gate (goldens and conformance unchanged). It waits for what T2.1 waits for (EU6 confirmed done in
`render*`, `shaping/`, `vision/prompt.rs`) and, because of its `main.rs` change, for EU2, EU3 and EU8. A
compatibility `template` field kept until T2.5 would avoid that wait, but it would keep `RenderTemplate`, whose Qwen4
variant holds `qwen4_encoding::EncodeOptions`, a family type that T2.2 moves out of the engine's reach; so the note
prefers the wait. Phase 2 runs in a quiet window after the EU track anyway (plan, "Ordering").

## 12. Cost against today's code

| | Today | After |
| --- | --- | --- |
| Files touched to add a family | 13 modified + 2 added for Glimmer (#223) | one directory, one registry line, one `mod` line, its test data (T2.7's gate) |
| Closed enums | `DialectKind` (5 variants), `RenderTemplate` (5) | none |
| Per-family dispatch points | 86 in 11 dispatch files plus 13 family modules (T1.1) | the registry list; `NOT_PORTED` |
| Engine public surface | | + the `family` module, three `of` constructors and four helpers (section 8) |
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
- A T2.1b step switches the engine off the family modules before any family moves (section 11); without it T2.2
  does not compile. T2.1 also moves the kit assembly out of the server.
- `PROTOCOL_PRETOKENIZERS` stays in the engine's pack layer (it feeds `PackInfo::chat_protocol`).
- `OutputParser`'s `ShapeParser` impl stays in the engine (orphan rule); the other four impls move with their parser.
- `effort_level`, `forced_opening`, `literal_tags` and `video_text` are associated functions, as `parser` is, because
  their consumers are `fn` pointers.
- Qwen and Qwen4 keep empty render caps through phase 2 (`rust_differs` in coverage test 5); filling them is a
  separate, behaviour-changing PR.
- Base-class helpers in `qwen_dialect.rs` (`Caps`, `literal_tags`, `template_kwargs`) move to a shared
  `models/dialect_base.rs`, not into `qwen/`.

## 14. Departures from the plan (for the user's decision)

1. **T2.1b** is a new task between T2.1 and T2.2 (section 11), and it touches `main.rs` (`template_source_of`), so it waits for
   EU2, EU3 and EU8. T2.1 grows by the kit assembly moving out of `server/basalt_kit.rs`.
2. **"The live path goes through the registry from T2.2"** (plan, rules) holds only for the build until T2.5; the
   selection becomes the registry's in T2.5, when `main.rs` is free (section 10, test 4).
3. **The corpus coverage test** checks that each entry's corpora exist, are not empty and have their consuming test
   target; that they pass is the gate's nextest run, not this test (section 10, test 3).
4. **Qwen and Qwen4 render caps** stay empty through phase 2 (section 3).
5. **`OutputParser`'s `ShapeParser` impl** stays in the engine, not in `qwen/` (section 8, orphan rule).

## Decision 7 (no engine-adapter contract now)

As the plan decides: the `Backend` trait already carries capabilities, health and metrics, `BackendKind` lives in
`flowtilla-config`, and there are two engine kinds. Nothing in this note adds an engine-adapter layer: the `Family`
trait is Basalt-shaped (its kit builds a Basalt `ShapeModel`, its renderer feeds the Basalt render seam), and a second
engine's part of a family would be a second file under `src/<model>/engines/`, designed when a third engine kind is
real. Phase 3 (moving the Basalt launch out of `main.rs`, consolidating the per-model facts) is unaffected by this
note.

