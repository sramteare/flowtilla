//! The family types: the data half of Python's `Dialect` and the traits one
//! model family implements for the Basalt arm (`docs/modular-design.md`
//! sections 3-7).

use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use flowtilla_models::bpe::{Bpe, BpeError};
use flowtilla_models::dialect_base::Caps;
use serde_json::Value;

use crate::basalt::backend::session_task::SinkMaker;
use crate::basalt::render::RenderModel;
use crate::basalt::vision::prompt::MediaDialect;
use crate::outcome::EngineError;
use crate::shaping::{shaper_sinks, AnswerRoom, ShapeModel, ShapeParser};

/// The service-side settings the kit copies into every request's shaping.
#[derive(Debug, Clone, Copy)]
pub struct KitSettings {
    /// `thinking_loop_tokens` (`basalt @ 0db0a4faa, serve/service.py 277`).
    pub thinking_loop_tokens: i64,
    /// `reasoning_budget_tokens` (`serve/service.py 274`): the default
    /// thinking budget; `Some(0)` (Python's `0`: none) is stored as `None`,
    /// the way `reasoning_budget` reads a `0` or less as none (S345-373).
    pub reasoning_budget_tokens: Option<i64>,
    /// `answer_room` (`serve/service.py 275`: `"auto"` or a fixed reserve).
    pub answer_room: AnswerRoom,
}

/// Why `qwen4_shape_model` cannot build the kit.
#[derive(Debug)]
pub enum KitError {
    /// A tokenizer file the dir must hold is missing or unreadable
    /// (`tokenizer_of` reads every `TOKENIZER_NEEDED` section,
    /// `basalt @ 0db0a4faa, serve/server.py 357-365`).
    Unreadable {
        /// The file that could not be read.
        file: PathBuf,
        /// The OS error.
        source: std::io::Error,
    },
    /// The pack's sections miss a `TOKENIZER_NEEDED` file: Python's
    /// `ModelError` of `build_model` (`basalt @ 0db0a4faa,
    /// serve/server.py 428-431`: `tokenizer missing: <names>`, the missing
    /// `TOKENIZER_NEEDED` names joined by ", ").
    Missing(Vec<String>),
    /// `tokenizer.json` is not the JSON object holding the `pre` field
    /// (`serve/server.py 365`).
    BadJson {
        /// The file that did not parse.
        file: PathBuf,
        /// Why it did not parse.
        message: String,
    },
    /// The pack's `pre` names a pre-tokenizer the tokenizer port does not
    /// cover: [`Bpe::from_parts`] refuses it ([`BpeError::UnsupportedPre`])
    /// and the kit maps that refusal unchanged. Which pres are allowed is the
    /// tokenizer's call (`flowtilla-models/src/bpe.rs`: `"qwen4"` and
    /// `"qwen35"` today), not this kit's - a new pre needs no change here
    /// (integrator decision 2026-12-10: more pres are coming, joyai-llm in
    /// `MF2b`).
    UnsupportedPre(String),
    /// The pack's `pre` is a pre-tokenizer the tokenizer builds, but this
    /// kit's shaping dialect is qwen4 only (`Qwen4Parser`, the qwen4 marks
    /// and the qwen4 stop texts): a pre whose dialect is not wired here gets
    /// its own refusal, with its own words. The pack's own dialect arrives
    /// with `PK1`/`PK2` (integrator decision 2026-12-10).
    NoDialect(String),
    /// The sections do not build a tokenizer (`Bpe::from_parts`).
    Tokenizer(BpeError),
    /// A tag the reply parser reads by id is not a single control token of
    /// this pack: Python's `ValueError` of the `marks` property
    /// (`basalt @ 0db0a4faa, serve/service.py 136-147`).
    TagNotControl(String),
}

impl fmt::Display for KitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unreadable { file, source } => {
                write!(f, "the tokenizer file {} cannot be read: {source}", file.display())
            }
            Self::Missing(names) => write!(f, "tokenizer missing: {}", names.join(", ")),
            Self::BadJson { file, message } => {
                write!(f, "the tokenizer file {} is not valid JSON: {message}", file.display())
            }
            Self::UnsupportedPre(pre) => {
                write!(f, "the pre-tokenizer {pre:?} is not supported by the tokenizer port")
            }
            Self::NoDialect(pre) => write!(
                f,
                "the pre-tokenizer {pre:?} has no shaping dialect wired yet (the pack's dialect arrives with PK1/PK2)"
            ),
            Self::Tokenizer(e) => write!(f, "the tokenizer files do not build a tokenizer: {e}"),
            Self::TagNotControl(tag) => {
                write!(
                    f,
                    "the tokenizer has no control token {tag:?}, which this model's replies are read by"
                )
            }
        }
    }
}

impl std::error::Error for KitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Unreadable { source, .. } => Some(source),
            Self::Tokenizer(e) => Some(e),
            Self::Missing(_)
            | Self::BadJson { .. }
            | Self::UnsupportedPre(_)
            | Self::NoDialect(_)
            | Self::TagNotControl(_) => None,
        }
    }
}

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
    ///
    /// # Errors
    ///
    /// Returns the [`KitError`] the kit refuses with.
    fn shape_model(
        &self,
        sections: &BTreeMap<String, Vec<u8>>,
        settings: KitSettings,
    ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError>;

    /// The renderer over the same tokenizer and the pack's sections (today `render_of`, which re-reads the pack).
    /// `None` keeps today's answer for a pack whose template is missing or does not compile.
    fn render_model(&self, tok: &'static Bpe, sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel>;

    /// A refusal of this pack before launch (today Glimmer's `museglimmer_vision_check`). Default: accept.
    ///
    /// # Errors
    ///
    /// Returns `Err` with the refusal's reason.
    fn check_pack(&self, vision: Option<&str>, meta: &Value) -> Result<(), String> {
        let _ = (vision, meta);
        Ok(())
    }

    /// `effort_level`, as the engine calls it. Associated functions from here on, like `parser`: their consumers are
    /// `fn` pointers today (`RenderModel::effort_level`, `RenderModel::forced_opening`, `MediaDialect::video_text`),
    /// and a `&self` method cannot fill one.
    ///
    /// # Errors
    ///
    /// Returns `Err` with the dialect's refusal.
    fn effort_level(level: &str) -> Result<String, String>;

    /// `forced_opening(name)`.
    fn forced_opening(name: Option<&str>) -> String;

    /// `literal_tags(controls)`, as `(text, mark)` pairs in Python's order.
    fn literal_tags(controls: &[&str]) -> Vec<(String, char)>;

    /// `video_text(times, rows)`. Families that read no video answer `""` (their `video_pad` is `""`, so the route
    /// refuses before calling it).
    fn video_text(times: &[f64], rows: usize) -> String;
}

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
    ///
    /// # Errors
    ///
    /// Returns the [`EngineError`] the render refuses with.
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

/// One entry's answer to `claims`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
    /// Build the model over the pack's tokenizer sections.
    ///
    /// # Errors
    ///
    /// Returns the [`KitError`] `shape_model` refuses with.
    fn build(&self, sections: &BTreeMap<String, Vec<u8>>, settings: KitSettings) -> Result<Built, KitError>;
    /// A refusal of this pack before launch.
    ///
    /// # Errors
    ///
    /// Returns `Err` with the refusal's reason.
    fn check_pack(&self, vision: Option<&str>, meta: &Value) -> Result<(), String>;
}

impl<F: Family> DynFamily for F {
    fn spec(&self) -> &'static DialectSpec {
        Family::spec(self)
    }
    fn claims(&self, a: Option<&str>, t: Option<&str>, p: Option<&str>) -> Claim {
        Family::claims(self, a, t, p)
    }
    fn build(&self, sections: &BTreeMap<String, Vec<u8>>, settings: KitSettings) -> Result<Built, KitError> {
        let kit = self.shape_model(sections, settings)?;
        let tok = kit.tok;
        // Today's `pack_dialect` refuses the render for a template section that is not UTF-8 (section 7).
        let template_ok = sections
            .get("chat_template.jinja")
            .is_none_or(|b| std::str::from_utf8(b).is_ok());
        let render = if template_ok {
            self.render_model(tok, sections).map(Arc::new)
        } else {
            None
        };
        Ok(Built {
            sinks: shaper_sinks(Arc::new(kit)),
            tok,
            render,
        })
    }
    fn check_pack(&self, v: Option<&str>, m: &Value) -> Result<(), String> {
        Family::check_pack(self, v, m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flowtilla_models::parse::OutputParser;

    static STUB_SPEC: DialectSpec = DialectSpec {
        name: "stub",
        stop_texts: &[],
        reasoning_close: "",
        reasoning_wrap_up: "",
        answer_lead: "",
        reasoning_ban: "",
        forced_call_ends_reply: false,
        nothink_lead: "",
        call_newlines: 2,
        thinks_in_blocks: false,
        minimal_effort: false,
        image_pad: "<|image_pad|>",
        image_start: "<|vision_start|>",
        video_pad: "",
        video_marker: "",
        video_max_tokens: 0,
        vision_layers_key: "",
        marked_controls: &[],
        caps: Caps {
            supports_tool_calls: false,
            supports_parallel_tool_calls: false,
            supports_reasoning_effort: false,
            supports_system_role: false,
            supports_preserve_reasoning: false,
        },
    };

    struct StubFamily;

    impl Family for StubFamily {
        type Parser = OutputParser;

        fn spec(&self) -> &'static DialectSpec {
            &STUB_SPEC
        }

        fn claims(&self, arch: Option<&str>, _template: Option<&str>, _protocol: Option<&str>) -> Claim {
            if arch == Some("stub") {
                Claim::Named
            } else {
                Claim::No
            }
        }

        fn parser(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self::Parser {
            OutputParser::new(thinking, tools, stream_tools)
        }

        fn shape_model(
            &self,
            _sections: &BTreeMap<String, Vec<u8>>,
            _settings: KitSettings,
        ) -> Result<ShapeModel<Bpe, Self::Parser>, KitError> {
            Err(KitError::Missing(vec!["vocab.json".into()]))
        }

        fn render_model(&self, _tok: &'static Bpe, _sections: &BTreeMap<String, Vec<u8>>) -> Option<RenderModel> {
            None
        }

        fn effort_level(level: &str) -> Result<String, String> {
            Ok(level.to_owned())
        }

        fn forced_opening(_name: Option<&str>) -> String {
            String::new()
        }

        fn literal_tags(_controls: &[&str]) -> Vec<(String, char)> {
            Vec::new()
        }

        fn video_text(_times: &[f64], _rows: usize) -> String {
            String::new()
        }
    }

    fn settings() -> KitSettings {
        KitSettings {
            thinking_loop_tokens: 256,
            reasoning_budget_tokens: None,
            answer_room: AnswerRoom::Auto,
        }
    }

    #[test]
    fn build_returns_the_shape_model_error_unchanged() {
        // The UTF-8 template rule of `build` needs a real tokenizer and is
        // tested later in the families crate; here `shape_model` refuses
        // first, so `build` never reaches it.
        let family: &dyn DynFamily = &StubFamily;
        match family.build(&BTreeMap::new(), settings()) {
            Err(KitError::Missing(names)) => assert_eq!(names, vec!["vocab.json".to_string()]),
            Err(other) => panic!("expected KitError::Missing, got {other:?}"),
            Ok(_) => panic!("expected KitError::Missing, got a built model"),
        }
    }

    #[test]
    fn dyn_family_spec_and_claims_forward_to_the_family_impl() {
        let family: &dyn DynFamily = &StubFamily;
        assert_eq!(family.spec().name, "stub");
        assert_eq!(family.claims(Some("stub"), None, None), Claim::Named);
        assert_eq!(family.claims(Some("other"), None, None), Claim::No);
        assert_eq!(family.claims(None, None, None), Claim::No);
    }

    #[test]
    fn check_pack_default_is_ok() {
        let family: &dyn DynFamily = &StubFamily;
        assert!(family.check_pack(None, &Value::Null).is_ok());
    }
}
