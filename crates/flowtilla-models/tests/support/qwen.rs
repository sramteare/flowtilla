//! Test-only copies of the Qwen dialect constants a staying models test
//! still pins: the base-class values `flowtilla_families::qwen::dialect`
//! now holds, copied verbatim from that module. Included with `#[path]`
//! by the tests that use them; the models crate cannot depend on
//! `flowtilla-families`.

/// Python `Dialect.answer_lead` (basalt @ 0db0a4faa `serve/models/__init__.py:23`),
/// inherited unchanged by `Qwen`.
pub const ANSWER_LEAD: &str = "";
/// Python `Dialect.video_max_tokens` (basalt @ 0db0a4faa `serve/models/__init__.py:32`),
/// inherited unchanged by `Qwen`.
pub const VIDEO_MAX_TOKENS: i32 = 0;
/// Python `Dialect.marked_controls` (basalt @ 0db0a4faa `serve/models/__init__.py:35`),
/// inherited unchanged by `Qwen`: the empty tuple.
pub const MARKED_CONTROLS: [&str; 0] = [];
/// Python `Dialect.thinks_in_blocks` (basalt @ 0db0a4faa `serve/models/__init__.py:36`),
/// inherited unchanged by `Qwen`.
pub const THINKS_IN_BLOCKS: bool = false;
/// Python `Dialect.minimal_effort` (basalt @ 0db0a4faa `serve/models/__init__.py:38`),
/// inherited unchanged by `Qwen`.
pub const MINIMAL_EFFORT: bool = false;
/// Python `Dialect.none_effort` (basalt @ 0db0a4faa `serve/models/__init__.py:39`),
/// inherited unchanged by `Qwen`.
pub const NONE_EFFORT: bool = false;
