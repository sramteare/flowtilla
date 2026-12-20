use flowtilla_models::dialect_base::Caps;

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
