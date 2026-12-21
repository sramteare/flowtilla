//! The cases where the Rust port deliberately differs from Python, with
//! the reason. `RENDER_RUST_DIFFERS` is shared by `mistral5_render.rs`
//! (which asserts each differs) and `mistral5_tokenizer.rs` (which skips
//! exactly these prompts: the Rust prompt differs by design, so its ids
//! cannot match the Python golden). `PARSER_RUST_DIFFERS` (base names: a
//! parser case is `name`, `name/chars`, `name/chunks3`, plus `/nostream`)
//! is shared by `mistral5_parser.rs`, which asserts each differs.

/// Render cases where the Rust port deliberately differs, with the reason:
/// Python's `json.loads` accepts `NaN` (and `Infinity`/`-Infinity`) in
/// tool-call arguments, `serde_json` does not, so the argument string is
/// kept as a string and dumped as a JSON string where Python dumps it back
/// bare; integers beyond the i64/u64 range are read by `serde_json`
/// (without `arbitrary_precision`) as f64 where Python's `json.loads`
/// keeps them exact.
pub const RENDER_RUST_DIFFERS: &[(&str, &str)] = &[
    (
        "tool_call_nan_arguments",
        "Python json.loads accepts NaN in arguments; serde_json does not, so the \
         argument string is kept and dumped as a JSON string",
    ),
    (
        "tool_call_bigint_arguments",
        "serde_json without arbitrary_precision reads integers beyond 64 bits as f64; \
         Python's json.loads keeps them exact",
    ),
    (
        "tool_call_neg_zero_arguments",
        "Python's json.loads reads -0 as the integer 0; serde_json reads -0 as the \
         float -0.0, so the argument dumps as -0.0 where Python dumps 0",
    ),
];

/// Parser texts where the Rust port deliberately differs, by base name,
/// with the reason: Python's `json.loads` accepts `NaN`, `Infinity` and
/// `-Infinity`, a lone `\u` surrogate escape and nesting beyond 128 levels,
/// and keeps integers beyond 64 bits exact; `serde_json` rejects the first
/// four and reads the last as f64. Python's `json.loads` also reads `-0`
/// as the integer `0`, where `serde_json` reads it as the float `-0.0`.
pub const PARSER_RUST_DIFFERS: &[(&str, &str)] = &[
    (
        "nan_args",
        "Python accepts NaN in json.loads; serde_json rejects NaN, so Rust emits the content text instead",
    ),
    (
        "bigint_args",
        "Python's json.loads keeps integers beyond 64 bits exact; serde_json without arbitrary_precision reads them as f64",
    ),
    (
        "lone_surrogate_args",
        "Python's json.loads accepts a lone \\u escape; serde_json rejects a lone surrogate escape, so Rust emits the content text instead",
    ),
    (
        "huge_float_args",
        "Python's json.loads accepts 1e400 as inf; serde_json rejects numbers beyond f64, so Rust emits the content text instead",
    ),
    (
        "deep_nesting_args",
        "Python's json.loads accepts nesting beyond 128 levels; serde_json stops at 128 levels, so Rust emits the content text instead",
    ),
    (
        "neg_zero_args",
        "Python's json.loads reads -0 as the integer 0; serde_json reads -0 as the float -0.0",
    ),
];
