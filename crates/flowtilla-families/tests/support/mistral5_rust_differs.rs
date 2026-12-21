//! The render cases where the Rust port deliberately differs from Python,
//! with the reason. Shared by `mistral5_render.rs` (which asserts each
//! differs) and `mistral5_tokenizer.rs` (which skips exactly these prompts:
//! the Rust prompt differs by design, so its ids cannot match the Python
//! golden).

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
];
