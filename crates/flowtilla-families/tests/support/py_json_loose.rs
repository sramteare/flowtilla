//! Loose JSON reading for Python `json.dumps` output that `serde_json`
//! refuses: bare `NaN` / `Infinity` / `-Infinity` tokens, a lone `\ud800`
//! surrogate escape, and nesting past 128 levels. Shared by
//! `mistral5_parser.rs` (parity) and `corpus_coverage.rs`
//! (non-emptiness).
//!
//! For non-emptiness/parity reading of goldens only, never for editing
//! them: the sanitized values are what the readers compare, the goldens
//! themselves stay as Python wrote them.

/// Replace the bare `NaN` / `Infinity` / `-Infinity` tokens Python's
/// `json.dumps` writes (outside strings) with `null`, and a lone `\ud800`
/// escape inside a string with `\ufffd`, so `serde_json` can read the
/// corpus. Only the `rust_differs` cases hold one; their expected
/// `tool_call` arguments then read `{"a": null}` / `{"a": "\ufffd"}`, which
/// the `rust_differs` branch in `mistral5_parser.rs` does not compare
/// against the Rust side.
/// The doubled `\\ud800` of a delta's input text is an escaped backslash,
/// not a lone-surrogate escape, and is left alone.
#[must_use]
pub fn sanitize_nonfinite(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0;
    while i < text.len() {
        if in_str && !esc && text[i..].starts_with("\\ud800") {
            out.push_str("\\ufffd");
            i += "\\ud800".len();
            continue;
        }
        if !in_str {
            if text[i..].starts_with("-Infinity") {
                out.push_str("null");
                i += "-Infinity".len();
                continue;
            }
            if text[i..].starts_with("Infinity") {
                out.push_str("null");
                i += "Infinity".len();
                continue;
            }
            if text[i..].starts_with("NaN") {
                out.push_str("null");
                i += "NaN".len();
                continue;
            }
        }
        let Some(c) = text[i..].chars().next() else {
            break;
        };
        out.push(c);
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
        }
        i += c.len_utf8();
    }
    out
}

/// Collapse a run of more than 128 nested empty arrays outside strings to
/// `[]`, so `serde_json` can read the corpus: the `deep_nesting_args`
/// expected arguments nest 200 deep, past its recursion limit. Only the
/// `rust_differs` branch in `mistral5_parser.rs` reads that case's expected
/// kind and name, never its arguments; the input text's brackets sit inside
/// strings.
#[must_use]
pub fn collapse_deep_nesting(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_str = false;
    let mut esc = false;
    let mut i = 0;
    while i < text.len() {
        let Some(c) = text[i..].chars().next() else {
            break;
        };
        if !in_str && c == '[' {
            // A run of `[` separated only by whitespace (the corpus is
            // pretty-printed, one bracket per line).
            let mut count = 0usize;
            let mut at = i;
            while at < text.len() {
                if text.as_bytes()[at] == b'[' {
                    count += 1;
                    at += 1;
                } else if text.as_bytes()[at].is_ascii_whitespace() {
                    at += 1;
                } else {
                    break;
                }
            }
            if count > 128 {
                let mut after = at;
                while after < text.len()
                    && (text.as_bytes()[after] == b']' || text.as_bytes()[after].is_ascii_whitespace())
                {
                    after += 1;
                }
                out.push_str("[]");
                i = after;
                continue;
            }
        }
        out.push(c);
        if in_str {
            if esc {
                esc = false;
            } else if c == '\\' {
                esc = true;
            } else if c == '"' {
                in_str = false;
            }
        } else if c == '"' {
            in_str = true;
        }
        i += c.len_utf8();
    }
    out
}

/// Parse Python `json.dumps` output, sanitizing first with
/// [`sanitize_nonfinite`] then [`collapse_deep_nesting`] — the order
/// `mistral5_parser.rs` applied them.
///
/// # Errors
///
/// Returns the `serde_json` error if the sanitized text is still not
/// valid JSON.
pub fn loads_loose(text: &str) -> serde_json::Result<serde_json::Value> {
    serde_json::from_str(&collapse_deep_nesting(&sanitize_nonfinite(text)))
}
