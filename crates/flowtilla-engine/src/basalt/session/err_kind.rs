//! One mapping shared by the batch core's ends: `request_err`'s choice between the request's
//! error and the engine's (`process_lines.py` 155-167).

use super::super::wire::{coded_request, split_err, EngineErr, REQUEST_ERRS};
use super::{text_prompt, SessionError};

/// `request_err` (`process_lines.py` 155-167): the same ERR text becomes the
/// request's `Request` or `ContextOverflow` error, the KV pool's `Request`,
/// or the engine's `Engine` error; `raw` carries the line text Python shows
/// beside the message, and `shown` (a text prompt's `explain`, `None` for an
/// ids prompt and for the control path) replaces the message where Python
/// passes it as `shown`.
#[must_use]
pub fn classify_err(err: &EngineErr, raw: &str, shown: Option<&str>) -> SessionError {
    let text = |message: String| shown.map_or(message, str::to_string);
    match err.code.as_deref() {
        Some("context_kv_room") => SessionError::Request {
            message: text(text_prompt::kv_room_error_text(&err.message)),
            raw: raw.to_string(),
        },
        Some("context_overflow")
            if has_field(&err.fields, "prompt")
                && has_field(&err.fields, "context")
                && has_field(&err.fields, "max_new") =>
        {
            SessionError::ContextOverflow {
                prompt: field(&err.fields, "prompt").unwrap_or(0),
                context: field(&err.fields, "context").unwrap_or(0),
                max_new: field(&err.fields, "max_new"),
                message: text(err.message.clone()),
                raw: raw.to_string(),
            }
        }
        Some("context_no_room") if has_field(&err.fields, "prompt") && has_field(&err.fields, "context") => {
            SessionError::ContextOverflow {
                prompt: field(&err.fields, "prompt").unwrap_or(0),
                context: field(&err.fields, "context").unwrap_or(0),
                max_new: None,
                message: text(err.message.clone()),
                raw: raw.to_string(),
            }
        }
        _ => {
            if err.request {
                SessionError::Request {
                    message: text(err.message.clone()),
                    raw: raw.to_string(),
                }
            } else {
                SessionError::Engine {
                    message: text(err.message.clone()),
                    raw: raw.to_string(),
                }
            }
        }
    }
}

/// The same classification over an ERR's raw text (the `PROMPT ERR` reply the
/// batch core reads as a string, not a wire line): `split_err` first, then
/// `classify_err`'s arms, with `shown` a text prompt's `explain` of the raw
/// text (`None` for an ids prompt).
#[must_use]
pub fn classify_raw(err: &str, shown: Option<&str>) -> SessionError {
    let (code, fields, message) = split_err(err);
    let request = coded_request(code.as_ref(), &fields) || REQUEST_ERRS.iter().any(|p| message.starts_with(p));
    let parsed = EngineErr {
        code,
        fields,
        message,
        request,
        fatal: false,
    };
    classify_err(&parsed, err, shown)
}

/// Whether `fields` carries `key` at least once (Python's `key in f.keys()`).
fn has_field(fields: &[(String, i64)], key: &str) -> bool {
    fields.iter().any(|(f, _)| f == key)
}

/// Python's `f[key]`: the value of the LAST occurrence of the key.
fn field(fields: &[(String, i64)], key: &str) -> Option<i64> {
    fields.iter().rev().find(|(f, _)| f == key).map(|(_, v)| *v)
}
