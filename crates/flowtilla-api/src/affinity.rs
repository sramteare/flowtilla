//! The session key and prompt prefix: the pool-affinity inputs (single source,
//! `docs/plan.md` §3, task 6).
//!
//! Python: `serve/handler.py`'s `_session_id` (L175-L182) and `_take_turn`
//! (L335-L348), plus the `--session-headers` parser of `serve/server.py:639`.
//! Which slot a session lands in is the engine's choice (`serve/engine/*.py`),
//! so only the key is derived here.

use serde_json::Value;

use crate::errors::py_dumps_sorted;

/// The headers a load balancer names its flows by, in the order the Python asks
/// them (`serve/handler.py:173-174`).
///
/// Deliberately absent: `x-client-request-id`, which names one request and would
/// give every turn a session of its own (`serve/handler.py:172`, and
/// `serve/tests/test_parallel.py::ParallelService::test_a_per_request_id_is_not_a_session`).
pub const SESSION_HEADERS: [&str; 8] = [
    "x-opencode-session-id",
    "x-opencode-session",
    "x-llm-flow-id",
    "x-claude-code-session-id",
    "x-session-id",
    "x-session-affinity",
    "x-grok-conv-id",
    "x-grok-session-id",
];

/// How many characters of the prompt name a pool request that names no session
/// (`serve/router.py:61`).
pub const POOL_PREFIX_CHARS: usize = 4096;

/// The `--session-headers` list: a comma list, each name trimmed and
/// lower-cased, blank entries dropped, repeats kept.
///
/// Python: `serve/server.py:639`.
#[must_use]
pub fn parse_session_headers(spec: &str) -> Vec<String> {
    spec.split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// The order the headers are asked in: the `--session-headers` names first, in
/// their own order, then the built-in ones the list does not already name.
///
/// Python: `serve/handler.py:177`.
fn header_order(extra_headers: &[String]) -> Vec<&str> {
    let mut order: Vec<&str> = extra_headers.iter().map(String::as_str).collect();
    order.extend(
        SESSION_HEADERS
            .iter()
            .copied()
            .filter(|name| !extra_headers.iter().any(|extra| extra == name)),
    );
    order
}

/// The first header line named `name` (names are case-insensitive, as Python's
/// `email.message` matches them), its value trimmed; `None` when it is absent
/// or blank.
///
/// Python: `serve/handler.py:178-180`.
fn header_value(headers: &[(String, String)], name: &str) -> Option<String> {
    headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

/// The conversation this request belongs to, or `None` when it names no
/// session: the header order first, then the request body's own `session_id`.
///
/// Python: `serve/handler.py::_session_id` (L175-L182). A header value is
/// trimmed; the body's field is used exactly as it stands (L182 does not
/// `strip()` it).
#[must_use]
pub fn session_key(headers: &[(String, String)], extra_headers: &[String], body: Option<&Value>) -> Option<String> {
    for name in header_order(extra_headers) {
        if let Some(value) = header_value(headers, name) {
            return Some(value);
        }
    }
    body_session_id(body)
}

/// Per-request opt-in to keep one conversation pinned to a single slot: the
/// first `x-session-conversations` header line - names matched
/// case-insensitively and the value trimmed, as [`header_value`] does - equals
/// exactly `"1"`. Absent, blank or any other value is `false`.
///
/// Python: `serve/handler.py::_pin_session` (L185-L188):
/// `(self.headers.get("x-session-conversations") or "").strip() == "1"`. The
/// three generation routes that pass it to the engine ask this
/// (`serve/handler.py` 1116 chat, 1157 Responses, 1617 Anthropic messages);
/// the completions route runs raw (`run_raw`) and has no pin.
#[must_use]
pub fn pin_session(headers: &[(String, String)]) -> bool {
    header_value(headers, "x-session-conversations").is_some_and(|value| value == "1")
}

/// The request body's own `session_id`, when it is a non-empty string.
///
/// Python: `serve/handler.py:181-182` (`req.get("session_id")` of a JSON
/// object; anything that is not an object, string or non-empty value names
/// nothing).
fn body_session_id(body: Option<&Value>) -> Option<String> {
    body.and_then(|req| req.get("session_id"))
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_string)
}

/// The pool affinity key a session string turns into: 16 bytes the `Core`
/// compares and nothing else reads (T1, P2).
///
/// Python: `hashlib.blake2b(session.encode("utf-8", "surrogatepass"),
/// digest_size=16).digest()` (`serve/router.py` L705-706).
///
/// Flowtilla choice: the workspace carries no blake2 dependency (plan §7.12: no
/// new dependency without the brief naming it), and the key's only use is
/// equality — the router remembers "this session went to that replica" and
/// never recovers the string. This is four FNV-1a passes with different offsets
/// filling the 16 bytes, which is stable across runs and processes and spreads
/// distinct sessions well enough for the affinity book. Swapping in the real
/// blake2b digest is a one-function change here when a dependency is allowed;
/// nothing else in the workspace reads the bytes.
#[must_use]
pub fn session_digest(session: &str) -> [u8; 16] {
    const FNV: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x0000_0100_0000_01b3,
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
    ];
    let bytes = session.as_bytes();
    let mut key = [0_u8; 16];
    for (lane, seed) in FNV.into_iter().enumerate() {
        let mut hash = seed;
        for byte in bytes {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        // A session the bytes alone do not separate still gets a different lane.
        hash ^= u64::try_from(lane).unwrap_or(0);
        hash = hash.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let start = lane * 4;
        key[start..start + 4].copy_from_slice(&hash.to_le_bytes()[..4]);
    }
    key
}

/// The number of characters of `text` Python's `text[:limit]` keeps.
fn head(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}

/// The pool's affinity key for a request that names no session: a raw prompt's
/// head tagged `text`, or a chat request's messages as JSON tagged `chat`, each
/// message given its own cut of the budget so that adding a turn preserves the
/// earlier prefix.
///
/// Python: `serve/handler.py:337-348`; `messages: None` is the raw-prompt route
/// (`if messages is None`). The JSON is `json.dumps(message, sort_keys=True,
/// ensure_ascii=False)`, and the budget is `POOL_PREFIX_CHARS` *characters*, as
/// Python slices them.
#[must_use]
pub fn pool_prefix(messages: Option<&[Value]>, prompt: &str) -> String {
    match messages {
        None => format!("text\n{}", head(prompt, POOL_PREFIX_CHARS)),
        Some(items) => {
            let mut prefix = String::from("chat\n");
            // Python: `remaining = POOL_PREFIX_CHARS - len(chunks[0])`, and every
            // message's line break costs from it too (`handler.py:343-346`).
            let mut remaining = i64::try_from(POOL_PREFIX_CHARS).unwrap_or(i64::MAX)
                - i64::try_from(prefix.chars().count()).unwrap_or(i64::MAX);
            for message in items {
                let text = py_dumps_sorted(message);
                let piece = if remaining > 0 {
                    head(&text, usize::try_from(remaining).unwrap_or(usize::MAX))
                } else {
                    String::new()
                };
                let taken = i64::try_from(piece.chars().count()).unwrap_or(i64::MAX) + 1;
                remaining -= taken;
                prefix.push_str(&piece);
                prefix.push('\n');
                if remaining <= 0 {
                    break;
                }
            }
            prefix
        }
    }
}
