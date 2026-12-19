//! The v1 record: its shape, the privacy redaction, the text-or-base64 encoding
//! and the random id (`RC1b`).
//!
//! The record is the one JSON object `tools/recorder/recorder.py`'s `_record`
//! (533-line proxy, lines 398-438) writes per request, key for key and type for
//! type, so a store this module writes and the `RC1a` proxy's store are the same
//! store and `replay.py` reads either. The keys, in the order Python inserts
//! them (`recorder.py` 401-435):
//!
//! | key | value |
//! | --- | --- |
//! | `v` | `1` |
//! | `id` | a random hex id (32 hex chars, [`random_id`]) |
//! | `start` | ISO 8601 UTC with milliseconds, ending `Z` ([`crate::recorder::clock::iso_ms`]) |
//! | `method`, `path` | the request line; `path` includes the query |
//! | `req_headers` | `[[name, value], ...]` in hyper's map order, redacted (see the order note below) |
//! | `req_body`, `req_body_b64` | the body as text, or base64 with `req_body_b64: true` when it is not UTF-8 ([`text_or_b64`]) |
//! | `status` | the status sent to the client; `null` when the client left before any response headers were produced |
//! | `resp_headers` | `[[name, value], ...]` as sent, hop-by-hop dropped and redacted; hyper-added framing headers (`date`, implicit `content-length`) included |
//! | `chunks`, `chunks_b64` | `[[t_ms, piece], ...]`, every piece base64 with `chunks_b64: true` when any piece is not UTF-8 on its own ([`encode_chunks`]) |
//! | `end_ms` | when the answer ended, ms since the request was received |
//! | `error` | `null`, `"client disconnected"` (a client cancel), or `"upstream: ..."` (a response body stream error) |
//! | `truncated` | `true` when `record_cap` cut the request or the answer |
//!
//! ## Privacy
//!
//! The values of `authorization`, `proxy-authorization`, `x-api-key`, `api-key`,
//! `cookie` and `set-cookie` are recorded as `<redacted>` ([`REDACTED_HEADERS`],
//! matched case-insensitively, [`redact_headers`]); the real values are never
//! written and never logged. A record's `req_body`/`chunks` may hold prompts and
//! code, so the store stays outside every git checkout (`recorder::store`) and
//! the record is written mode 0600.
//!
//! ## Rust differences from the Python proxy (unavoidable)
//!
//! * **Header-name case.** `http.server` hands the proxy the header names as the
//!   client sent them (`Content-Type`); hyper normalises every name to lower
//!   case, so this recorder writes `content-type`. HTTP names are
//!   case-insensitive and `replay.py` matches them lower-cased, so a replay is
//!   unaffected.
//! * **Repeated headers and order.** `http.server` keeps the client's header
//!   order and keeps repeated headers as separate lines; `http::HeaderMap`
//!   iterates in its own hash-table order (not insertion order) and yields
//!   every value separately, so a record keeps duplicates as separate pairs but
//!   can order them differently from the client's lines. HTTP header order is
//!   insignificant and `replay.py` matches names case-insensitively.
//! * **JSON spacing.** `json.dumps` writes `{"v": 1, ...}` (a space after each
//!   separator); `serde_json` writes the compact `{"v":1,...}`. Both are one
//!   valid JSON object per line and `replay.py`'s `json.loads` reads either.
//! * **Float text.** `t_ms`/`end_ms` are the same f64 milliseconds Python's
//!   `(monotonic - t0) * 1000.0` computes; the decimal text may differ by an
//!   ULP of formatting between `ryu` and Python's `repr`, and both round-trip to
//!   the same value.
//! * **`error` values.** A response body's own stream error (the engine's answer
//!   failing after headers were sent) is recorded as `"upstream: ..."`, as the
//!   proxy records an upstream failure; a client cancel is `"client
//!   disconnected"`, and a completed answer is `null`.

use std::collections::hash_map::RandomState;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;

/// The placeholder a redacted header value is recorded as (`recorder.py`'s
/// `REDACTED`).
pub const REDACTED: &str = "<redacted>";

/// The headers whose values are never recorded (`recorder.py`'s
/// `REDACTED_HEADERS`), matched case-insensitively.
pub const REDACTED_HEADERS: [&str; 6] = [
    "authorization",
    "proxy-authorization",
    "x-api-key",
    "api-key",
    "cookie",
    "set-cookie",
];

/// The hop-by-hop headers a response record drops (`recorder.py`'s
/// `HOP_BY_HOP`): they describe one connection, not the answer, and the proxy's
/// `resp_pairs` leaves them out of `resp_headers`.
pub const HOP_BY_HOP: [&str; 7] = [
    "connection",
    "keep-alive",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
];

/// Python's `text_or_b64` (`recorder.py` 34-38): the bytes as text when they are
/// valid UTF-8, else as base64 with the `true` flag. The base64 is the standard
/// alphabet with padding, as `base64.b64encode` writes.
#[must_use]
pub fn text_or_b64(data: &[u8]) -> (String, bool) {
    match std::str::from_utf8(data) {
        Ok(text) => (text.to_owned(), false),
        Err(_) => (STANDARD.encode(data), true),
    }
}

/// Whether a header name is one whose value is redacted
/// (`recorder.py`'s `name.lower() in REDACTED_HEADERS`).
#[must_use]
pub fn is_redacted(name: &str) -> bool {
    REDACTED_HEADERS
        .iter()
        .any(|redacted| name.eq_ignore_ascii_case(redacted))
}

/// Whether a header is hop-by-hop (`recorder.py`'s `name.lower() not in
/// HOP_BY_HOP`, inverted).
#[must_use]
pub fn is_hop_by_hop(name: &str) -> bool {
    HOP_BY_HOP.iter().any(|hop| name.eq_ignore_ascii_case(hop))
}

/// Python's `redact_headers` (`recorder.py` 41-47): every pair kept in order, a
/// redacted name's value replaced by `<redacted>`. The name is kept as written;
/// only the value is replaced, and the real value never reaches the record.
#[must_use]
pub fn redact_headers(pairs: &[(String, String)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(name, value)| {
            if is_redacted(name) {
                (name.clone(), REDACTED.to_owned())
            } else {
                (name.clone(), value.clone())
            }
        })
        .collect()
}

/// The record's `chunks`/`chunks_b64` pair, mirroring `recorder.py` 418-432:
/// every piece decoded as text when each is valid UTF-8 on its own, and *every*
/// piece base64 with `chunks_b64: true` when any one piece is not. A piece that
/// is a split UTF-8 sequence (a multi-byte character cut across two stream
/// chunks) makes the whole record base64, exactly as Python's per-piece
/// `decode('utf-8')` does.
#[must_use]
pub fn encode_chunks(pieces: &[(f64, Vec<u8>)]) -> (Vec<(f64, String)>, bool) {
    let mut decoded: Vec<(f64, String)> = Vec::with_capacity(pieces.len());
    for (t_ms, piece) in pieces {
        match std::str::from_utf8(piece) {
            Ok(text) => decoded.push((*t_ms, text.to_owned())),
            Err(_) => {
                return (
                    pieces
                        .iter()
                        .map(|(t_ms, piece)| (*t_ms, STANDARD.encode(piece)))
                        .collect(),
                    true,
                );
            }
        }
    }
    (decoded, false)
}

/// A random 32-hex-char id, the shape of `uuid.uuid4().hex`
/// (`recorder.py` 403). The codebase's established random-id pattern - a
/// randomly-seeded hasher over the nanosecond and a per-process counter
/// (`telemetry/logs.rs`'s `random_hex`, `flowtilla-api`'s `random_ids`) - gives
/// a unique id per request without a `rand` dependency; the id is an identifier,
/// not a secret, so it needs uniqueness rather than cryptographic strength.
#[must_use]
pub fn random_id() -> String {
    thread_local! {
        static SEED: RandomState = RandomState::new();
    }
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| u64::try_from(since.as_nanos()).unwrap_or(u64::MAX));
    let turn = COUNTER.fetch_add(1, Ordering::Relaxed);
    SEED.with(|seed| {
        let low = seed.hash_one((nanos, turn, 0u8));
        let high = seed.hash_one((nanos, turn, 1u8));
        format!("{low:016x}{high:016x}")
    })
}

/// One v1 record, its fields in the order Python inserts them so the JSON reads
/// the same. Built by `recorder::capture` when an answer ends and written as one
/// line by [`Record::to_line`].
#[derive(Debug, serde::Serialize)]
pub struct Record {
    /// Always `1` (the record format's version).
    pub v: u8,
    /// The random hex id ([`random_id`]).
    pub id: String,
    /// The ISO 8601 UTC start, milliseconds, ending `Z`.
    pub start: String,
    /// The request method.
    pub method: String,
    /// The request target, query included.
    pub path: String,
    /// The request headers in hyper's map order (lower-case names, duplicates
    /// kept separately), redacted.
    pub req_headers: Vec<(String, String)>,
    /// The request body as text, or base64.
    pub req_body: String,
    /// `true` when `req_body` is base64 (not UTF-8).
    pub req_body_b64: bool,
    /// The status sent to the client; `None` when the client left before any
    /// response headers were produced (`recorder.py`'s `status = None`).
    pub status: Option<u16>,
    /// The response headers as sent, hop-by-hop dropped, redacted.
    pub resp_headers: Vec<(String, String)>,
    /// `[[t_ms, piece], ...]`, each piece the ms-since-receipt and the bytes.
    pub chunks: Vec<(f64, String)>,
    /// `true` when every `chunks` piece is base64 (any piece was not UTF-8).
    pub chunks_b64: bool,
    /// When the answer ended, ms since the request was received.
    pub end_ms: f64,
    /// `null`, `"client disconnected"`, or `"upstream: ..."`.
    pub error: Option<String>,
    /// `true` when `record_cap` cut the request or the answer.
    pub truncated: bool,
}

impl Record {
    /// The record as one JSONL line: the compact JSON object plus the newline
    /// (`recorder.py`'s `json.dumps(record) + '\n'`, compact per the module note).
    #[must_use]
    pub fn to_line(&self) -> Vec<u8> {
        let mut line = serde_json::to_vec(self).unwrap_or_else(|_| b"{}".to_vec());
        line.push(b'\n');
        line
    }
}
