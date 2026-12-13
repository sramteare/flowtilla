//! Per-request records: the finished request's summary the route reports with
//! `RequestEnded`; the router stores it in its model's history and never reads
//! it (lane F, TM8).
//!
//! The row this module renders is the Python's history row: the dict literal
//! inside `Service.run`'s request `finally` (`basalt @ 0db0a4faa
//! serve/service.py` 2325-2336), and the `/metrics?model=` view of it is
//! `hist[::-1][:REQUESTS_SHOWN]` (`serve/service.py` 1246). The goldens under
//! `tests/data/records_tm8/` are generated from the reference by `gen.py`.

use std::time::Instant;

use flowtilla_engine::generate::FinishReason;
use serde_json::{Map, Value};

/// One finished request's report: the engine figures of the request the route
/// ended, carried to the router on `Event::RequestEnded` and stored on the
/// model's history record without the router reading any of it. The keys are
/// the history row's (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RequestSummary {
    /// The endpoint the request ran on; feeds the row's `path` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub path: String,
    /// The slot the request landed on; feeds the row's `slot` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub slot: Option<u32>,
    /// When the request started, in unix seconds; feeds the row's `time` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub started_unix_s: f64,
    /// How long the request took, in seconds; feeds the row's `duration_s` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub duration_s: f64,
    /// The API's finish string, stored as given; feeds the row's `finish` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub finish: String,
    /// The prompt's token count; feeds the row's `prompt_tokens` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub prompt_tokens: u32,
    /// The prefix tokens the cache reused; feeds the row's `reused` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub reused: Option<u32>,
    /// The tokens the engine output; feeds the row's `output_tokens` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub output_tokens: u32,
    /// The prompt phase's milliseconds, where the engine reports them; feeds
    /// the row's `prompt_ms` key (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub prompt_ms: Option<f64>,
    /// The decode phase's milliseconds, where the engine reports them; feeds
    /// the row's `decode_tok_s` figure (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub decode_ms: Option<f64>,
    /// The tokens the engine counts as generated; feeds the row's
    /// `decode_tok_s` figure (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub generated: Option<u32>,
    /// The time to the first token, in seconds; feeds the row's `ttft_s` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub ttft_s: Option<f64>,
    /// The speculative drafts the engine offered; feeds the row's
    /// `drafts_offered` key (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub drafts_offered: Option<u64>,
    /// The speculative drafts the engine accepted; feeds the row's
    /// `drafts_accepted` key (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub drafts_accepted: Option<u64>,
    /// The cache's hit rate over the window; feeds the row's `hit_rate` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub hit_rate: Option<f64>,
    /// The `PCIe` share of the window; feeds the row's `pcie_share` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub pcie_share: Option<f64>,
    /// The SSD share of the window; feeds the row's `ssd_share` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub ssd_share: Option<f64>,
    /// The window's mean draft length; feeds the row's `draft_len` key
    /// (`basalt @ 0db0a4faa serve/service.py 2325-2337`).
    pub draft_len: Option<f64>,
}

/// How many finished requests `/metrics?model=` lists, newest first: Python's
/// `REQUESTS_SHOWN` (`basalt @ 0db0a4faa serve/service.py` 79), the bound of
/// the `hist[::-1][:REQUESTS_SHOWN]` view (`serve/service.py` 1246).
pub const REQUESTS_SHOWN: usize = 12;

/// The instants of one request's life, as the route saw them. The record's
/// `duration_s` and `ttft_s` are measured from `started` - the moment the
/// prompt went to the engine, Python's `st["started"]` (`basalt @ 0db0a4faa
/// serve/service.py` 1853, 2460) - and never from `arrived`: the Prometheus
/// `ttft_s` is `first_token - arrived` (`serve/service.py` 2321), a different
/// figure the record does not store.
#[derive(Debug, Clone, Copy)]
pub struct Times {
    /// When the request started, in unix seconds: the row's `time` key
    /// (`basalt @ 0db0a4faa serve/service.py` 2326).
    pub started_unix_s: f64,
    /// When the prompt went to the engine, the route's monotonic reading: the
    /// record's `duration_s` and `ttft_s` are measured from here
    /// (`serve/service.py` 2314, 2327).
    pub started: Instant,
    /// When the request arrived at the route; the record does not read it -
    /// the Prometheus ttft will (`serve/service.py` 1798, 2321; TM2).
    pub arrived: Instant,
    /// The first token's instant, where one arrived: the row's `ttft_s`
    /// (`serve/service.py` 2313-2314, 2335).
    pub first_token: Option<Instant>,
    /// When the request ended: Python's `now_done` (`serve/service.py` 2315).
    pub ended: Instant,
}

/// The engine's figures of one request, as the route holds them when the
/// request ends: the `Done`'s counts and timings, `None` where the engine
/// reported none (the fake's and the generic adapter's zeros stand for
/// unmeasured, as `Usage`/`Timings`' docs say).
#[derive(Debug, Clone, Copy, Default)]
pub struct Figures {
    /// The prompt's token count (`prompt_tokens_seen`).
    pub prompt_tokens_seen: u32,
    /// The prefix tokens the cache reused, where the engine reported it.
    pub reused: Option<u32>,
    /// The tokens the engine output.
    pub output_tokens: u32,
    /// The prompt phase's milliseconds, where the engine reported them.
    pub prompt_ms: Option<f64>,
    /// The decode phase's milliseconds, where the engine reported them.
    pub decode_ms: Option<f64>,
    /// The tokens the engine counts as generated, where it reported them.
    pub generated: Option<u32>,
}

/// The history row's finish word for the engine's ending: Python's own, never
/// the API's - the row holds `stop`, `length`, `error`, `cancel` or
/// `disconnect` (`basalt @ 0db0a4faa serve/service.py` 2275 and 2557 for
/// `cancel`, 2131 and 2550 for `error`, 2001 and 2038 - a reply that ended on
/// tool calls is `stop`). The API's `openai_finish` answers `stop` for Cancel
/// and Error, which is why the row does not use it.
///
/// Every `FinishReason` is named here, so a new one cannot slip into a wrong
/// word through a catch-all.
///
/// `rust_differs`: Python rewords a `"length"` that ended short of its cap
/// while the server is stopping as `"error"` (`basalt @ 0db0a4faa
/// serve/service.py` 2276-2278: `finish == "length" and n < max_new and
/// self.stopping.is_set()`) - the engine's `QUIT` ended the reply, not the
/// cap. The route cannot tell the two apart yet: it can read the server's
/// stopping flag, but the guard that builds the record holds no `max_new`, and
/// the request's `max_tokens` reaches the route only through another lane's
/// pending change to `started()`. The route applies the reword once its guard
/// holds the request's `max_new`.
#[must_use]
pub fn history_finish(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::ToolCalls => "stop",
        FinishReason::Length => "length",
        FinishReason::Cancel => "cancel",
        FinishReason::Error => "error",
    }
}

/// The prompt tokens a request got through: all of them, unless the finish
/// word is a cancel mid-read, in which case the tokens read plus the ones
/// reused. The caller passes the history word from [`history_finish`], not the
/// API's: for a cancel it is the `DONE` line's own word (`basalt @ 0db0a4faa
/// serve/service.py` 2275, 2557), so the two agree exactly where the min can
/// fire. `prompt_read` is None in production today - the engine's `Done`
/// carries no prompt count - so the min never fires yet. Python:
/// `prompt_tokens_seen` (`basalt @ 0db0a4faa serve/service.py` 2650-2655) -
/// the row's `prompt_tokens` is its answer over the prompt's token count
/// (`seen = prompt_tokens_seen(len(ids), last)`, 2302, 2328).
#[must_use]
pub fn prompt_tokens_seen(prompt_tokens: u32, finish: &str, reused: Option<u32>, prompt_read: Option<u32>) -> u32 {
    let Some(read) = prompt_read else {
        return prompt_tokens;
    };
    if finish != "cancel" {
        return prompt_tokens;
    }
    prompt_tokens.min(reused.unwrap_or(0).saturating_add(read))
}

/// The row's figures from the engine's `Done` (`basalt @ 0db0a4faa
/// serve/service.py` 2325-2336): `reused` is the `DONE`'s own count, `0`
/// included - Python stores `last.get("reused")` as it stands (2329) and the
/// `DONE` always carries it - and `generated` is its completion count (2330,
/// the `generated` the `decode_tok_s` figure divides). The plain numbers keep
/// this crate free of any engine type: the route passes the `Done`'s fields.
#[must_use]
pub fn figures_of_done(
    prompt_tokens_seen: u32,
    cached_tokens: u32,
    completion_tokens: u32,
    prompt_ms: Option<f64>,
    decode_ms: Option<f64>,
    output_tokens: u32,
) -> Figures {
    Figures {
        prompt_tokens_seen,
        reused: Some(cached_tokens),
        output_tokens,
        prompt_ms,
        decode_ms,
        generated: Some(completion_tokens),
    }
}

/// The figures of a request that ended without the engine's `Done`: the prompt
/// count it learned, Python's `n` (the tokens already consumed), and no `Done`
/// figures (`last = {}`; `basalt @ 0db0a4faa serve/service.py` 2285-2336 - the
/// row's `reused`, `prompt_ms` and the `generated` behind `decode_tok_s` all
/// read `last`, which is empty when no `DONE` line arrived).
#[must_use]
pub fn figures_without_done(prompt_tokens_seen: u32, output_tokens: u32) -> Figures {
    Figures {
        prompt_tokens_seen,
        reused: None,
        output_tokens,
        prompt_ms: None,
        decode_ms: None,
        generated: None,
    }
}

/// One finished request's summary, from what the route already holds when the
/// request ends.
///
/// Python: the row's figures are computed in the request's `finally`
/// (`basalt @ 0db0a4faa serve/service.py` 2283-2337): `duration_s` is
/// `round(now_done - started, 1)` (2327) and `ttft_s` is `round(ttft, 2)`
/// (2335) where `ttft = ft - st["started"]` (2314) - both measured from the
/// moment the prompt went to the engine, not from the arrival. The figures
/// the engine does not report (`drafts_offered`, `drafts_accepted`,
/// `hit_rate`, `pcie_share`, `ssd_share`, `draft_len`) stay `None` until
/// IR-12/TM9: the fake and the generic adapter do not report them.
#[must_use]
pub fn summary_of(path: &str, slot: Option<u32>, times: &Times, finish: &str, figures: &Figures) -> RequestSummary {
    RequestSummary {
        path: path.to_string(),
        slot,
        started_unix_s: times.started_unix_s,
        duration_s: py_round((times.ended - times.started).as_secs_f64(), 1),
        finish: finish.to_string(),
        prompt_tokens: figures.prompt_tokens_seen,
        reused: figures.reused,
        output_tokens: figures.output_tokens,
        prompt_ms: figures.prompt_ms,
        decode_ms: figures.decode_ms,
        generated: figures.generated,
        ttft_s: times
            .first_token
            .map(|first| py_round((first - times.started).as_secs_f64(), 2)),
        drafts_offered: None,
        drafts_accepted: None,
        hit_rate: None,
        pcie_share: None,
        ssd_share: None,
        draft_len: None,
    }
}

/// One finished request's row: Python's history dict (`basalt @ 0db0a4faa
/// serve/service.py` 2325-2336), in Python's key order, `None` where the
/// literal carries `None`. `decode_tok_s` is not stored on the summary - it
/// is computed here the way the literal computes it:
/// `round(generated / (decode_ms / 1000), 1)` when `n and generated and
/// decode_ms` (2330-2331), `None` otherwise - and the `id` is the caller's
/// (Python's `r_{account.requests_done:04d}`, 2326; TM10 numbers it).
pub fn row(summary: &RequestSummary, id: &str) -> Value {
    // Python: `if n and last.get("generated") and last.get("decode_ms")`
    // (2331): every figure truthy - a zero count, a missing generated count
    // or a zero decode leaves the row's `decode_tok_s` None.
    let decode_tok_s = summary
        .generated
        .zip(summary.decode_ms)
        .filter(|&(generated, decode_ms)| summary.output_tokens != 0 && generated != 0 && decode_ms != 0.0)
        .map(|(generated, decode_ms)| py_round(f64::from(generated) / (decode_ms / 1000.0), 1));
    let mut row = Map::new();
    row.insert("id".to_string(), Value::String(id.to_string()));
    row.insert("path".to_string(), Value::String(summary.path.clone()));
    row.insert("slot".to_string(), summary.slot.map_or(Value::Null, Value::from));
    row.insert("time".to_string(), Value::from(summary.started_unix_s));
    row.insert("duration_s".to_string(), Value::from(summary.duration_s));
    row.insert("finish".to_string(), Value::String(summary.finish.clone()));
    row.insert("prompt_tokens".to_string(), Value::from(summary.prompt_tokens));
    row.insert("reused".to_string(), summary.reused.map_or(Value::Null, Value::from));
    row.insert("output_tokens".to_string(), Value::from(summary.output_tokens));
    row.insert(
        "prompt_ms".to_string(),
        summary.prompt_ms.map_or(Value::Null, Value::from),
    );
    row.insert(
        "decode_tok_s".to_string(),
        decode_tok_s.map_or(Value::Null, Value::from),
    );
    row.insert(
        "hit_rate".to_string(),
        summary.hit_rate.map_or(Value::Null, Value::from),
    );
    row.insert(
        "pcie_share".to_string(),
        summary.pcie_share.map_or(Value::Null, Value::from),
    );
    row.insert(
        "ssd_share".to_string(),
        summary.ssd_share.map_or(Value::Null, Value::from),
    );
    row.insert(
        "drafts_offered".to_string(),
        summary.drafts_offered.map_or(Value::Null, Value::from),
    );
    row.insert(
        "drafts_accepted".to_string(),
        summary.drafts_accepted.map_or(Value::Null, Value::from),
    );
    row.insert("ttft_s".to_string(), summary.ttft_s.map_or(Value::Null, Value::from));
    row.insert(
        "draft_len".to_string(),
        summary.draft_len.map_or(Value::Null, Value::from),
    );
    Value::Object(row)
}

/// What [`rows`] reads of a history record: the core's `RequestRecord`
/// implements it (`core/types.rs`), so this module stays the leaf it is -
/// naming `core::types` from here would close a module cycle with
/// `core::types`' own reach into this module (`RequestSummary`), which
/// `tests/cycles.rs` of flowtilla-workspace-checks refuses.
pub trait HistoryRow {
    /// The turn the request ran on, as the number the row's `id` renders.
    fn turn_no(&self) -> u64;
    /// The summary the route reported, if it reported one.
    fn summary(&self) -> Option<&RequestSummary>;
    /// The row's accounted number (TM10b-2a, Python's `requests_done`), the
    /// number its `id` renders; `None` before the core numbers it, and then the
    /// turn's number stands in.
    fn number(&self) -> Option<u64> {
        None
    }
}

/// A model's finished requests as the `/metrics?model=` page reads them:
/// Python's `hist[::-1][:REQUESTS_SHOWN]` (`basalt @ 0db0a4faa
/// serve/service.py` 1246, `REQUESTS_SHOWN` at 79) - newest first, at most
/// `shown` rows. The history is the core's, newest last; `T` is its
/// [`RequestRecord`] (via [`HistoryRow`]), and the row's `id` is its
/// accounted number, Python's `account.requests_done` (`serve/service.py`
/// 2326, TM10b-2a), the turn's number standing in where none was given.
///
/// A record without a summary is skipped: a summary arrives with the request's
/// end (`Event::RequestEnded`), and a record without one carries none of the
/// API's figures - only finished requests ran, and Python's `requests` list
/// shows the rows the request's `finally` wrote (`serve/service.py`
/// 2283-2337).
pub fn rows<T: HistoryRow>(history: &[T], shown: usize) -> Vec<Value> {
    history
        .iter()
        .rev()
        .filter_map(|record| {
            record
                .summary()
                .map(|summary| (record.number().unwrap_or_else(|| record.turn_no()), summary))
        })
        .take(shown)
        .map(|(number, summary)| row(summary, &format!("r_{number:04}")))
        .collect()
}

/// Python's `round` (`basalt @ 0db0a4faa serve/service.py` 2327, 2330,
/// 2335-2336): correctly rounded to `digits` decimal places on the exact
/// binary value, ties to even. Rust's `{:.digits}` formatting rounds the exact
/// binary value the same way, and parsing the answer back is the double
/// Python's `round` returns; a figure that is not finite stands as it is
/// (Python's `round` keeps `inf` and `NaN`).
fn py_round(value: f64, digits: usize) -> f64 {
    let text = format!("{value:.digits$}");
    match text.parse::<f64>() {
        Ok(rounded) => rounded,
        Err(_) => value,
    }
}
