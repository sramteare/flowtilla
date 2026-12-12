//! Pure parsers for a child engine's monitoring payloads (no I/O).

use flowtilla_config::profile::PayloadFormat;
use serde_json::Value;

use crate::backend::{Metrics, SlotRow};
use crate::outcome::EngineError;

/// One Prometheus sample: the metric name, its labels in source order (the
/// values already unescaped), and the value.
pub type Sample = (String, Vec<(String, String)>, f64);

// The metric names that fill each [`Metrics`] field, by the exact spelling
// each engine prints. The data below is a table, not engine branches: one
// scrape carries one engine's names and the other lines are simply absent.
//
// The PROMPT_TOKENS field means prompt tokens READ (cache hits excluded,
// `Metrics::prompt_tokens_total`), and each engine spells that a little
// differently: llama.cpp counts it that way from the start (see
// [PROMPT_CACHE_HITS] - it is absent there by design), while vLLM and SGLang
// count the WHOLE prompt here and put the hits in their own counter, which
// [PROMPT_CACHE_HITS] names for the subtraction [`metrics_from_prometheus`]
// does.
//
// `llamacpp:prompt_tokens_total` - llama.cpp `tools/server/server-task.cpp`
// L1571, value `(double) metrics.prompt.count` L1573, prefixed `llamacpp:`
// at L1643 (`to_metrics`); L1572 already spells it "Number of prompt tokens
// processed, excluding cached tokens".
// `vllm:prompt_tokens_total` - vLLM `v1/metrics/loggers.py` L748 (counter
// `vllm:prompt_tokens`, incremented with `iteration_stats.num_prompt_tokens`
// - the whole prompt - at L1262; `prometheus_client` renders a counter
// sample with the `_total` suffix, as the `vllm/metrics.resp` fixture shows).
// `sglang:prompt_tokens_total` - SGLang `srt/observability/metrics_collector.py`
// L1985 (`TokenizerMetricsCollector`), `.inc(prompt_tokens)` - the whole
// prompt - at L2238.
const PROMPT_TOKENS: [&str; 3] = [
    "llamacpp:prompt_tokens_total",
    "vllm:prompt_tokens_total",
    "sglang:prompt_tokens_total",
];

// The prompt-CACHE-HIT counters still contained in the [PROMPT_TOKENS]
// totals above: subtracting their sum leaves the prompt tokens actually
// read, saturating at 0.
//
// `vllm:prompt_tokens_cached_total` - vLLM `v1/metrics/loggers.py` L773
// (counter `vllm:prompt_tokens_cached`, "Number of cached prompt tokens
// (local + external)", `_total` on render as above): the hits land here at
// L1269, `.inc(pts.cached_tokens)`.
// `sglang:cached_tokens_total` - SGLang `srt/observability/metrics_collector.py`
// L2064 ("Number of cached prompt tokens by source (device/host/storage)"):
// incremented with the hit at L2250 and L2263; its extra `cache_source`
// label (L2066) splits one hit into samples that [`sum_field`] adds back
// into one total.
//
// llama.cpp is deliberately NOT in this table: its `prompt_tokens_total`
// already EXCLUDES the hits - the HELP at `server-task.cpp` L1572 says so
// and the value is true: `metrics.prompt.count` only ever sees tokens put
// into a decode batch, since `add_prompt` (`server-common.h` L561-564) is
// fed by `metrics_queue_prompt` of the prompt truncated at the cached prefix
// (`server-context.cpp` L4468 and L5129) - so its `prompt_tokens_cached_total`
// (`server-task.cpp` L1575-1577) sits outside the total and would take the
// hit off a second time if listed here.
const PROMPT_CACHE_HITS: [&str; 2] = ["vllm:prompt_tokens_cached_total", "sglang:cached_tokens_total"];

// `llamacpp:tokens_predicted_total` - llama.cpp `server-task.cpp` L1583 +
// `llamacpp:` prefix L1643. `vllm:generation_tokens_total` - vLLM
// `loggers.py` L799 (counter `vllm:generation_tokens`, `_total` on render).
// `sglang:generation_tokens_total` - SGLang `metrics_collector.py` L1990.
const GENERATED_TOKENS: [&str; 3] = [
    "llamacpp:tokens_predicted_total",
    "vllm:generation_tokens_total",
    "sglang:generation_tokens_total",
];

// `llamacpp:requests_processing` - llama.cpp `server-task.cpp` L1623 +
// `llamacpp:` prefix L1643. `vllm:num_requests_running` - vLLM `loggers.py`
// L528. `sglang:num_running_reqs` - SGLang `metrics_collector.py` L385.
const REQUESTS_PROCESSING: [&str; 3] = [
    "llamacpp:requests_processing",
    "vllm:num_requests_running",
    "sglang:num_running_reqs",
];

// `vllm:kv_cache_usage_perc` - vLLM `loggers.py` L620. `sglang:token_usage` -
// SGLang `metrics_collector.py` L425. llama.cpp has no KV-cache gauge at all:
// `to_metrics` prints exactly the counters of `server-task.cpp` L1569-1612 and
// the gauges of L1613-1632 and none of them is a cache share, so a llama.cpp
// scrape leaves `kv_used_frac` at `None`.
const KV_USED_FRAC: [&str; 2] = ["vllm:kv_cache_usage_perc", "sglang:token_usage"];

/// Sum the finite values of every sample whose name is in `names`.
///
/// Counters and plain gauges sum across label sets on purpose: vLLM labels
/// every sample `model_name, engine` (`loggers.py` L499) so several engines
/// each carry their own share of the total, and `SGLang`'s tokenizer counters
/// add an `is_streaming` label (`metrics_collector.py` L1988) that splits one
/// total into two samples.
fn sum_field(samples: &[Sample], names: &[&str]) -> f64 {
    samples
        .iter()
        .filter(|(name, _, _)| names.contains(&name.as_str()))
        .map(|(_, _, value)| *value)
        .filter(|v| v.is_finite())
        .sum()
}

/// The running-request count, summed across label sets except that samples
/// carrying a `tp_rank` label are taken from rank `0` only.
///
/// `SGLang`'s scheduler gauges carry `model_name, engine_type, tp_rank,
/// pp_rank, moe_ep_rank` (`metrics_collector.py` L1467-1473, L384-388): by
/// default only the stats-logging rank collects them (`attn_tp_rank == 0`,
/// L1452-1454), but with `enable_metrics_for_all_schedulers` every TP rank
/// reports its identical copy of the scheduler's count, and summing over
/// `tp_rank` would multiply the count by the TP size. Rank `0` is the rank
/// that answers by default and the one whose copy is authoritative, so its
/// sample is the one kept. vLLM's and llama.cpp's samples carry no
/// `tp_rank` and are summed as they are.
fn requests_field(samples: &[Sample], names: &[&str]) -> f64 {
    let mut total = 0.0;
    for (name, labels, value) in samples {
        if !names.contains(&name.as_str()) || !value.is_finite() {
            continue;
        }
        if let Some((_, rank)) = labels.iter().find(|(key, _)| key == "tp_rank") {
            if rank != "0" {
                continue;
            }
        }
        total += value;
    }
    total
}

/// The highest finite value among the samples named in `names`, `None` when
/// the scrape carries none.
///
/// The KV-cache share is a fraction of *one* pool: with vLLM's per-`engine`
/// label sets (`loggers.py` L499, L620-624) the engines hold separate caches
/// and the honest single number is the fullest one, not a sum of fractions
/// (`SGLang`'s `tp_rank` samples of `token_usage`, L424-428, all carry the
/// one pool's share and agree, so the max is also right for them).
fn max_field(samples: &[Sample], names: &[&str]) -> Option<f32> {
    let fullest = samples
        .iter()
        .filter(|(name, _, _)| names.contains(&name.as_str()))
        .map(|(_, _, value)| *value)
        .filter(|v| v.is_finite())
        .fold(None, |acc: Option<f64>, v| Some(acc.map_or(v, |a| a.max(v))));
    fullest.and_then(f32_of)
}

/// Read an `f64` metric value back as the `f32` [`Metrics::kv_used_frac`]
/// holds: the same JSON-number read-back `stream.rs`'s `as_f32` uses, and a
/// value outside the `f32` range answers `None` instead of a lossy cast.
fn f32_of(v: f64) -> Option<f32> {
    serde_json::from_value(Value::from(v)).ok()
}

/// Read a finite metric value back as an unsigned integer: the number's
/// whole part rendered and parsed, saturating at `0` below (a difference of
/// two counters can catch the engines between their increments) and at the
/// target's maximum above (the way a checked conversion of an impossible
/// counter total can only answer).
fn uint_of<T: std::str::FromStr>(v: f64, maximum: T) -> T {
    // Display never writes an exponent, and the truncated value never a
    // fraction, so the text is the plain whole number and parses back.
    v.max(0.0).trunc().to_string().parse().unwrap_or(maximum)
}

/// Fill [`Metrics`] from one engine's `/metrics` body in the Prometheus text
/// format ([`parse_prometheus`] does the reading of samples).
///
/// `prompt_tokens_total` is the prompt tokens READ, cache hits excluded:
/// vLLM's and `SGLang`'s prompt totals count the whole prompt, so the cached
/// totals of [`PROMPT_CACHE_HITS`] are subtracted from the sum (saturating
/// at `0`); llama.cpp's total already excludes the hits and its cached
/// counter is not in the table, so it subtracts nothing.
///
/// Counters and gauges sum across label sets ([`sum_field`]);
/// `requests_processing` keeps only the `tp_rank="0"` samples of a labelled
/// scrape ([`requests_field`]); `kv_used_frac` takes the max and stays `None`
/// when no name of [`KV_USED_FRAC`] appears (llama.cpp prints no KV gauge, so
/// llama.cpp scrapes always answer `None`). A field no sample of the scrape
/// names is `0`/`None`: a body with no known metric at all gives the default
/// [`Metrics`].
#[must_use]
pub fn metrics_from_prometheus(text: &str) -> Metrics {
    let samples = parse_prometheus(text);
    // A data table, not an engine branch: a llama.cpp scrape names none of
    // PROMPT_CACHE_HITS, so its subtraction is 0.0 and its total stands.
    let read = sum_field(&samples, &PROMPT_TOKENS) - sum_field(&samples, &PROMPT_CACHE_HITS);
    Metrics {
        prompt_tokens_total: uint_of(read, u64::MAX),
        generated_tokens_total: uint_of(sum_field(&samples, &GENERATED_TOKENS), u64::MAX),
        requests_processing: uint_of(requests_field(&samples, &REQUESTS_PROCESSING), u32::MAX),
        kv_used_frac: max_field(&samples, &KV_USED_FRAC),
        // The engines' hit counters are not mapped to the hits field yet.
        prefix_cache_hit_tokens_total: None,
    }
}

fn slots_failed(message: String) -> EngineError {
    EngineError::Failed {
        status: None,
        kind: "slots".to_string(),
        message,
    }
}

fn u32_field(slot: &Value, key: &str) -> Option<u32> {
    u32::try_from(slot.get(key)?.as_u64()?).ok()
}

/// Read an engine's `/slots` body into [`SlotRow`]s.
///
/// Only [`PayloadFormat::LlamaServerJson`] has a parser and a fixture; the
/// other formats answer [`EngineError::Unsupported("slots")`]. For llama.cpp
/// (fields of `server_slot::to_json`, llama.cpp `tools/server/
/// server-context.cpp` L811-845, commit b1b770d90): `id` L815, `n_ctx` L816,
/// `busy` from `is_processing` L818, and `n_past` from `n_prompt_tokens`
/// L825 - `(int32_t) prompt.tokens.size()`, the prompt tokens the slot holds
/// in its KV cache, which is the context already read. The neighbouring
/// `n_prompt_tokens_cache` L827 is NOT that: `stats.n_prompt_cached` is set
/// once to the prompt's cached prefix at the prompt's start (L4346, the same
/// count feeds the `prompt_tokens_cached_total` metric at L4349) - the cache
/// hit of the prompt, not its size, and no growth of the slot's context ever
/// moves it. A slot that never had a task prints neither field (they appear
/// only while a task is present, L822-827), so its `n_past` is `0`.
///
/// # Errors
///
/// [`EngineError::Failed`] with `kind: "slots"` when the body is not a JSON
/// array of objects each carrying a numeric `id`, `n_ctx` and a boolean
/// `is_processing`.
pub fn parse_slots(format: PayloadFormat, body: &[u8]) -> Result<Vec<SlotRow>, EngineError> {
    match format {
        PayloadFormat::LlamaServerJson => {}
        PayloadFormat::PrometheusText | PayloadFormat::VllmJson | PayloadFormat::SglangJson => {
            return Err(EngineError::Unsupported("slots"))
        }
    }
    let value: Value = serde_json::from_slice(body).map_err(|e| slots_failed(format!("malformed slots JSON: {e}")))?;
    let items = value
        .as_array()
        .ok_or_else(|| slots_failed("slots payload is not a JSON array".to_string()))?;
    let mut rows = Vec::with_capacity(items.len());
    for item in items {
        let id = u32_field(item, "id").ok_or_else(|| slots_failed("slot without a numeric id".to_string()))?;
        let n_ctx = u32_field(item, "n_ctx").ok_or_else(|| slots_failed("slot without a numeric n_ctx".to_string()))?;
        let busy = item
            .get("is_processing")
            .and_then(Value::as_bool)
            .ok_or_else(|| slots_failed("slot without a boolean is_processing".to_string()))?;
        // The slot's context in its KV is `prompt.tokens` (L825); the cache
        // field beside it (L827) is only the prompt's cached prefix. A slot
        // that never had a task prints neither: no context is in it, so 0,
        // not a parse error.
        let n_past = item
            .get("n_prompt_tokens")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(0);
        rows.push(SlotRow {
            id,
            busy,
            n_ctx,
            n_past,
            owner: None,
            live: crate::backend::SlotLive::default(),
        });
    }
    Ok(rows)
}

/// Read an engine's `/metrics` body into [`Metrics`].
///
/// Only [`PayloadFormat::PrometheusText`] has a parser ([`metrics_from_prometheus`]);
/// the JSON formats of the built-in profiles answer
/// [`EngineError::Unsupported("metrics")`] - no built-in engine serves a JSON
/// `/metrics` and no fixture exists for one.
///
/// # Errors
///
/// [`EngineError::Unsupported`] for a format with no parser. The Prometheus
/// parser itself cannot fail: an unparsable line is skipped
/// ([`parse_prometheus`]) and an empty body gives the default [`Metrics`].
pub fn parse_metrics(format: PayloadFormat, body: &[u8]) -> Result<Metrics, EngineError> {
    match format {
        PayloadFormat::PrometheusText => Ok(metrics_from_prometheus(&String::from_utf8_lossy(body))),
        PayloadFormat::LlamaServerJson | PayloadFormat::VllmJson | PayloadFormat::SglangJson => {
            Err(EngineError::Unsupported("metrics"))
        }
    }
}

/// Parse the Prometheus text exposition format into samples.
///
/// Each sample is `(name, labels, value)`: `name` is the metric name,
/// `labels` preserves source order as `(key, value)` pairs (label values
/// are unescaped: `\"`, `\\` and `\n` inside quoted values are resolved),
/// `value` is the sample value with `NaN`, `+Inf`, `-Inf` and signed
/// infinities accepted. A trailing timestamp after the value is accepted
/// and ignored. Lines that are blank, start with `#` (help/type comments),
/// or are malformed (invalid name, unterminated or unparsable label block,
/// missing or unparsable value) are skipped silently, so one bad line in a
/// large `/metrics` scrape cannot lose the rest of the samples.
#[must_use]
pub fn parse_prometheus(text: &str) -> Vec<Sample> {
    let mut out = Vec::new();
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((name, rest)) = read_name(line) else {
            continue;
        };
        let (labels, rest) = if let Some(rest) = rest.strip_prefix('{') {
            match read_labels(rest) {
                Some(v) => v,
                None => continue,
            }
        } else {
            (Vec::new(), rest)
        };
        let value_field = rest.split_whitespace().next().unwrap_or("");
        let Ok(value) = value_field.parse::<f64>() else {
            continue;
        };
        if !name_valid(name) {
            continue;
        }
        out.push((name.to_string(), labels, value));
    }
    out
}

fn name_valid(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' || c == ':' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | ':'))
}

fn read_name(line: &str) -> Option<(&str, &str)> {
    let end = line
        .find(|c: char| c == '{' || c.is_ascii_whitespace())
        .unwrap_or(line.len());
    if end == 0 {
        return None;
    }
    Some((&line[..end], &line[end..]))
}

// `rest` starts right after the opening `{`; returns labels and the text
// after the closing `}`.
fn read_labels(mut rest: &str) -> Option<(Vec<(String, String)>, &str)> {
    let mut labels = Vec::new();
    loop {
        rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix('}') {
            return Some((labels, after));
        }
        let key_end = rest
            .find('=')
            .filter(|i| rest[..*i].chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !rest[..*i].is_empty())?;
        let key = &rest[..key_end];
        let mut chars = rest[key_end + 1..].char_indices();
        if chars.next()?.1 != '"' {
            return None;
        }
        let mut value = String::new();
        let mut escaped = false;
        let mut consumed = key_end + 2;
        let mut closed = false;
        for (i, c) in chars {
            consumed = key_end + 1 + i + c.len_utf8();
            if escaped {
                match c {
                    'n' => value.push('\n'),
                    '\\' => value.push('\\'),
                    '"' => value.push('"'),
                    other => value.push(other),
                }
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                closed = true;
                break;
            } else {
                value.push(c);
            }
        }
        if !closed {
            return None;
        }
        labels.push((key.to_string(), value));
        rest = rest[consumed..].trim_start();
        if let Some(after) = rest.strip_prefix(',') {
            rest = after;
        } else {
            rest = rest.strip_prefix('}')?;
            return Some((labels, rest));
        }
    }
}
