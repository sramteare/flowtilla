//! LB2: the generic adapter's read-only probes - the Prometheus text parser
//! and the known-metric table (`openai_child::metrics`), the llama.cpp slot
//! parser, and the HTTP health/slots/metrics/sleep calls
//! (`openai_child::probe`) against the scripted fake (`tests/
//! fake_openai/fake.rs`) replaying the recorded fixtures.
//!
//! The fake runs on plain std threads; every test uses the default
//! current-thread runtime and bounds each await with `tokio::time::timeout`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

// The shared fake also serves other test binaries; nothing of it may read as
// dead code here, so the tests below use every part of it.
#[path = "fake_openai/fake.rs"]
mod fake;

use std::net::SocketAddr;
use std::time::Duration;

use fake::{fixture, sse_steps, start, Resp, Route, Step};
use flowtilla_config::profile::PayloadFormat;
use flowtilla_engine::backend::{Health, Metrics, SlotRow};
use flowtilla_engine::openai_child::metrics::{metrics_from_prometheus, parse_metrics, parse_prometheus, parse_slots};
use flowtilla_engine::openai_child::probe;
use flowtilla_engine::openai_child::profile::builtin;
use flowtilla_engine::outcome::EngineError;

const CALL: Duration = Duration::from_secs(5);
/// Far under the fake's 5 s stall step: the probe must give up first.
const SHORT: Duration = Duration::from_millis(200);
const STALL: Duration = Duration::from_secs(5);
/// Past even the test's own bound: only the probe obeying `bound` ends a
/// health wait on time when the engine answers nothing at all.
const LONG_STALL: Duration = Duration::from_secs(120);

async fn bounded<T>(future: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(20), future)
        .await
        .expect("the test stayed inside its bound")
}

fn addr(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

fn fixture_text(rel: &str) -> String {
    String::from_utf8(fixture(rel).body).expect("fixture body is UTF-8")
}

fn send(rel: &str) -> Vec<Step> {
    vec![Step::Send(fixture(rel))]
}

fn plain(status: u16, body: &[u8]) -> Vec<Step> {
    vec![Step::Send(Resp {
        status,
        headers: Vec::new(),
        body: body.to_vec(),
    })]
}

// ------------------------------------------------------------ parse_prometheus

#[test]
fn prometheus_llama_fixture() {
    let samples = parse_prometheus(&fixture_text("llama_server/metrics.resp"));
    assert_eq!(samples.len(), 15); // 10 counters + 5 gauges, none labelled
    assert_eq!(samples[0].0, "llamacpp:prompt_tokens_total");
    assert_eq!(samples[0].1, Vec::<(String, String)>::new());
    assert_eq!(samples[0].2, 12345.0);
    let deferred = samples.iter().find(|s| s.0 == "llamacpp:requests_deferred");
    assert_eq!(deferred.map(|s| s.2), Some(0.0));
}

#[test]
fn prometheus_vllm_and_sglang_fixtures() {
    let vllm = parse_prometheus(&fixture_text("vllm/metrics.resp"));
    assert_eq!(vllm.len(), 5);
    assert_eq!(vllm[0].0, "vllm:num_requests_running");
    assert_eq!(vllm[0].1, vec![("model_name".to_string(), "m".to_string())]);
    assert_eq!(vllm[0].2, 2.0);

    let sglang = parse_prometheus(&fixture_text("sglang/metrics.resp"));
    assert_eq!(sglang.len(), 6);
    let running = sglang
        .iter()
        .find(|s| s.0 == "sglang:num_running_reqs")
        .expect("the fixture carries it");
    // The HELP/TYPE lines drop `_total` and the scheduler gauges carry the
    // five-label set of `metrics_collector.py` L1467-1473.
    assert_eq!(
        running.1,
        vec![
            ("model_name".to_string(), "Llama-3.1-8B-Instruct".to_string()),
            ("engine_type".to_string(), "unified".to_string()),
            ("tp_rank".to_string(), "0".to_string()),
            ("pp_rank".to_string(), "0".to_string()),
            ("moe_ep_rank".to_string(), "0".to_string()),
        ]
    );
    assert!(sglang.iter().any(|s| s.0 == "sglang:prompt_tokens_total"));
}

#[test]
fn prometheus_labels_unescape_quotes_backslash_newline() {
    // Prometheus label escaping: \" \\ and \n inside the quoted value.
    let samples = parse_prometheus(r#"m{a="say \"hi\"",b="c:\\d\ne"} 1"#);
    assert_eq!(samples.len(), 1);
    assert_eq!(
        samples[0].1,
        vec![
            ("a".to_string(), "say \"hi\"".to_string()),
            ("b".to_string(), "c:\\d\ne".to_string()),
        ]
    );
    assert_eq!(samples[0].2, 1.0);
}

#[test]
fn prometheus_nan_inf_and_timestamp() {
    let samples = parse_prometheus("nan_s NaN\npos_s +Inf\nneg_s -Inf\nwith_ts 3 1395066363000000\n");
    assert_eq!(samples.len(), 4);
    assert!(samples[0].2.is_nan());
    assert_eq!(samples[1].2, f64::INFINITY);
    assert_eq!(samples[2].2, f64::NEG_INFINITY);
    // The timestamp is accepted and ignored: the value is 3, not 1.4e15.
    assert_eq!(samples[3].2, 3.0);
}

#[test]
fn prometheus_skips_malformed_lines() {
    let text =
        "# HELP m a metric\n# TYPE m gauge\n\n9bad 1\n{a=\"1\"} 2\nnovalue\nbad x\nlbl{a=\"unclosed} 3\nok_sample 7\n";
    let samples = parse_prometheus(text);
    assert_eq!(samples.len(), 1, "only the one good line survives: {samples:?}");
    assert_eq!(samples[0].0, "ok_sample");
    assert_eq!(samples[0].2, 7.0);
}

// ----------------------------------------------------- metrics_from_prometheus

#[test]
fn metrics_llama_fixture_gives_its_numbers() {
    let m = metrics_from_prometheus(&fixture_text("llama_server/metrics.resp"));
    assert_eq!(
        m,
        Metrics {
            prompt_tokens_total: 12345,
            generated_tokens_total: 6789,
            requests_processing: 1,
            // llama.cpp prints no KV-cache gauge (server-task.cpp
            // L1569-1632): the field stays None.
            kv_used_frac: None,
            prefix_cache_hit_tokens_total: None,
        }
    );
}

#[test]
fn metrics_vllm_fixture_gives_its_numbers() {
    let m = metrics_from_prometheus(&fixture_text("vllm/metrics.resp"));
    assert_eq!(
        m,
        Metrics {
            prompt_tokens_total: 4096,
            generated_tokens_total: 1024,
            requests_processing: 2,
            kv_used_frac: Some(0.35),
            prefix_cache_hit_tokens_total: None,
        }
    );
}

#[test]
fn metrics_sglang_fixture_gives_its_numbers() {
    let m = metrics_from_prometheus(&fixture_text("sglang/metrics.resp"));
    assert_eq!(
        m,
        Metrics {
            prompt_tokens_total: 4096,
            generated_tokens_total: 1024,
            requests_processing: 2,
            kv_used_frac: Some(0.35),
            prefix_cache_hit_tokens_total: None,
        }
    );
}

#[test]
fn metrics_sum_counters_and_gauges_over_the_engine_label_sets() {
    // vLLM labels every sample `model_name, engine` (loggers.py L499): one
    // process can host several engines, each carrying its own share.
    let m = metrics_from_prometheus(
        r#"vllm:prompt_tokens_total{model_name="m",engine="0"} 10.0
vllm:prompt_tokens_total{model_name="m",engine="1"} 5.0
vllm:generation_tokens_total{model_name="m",engine="0"} 3.0
vllm:generation_tokens_total{model_name="m",engine="1"} 4.0
vllm:num_requests_running{model_name="m",engine="0"} 2.0
vllm:num_requests_running{model_name="m",engine="1"} 3.0
"#,
    );
    assert_eq!(m.prompt_tokens_total, 15);
    assert_eq!(m.generated_tokens_total, 7);
    assert_eq!(m.requests_processing, 5);
    assert_eq!(m.kv_used_frac, None);
}

#[test]
fn metrics_kv_used_frac_takes_the_max_not_the_sum() {
    // Two engine caches hold separate fractions: the honest single number
    // is the fullest one (0.8), not their sum (1.0).
    let m = metrics_from_prometheus(
        r#"vllm:kv_cache_usage_perc{model_name="m",engine="0"} 0.8
vllm:kv_cache_usage_perc{model_name="m",engine="1"} 0.2
"#,
    );
    assert_eq!(m.kv_used_frac, Some(0.8));
}

#[test]
fn metrics_sglang_counter_splits_sum_across_is_streaming() {
    // SGLang's tokenizer counters split the total between streaming and
    // non-streaming requests (metrics_collector.py L1988).
    let m = metrics_from_prometheus(
        r#"sglang:prompt_tokens_total{model_name="m",engine_type="unified",is_streaming="true"} 40.0
sglang:prompt_tokens_total{model_name="m",engine_type="unified",is_streaming="false"} 60.0
sglang:generation_tokens_total{model_name="m",engine_type="unified",is_streaming="true"} 30.0
sglang:generation_tokens_total{model_name="m",engine_type="unified",is_streaming="false"} 45.0
"#,
    );
    assert_eq!(m.prompt_tokens_total, 100);
    assert_eq!(m.generated_tokens_total, 75);
}

#[test]
fn metrics_running_requests_over_tp_ranks_would_overcount_so_rank_zero_wins() {
    // With metrics for all schedulers every TP rank reports the scheduler's
    // identical count under its own tp_rank (metrics_collector.py
    // L1467-1473): 2 + 2 would be 4 requests where the scheduler has 2.
    let m = metrics_from_prometheus(
        r#"sglang:num_running_reqs{model_name="m",engine_type="unified",tp_rank="0",pp_rank="0",moe_ep_rank="0"} 2.0
sglang:num_running_reqs{model_name="m",engine_type="unified",tp_rank="1",pp_rank="0",moe_ep_rank="0"} 2.0
"#,
    );
    assert_eq!(m.requests_processing, 2);
}

#[test]
fn metrics_prompt_total_is_the_prompt_read_not_the_prompt_counted() {
    // vLLM counts the WHOLE prompt in prompt_tokens_total (loggers.py L1262)
    // and the hits in prompt_tokens_cached_total (L773, L1269): what the
    // engine READ is the difference.
    let m = metrics_from_prometheus(
        r#"vllm:prompt_tokens_total{model_name="m"} 4096.0
vllm:prompt_tokens_cached_total{model_name="m"} 1024.0
"#,
    );
    assert_eq!(m.prompt_tokens_total, 3072);
}

#[test]
fn metrics_sglang_cached_tokens_sums_its_cache_sources_before_subtracting() {
    // sglang:cached_tokens_total splits one hit over cache_source labels
    // (metrics_collector.py L2064-L2066, L2250, L2263); the subtracted hit
    // is their sum, taken from the whole-prompt total of L1985/L2238.
    let m = metrics_from_prometheus(
        r#"sglang:prompt_tokens_total{model_name="m",engine_type="unified",is_streaming="true"} 4096.0
sglang:cached_tokens_total{model_name="m",engine_type="unified",cache_source="device"} 700.0
sglang:cached_tokens_total{model_name="m",engine_type="unified",cache_source="host"} 324.0
"#,
    );
    assert_eq!(m.prompt_tokens_total, 3072);
}

#[test]
fn metrics_prompt_total_subtraction_saturates_at_zero() {
    // Two counters increment separately; a scrape cannot report more read
    // than there were hits, so the difference never goes negative.
    let m = metrics_from_prometheus(
        r#"vllm:prompt_tokens_total{model_name="m"} 10.0
vllm:prompt_tokens_cached_total{model_name="m"} 40.0
"#,
    );
    assert_eq!(m.prompt_tokens_total, 0);
}

#[test]
fn metrics_llama_cached_counter_is_never_subtracted() {
    // llama.cpp's total already excludes the hits (server-task.cpp
    // L1571-1573): its prompt_tokens_cached_total (L1575-1577) is outside
    // the total, and subtracting it would take the hit off twice.
    let m = metrics_from_prometheus("llamacpp:prompt_tokens_total 100\nllamacpp:prompt_tokens_cached_total 40\n");
    assert_eq!(m.prompt_tokens_total, 100);
}

#[test]
fn metrics_llama_exponent_rendered_value_counts() {
    // server-task.cpp L1643 writes the sample with a default std::ostream,
    // so a counter at or over 1e7 renders in exponent form - and the field
    // still counts tokens, not the digits of the mantissa.
    let m = metrics_from_prometheus("llamacpp:tokens_predicted_total 1.23457e+07\n");
    assert_eq!(m.generated_tokens_total, 12_345_700);
}

// ---------------------------------------------------------------- parse_slots

#[test]
fn slots_llama_fixture_both_shapes() {
    let rows = parse_slots(PayloadFormat::LlamaServerJson, &fixture("llama_server/slots.resp").body).unwrap();
    assert_eq!(
        rows,
        vec![
            // The slot with a task: n_past is n_prompt_tokens - the whole
            // context in its KV (120), not the cache-hit field (64).
            // (Approved expectation change of the LB2 fix round.)
            SlotRow {
                id: 0,
                busy: true,
                n_ctx: 16384,
                n_past: 120,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
            // The slot that never had a task: only id/n_ctx/speculative/
            // is_processing - its n_past is 0.
            SlotRow {
                id: 1,
                busy: false,
                n_ctx: 16384,
                n_past: 0,
                owner: None,
                live: flowtilla_engine::backend::SlotLive::default(),
            },
        ]
    );
}

#[test]
fn slots_n_past_is_the_prompt_never_the_cache_hit() {
    // A first turn with nothing cached (server-context.cpp L825 exports the
    // slot KV's prompt.tokens, L827 the cache hit, L4346): the whole prompt
    // is the context already read, the cache-hit 0 says nothing about it.
    let body = br#"[{"id":0,"n_ctx":8192,"speculative":false,"is_processing":true,"id_task":7,"n_prompt_tokens":10240,"n_prompt_tokens_processed":10240,"n_prompt_tokens_cache":0}]"#;
    let rows = parse_slots(PayloadFormat::LlamaServerJson, body).unwrap();
    assert_eq!(rows[0].n_past, 10240);
}

#[test]
fn slots_other_formats_are_unsupported() {
    for format in [
        PayloadFormat::PrometheusText,
        PayloadFormat::VllmJson,
        PayloadFormat::SglangJson,
    ] {
        let err = parse_slots(format, b"whatever").unwrap_err();
        assert_eq!(err, EngineError::Unsupported("slots"));
    }
}

#[test]
fn slots_malformed_body_is_failed() {
    for body in [
        b"not json".as_slice(),
        b"{\"id\":0}".as_slice(),      // an object, not the array /slots answers
        b"[{\"n_ctx\":8}]".as_slice(), // a slot without an id
    ] {
        let err = parse_slots(PayloadFormat::LlamaServerJson, body).unwrap_err();
        let EngineError::Failed { status, kind, message } = err else {
            panic!("malformed body {body:?}: not a Failed: {err:?}");
        };
        assert_eq!(status, None);
        assert_eq!(kind, "slots");
        assert_ne!(message, "");
    }
}

#[test]
fn parse_metrics_dispatches_on_format() {
    let m = parse_metrics(PayloadFormat::PrometheusText, b"llamacpp:requests_processing 2").unwrap();
    assert_eq!(m.requests_processing, 2);
    for format in [
        PayloadFormat::LlamaServerJson,
        PayloadFormat::VllmJson,
        PayloadFormat::SglangJson,
    ] {
        assert_eq!(
            parse_metrics(format, b"{}").unwrap_err(),
            EngineError::Unsupported("metrics")
        );
    }
}

// --------------------------------------------------------------------- health

#[tokio::test]
async fn health_llama_loading_then_ready() {
    let fake = start(vec![Route::get(
        "/health",
        vec![
            send("llama_server/health_loading.resp"),
            send("llama_server/health_ok.resp"),
        ],
    )]);
    let profile = builtin("llama_server").unwrap();
    let a = addr(fake.port);
    assert_eq!(bounded(probe::health(a, &profile.health, CALL)).await, Health::Loading);
    assert_eq!(bounded(probe::health(a, &profile.health, CALL)).await, Health::Ready);
    let seen = fake.requests();
    assert_eq!(seen.len(), 2);
    assert!(seen.iter().all(|r| r.method == "GET" && r.path == "/health"));
}

#[tokio::test]
async fn health_sglang_starting_and_unhealthy_are_loading() {
    // The sglang profile answers 503 for every not-ok state
    // (`loading_status: [503]`): Starting and UnHealthy look the same to
    // this probe, and both mean "not ready, keep waiting".
    for rel in ["sglang/health_starting.resp", "sglang/health_unhealthy.resp"] {
        let fake = start(vec![Route::get("/health", vec![send(rel)])]);
        let profile = builtin("sglang").unwrap();
        let h = bounded(probe::health(addr(fake.port), &profile.health, CALL)).await;
        assert_eq!(h, Health::Loading, "{rel}");
    }
}

#[tokio::test]
async fn health_vllm_refused_connection_is_loading() {
    // vLLM binds its port only once the model is loaded, and its profile
    // has no loading_status: "nothing listening" is the loading answer.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let profile = builtin("vllm").unwrap();
    let h = bounded(probe::health(addr(port), &profile.health, CALL)).await;
    assert_eq!(h, Health::Loading);
}

#[tokio::test]
async fn health_unexpected_status_is_failed_naming_status_and_path() {
    let fake = start(vec![Route::get("/health", vec![plain(500, b"boom")])]);
    let profile = builtin("llama_server").unwrap();
    let h = bounded(probe::health(addr(fake.port), &profile.health, CALL)).await;
    let Health::Failed(text) = h else {
        panic!("a 500 is not {h:?}");
    };
    assert!(text.contains("500"), "{text}");
    assert!(text.contains("/health"), "{text}");
}

#[tokio::test]
async fn health_stall_past_the_bound_is_loading() {
    // backend.rs: Health::Loading is "starting or not answering yet" and
    // Failed is "ended and asking to be ended". A probe that times out only
    // proves "not answering" - whether the process lives and how long
    // Loading may take is the supervisor's knowledge and deadline, not the
    // probe's. (Approved expectation change of the LB2 fix round.)
    //
    // The fake stalls past this test's own bound too: the only thing that
    // ends the wait on time is the probe obeying `bound`.
    let fake = start(vec![Route::get("/health", vec![vec![Step::Stall(LONG_STALL)]])]);
    let profile = builtin("llama_server").unwrap();
    let h = bounded(probe::health(addr(fake.port), &profile.health, SHORT)).await;
    assert_eq!(h, Health::Loading);
}

#[tokio::test]
async fn health_broken_connection_is_loading() {
    // A connection the engine broke is "not answering" too, and only that.
    let fake = start(vec![Route::get("/health", vec![vec![Step::Close]])]);
    let profile = builtin("llama_server").unwrap();
    let h = bounded(probe::health(addr(fake.port), &profile.health, CALL)).await;
    assert_eq!(h, Health::Loading);
}

#[tokio::test]
async fn health_big_body_answers_by_status_only() {
    // 4 MiB + 1: health reads the status before (and instead of) the body,
    // so an oversized body is never read and cannot turn the answer - a 200
    // is Ready whatever body follows it.
    let big = vec![b'x'; 4 * 1024 * 1024 + 1];
    let fake = start(vec![Route::get("/health", vec![plain(200, &big)])]);
    let profile = builtin("llama_server").unwrap();
    let h = bounded(probe::health(addr(fake.port), &profile.health, CALL)).await;
    assert_eq!(h, Health::Ready);
    assert_eq!(fake.requests().len(), 1);
}

// -------------------------------------------------------------- slots/metrics

#[tokio::test]
async fn slots_replays_the_fixture_over_http() {
    let fake = start(vec![Route::get("/slots", vec![send("llama_server/slots.resp")])]);
    let profile = builtin("llama_server").unwrap();
    let endpoint = profile.slots.clone().unwrap();
    let rows = bounded(probe::slots(addr(fake.port), &endpoint, CALL)).await.unwrap();
    assert_eq!(rows.len(), 2);
    assert_eq!(
        rows[0],
        SlotRow {
            id: 0,
            busy: true,
            n_ctx: 16384,
            n_past: 120,
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        }
    );
    assert_eq!(
        rows[1],
        SlotRow {
            id: 1,
            busy: false,
            n_ctx: 16384,
            n_past: 0,
            owner: None,
            live: flowtilla_engine::backend::SlotLive::default(),
        }
    );
}

#[tokio::test]
async fn slots_disabled_501_is_failed_with_the_status() {
    let fake = start(vec![Route::get(
        "/slots",
        vec![send("llama_server/slots_disabled.resp")],
    )]);
    let profile = builtin("llama_server").unwrap();
    let endpoint = profile.slots.clone().unwrap();
    let err = bounded(probe::slots(addr(fake.port), &endpoint, CALL))
        .await
        .unwrap_err();
    let EngineError::Failed { status, kind, message } = err else {
        panic!("501 must arrive as Failed: {err:?}");
    };
    assert_eq!(status, Some(501));
    assert_eq!(kind, "slots");
    assert!(message.contains("slots endpoint"), "{message}");
}

#[tokio::test]
async fn slots_stall_is_timed_out() {
    let fake = start(vec![Route::get("/slots", vec![vec![Step::Stall(STALL)]])]);
    let profile = builtin("llama_server").unwrap();
    let endpoint = profile.slots.clone().unwrap();
    let err = bounded(probe::slots(addr(fake.port), &endpoint, SHORT))
        .await
        .unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::TimedOut {
                op: "slots",
                after_s: 1
            }
        ),
        "a 200 ms bound must end as TimedOut naming the whole second that \
         covers it, never 0 s: {err:?}"
    );
}

#[tokio::test]
async fn slots_body_over_the_cap_is_failed_naming_the_cap() {
    // 4 MiB + 1 is the engine's oversized reply, not a transport break.
    let big = vec![b'x'; 4 * 1024 * 1024 + 1];
    let fake = start(vec![Route::get("/slots", vec![plain(200, &big)])]);
    let profile = builtin("llama_server").unwrap();
    let endpoint = profile.slots.clone().unwrap();
    let err = bounded(probe::slots(addr(fake.port), &endpoint, CALL))
        .await
        .unwrap_err();
    let EngineError::Failed { status, kind, message } = err else {
        panic!("an oversized reply is a Failed, not {err:?}");
    };
    assert_eq!(status, None);
    assert_eq!(kind, "slots");
    assert_eq!(message, "the reply is larger than 4 MiB");
}

#[tokio::test]
async fn metrics_body_over_the_cap_is_failed_naming_the_cap() {
    let big = vec![b'x'; 4 * 1024 * 1024 + 1];
    let fake = start(vec![Route::get("/metrics", vec![plain(200, &big)])]);
    let profile = builtin("vllm").unwrap();
    let endpoint = profile.metrics.clone().unwrap();
    let err = bounded(probe::metrics(addr(fake.port), &endpoint, CALL))
        .await
        .unwrap_err();
    let EngineError::Failed { status, kind, message } = err else {
        panic!("an oversized reply is a Failed, not {err:?}");
    };
    assert_eq!(status, None);
    assert_eq!(kind, "metrics");
    assert_eq!(message, "the reply is larger than 4 MiB");
}

#[tokio::test]
async fn metrics_replays_each_engine_fixture() {
    for (engine, rel, want) in [
        (
            "llama_server",
            "llama_server/metrics.resp",
            Metrics {
                prompt_tokens_total: 12345,
                generated_tokens_total: 6789,
                requests_processing: 1,
                kv_used_frac: None,
                prefix_cache_hit_tokens_total: None,
            },
        ),
        (
            "vllm",
            "vllm/metrics.resp",
            Metrics {
                prompt_tokens_total: 4096,
                generated_tokens_total: 1024,
                requests_processing: 2,
                kv_used_frac: Some(0.35),
                prefix_cache_hit_tokens_total: None,
            },
        ),
        (
            "sglang",
            "sglang/metrics.resp",
            Metrics {
                prompt_tokens_total: 4096,
                generated_tokens_total: 1024,
                requests_processing: 2,
                kv_used_frac: Some(0.35),
                prefix_cache_hit_tokens_total: None,
            },
        ),
    ] {
        let fake = start(vec![Route::get("/metrics", vec![send(rel)])]);
        let profile = builtin(engine).unwrap();
        let endpoint = profile.metrics.clone().unwrap();
        let got = bounded(probe::metrics(addr(fake.port), &endpoint, CALL)).await;
        assert_eq!(got.unwrap(), want, "{engine}");
    }
}

#[tokio::test]
async fn slots_answered_chunked_still_parses() {
    // A body that arrives in pieces: hyper decodes the chunked transfer
    // encoding, so the probe still gets the whole slot table to parse.
    let resp = fixture("llama_server/slots.resp");
    let fake = start(vec![Route::get("/slots", vec![sse_steps(&resp)])]);
    let profile = builtin("llama_server").unwrap();
    let endpoint = profile.slots.clone().unwrap();
    let rows = bounded(probe::slots(addr(fake.port), &endpoint, CALL)).await.unwrap();
    assert_eq!(rows.len(), 2);
}

#[tokio::test]
async fn metrics_broken_connection_is_failed_naming_the_break() {
    let fake = start(vec![Route::get("/metrics", vec![vec![Step::Close]])]);
    let profile = builtin("vllm").unwrap();
    let endpoint = profile.metrics.clone().unwrap();
    let err = bounded(probe::metrics(addr(fake.port), &endpoint, CALL))
        .await
        .unwrap_err();
    let EngineError::Failed { status, kind, .. } = err else {
        panic!("a broken connection must arrive as Failed: {err:?}");
    };
    assert_eq!(status, None);
    assert_eq!(kind, "metrics");
}

#[tokio::test]
async fn metrics_stall_is_timed_out() {
    let fake = start(vec![Route::get("/metrics", vec![vec![Step::Stall(STALL)]])]);
    let profile = builtin("vllm").unwrap();
    let endpoint = profile.metrics.clone().unwrap();
    let err = bounded(probe::metrics(addr(fake.port), &endpoint, SHORT))
        .await
        .unwrap_err();
    assert!(
        matches!(err, EngineError::TimedOut { op: "metrics", .. }),
        "the bound must end as TimedOut: {err:?}"
    );
}

// ------------------------------------------------------------------ sleep/wake

#[tokio::test]
async fn sleep_and_wake_post_their_paths() {
    let fake = start(vec![
        Route::post("/sleep", vec![plain(200, b"")]),
        Route::post("/wake_up", vec![plain(200, b"")]),
    ]);
    let profile = builtin("vllm").unwrap();
    let calls = profile.sleep.clone().unwrap();
    let a = addr(fake.port);
    assert_eq!(bounded(probe::sleep(a, &calls, CALL)).await, Ok(()));
    assert_eq!(bounded(probe::wake(a, &calls, CALL)).await, Ok(()));
    let seen = fake.requests();
    assert_eq!(seen.len(), 2);
    assert_eq!((seen[0].method.as_str(), seen[0].path.as_str()), ("POST", "/sleep"));
    assert_eq!((seen[1].method.as_str(), seen[1].path.as_str()), ("POST", "/wake_up"));
    // Plain targets with no query, the address as HOST, and an empty body:
    // the checkpoint calls carry no payload.
    // The sleep path carries its level/mode query: vllm/entrypoints/serve/dev/sleep/api_router.py:29-30.
    assert_eq!(seen[0].query, "level=1&mode=wait");
    assert_eq!(seen[1].query, "");
    assert!(seen[0].headers.iter().any(|(n, v)| n == "host" && v == &a.to_string()));
    assert_eq!(seen[0].body, Vec::<u8>::new());
    assert_eq!(seen[1].body, Vec::<u8>::new());
}

#[tokio::test]
async fn sleep_refusal_is_failed_with_the_status() {
    let fake = start(vec![Route::post("/sleep", vec![plain(503, b"busy")])]);
    let profile = builtin("vllm").unwrap();
    let calls = profile.sleep.clone().unwrap();
    let err = bounded(probe::sleep(addr(fake.port), &calls, CALL)).await.unwrap_err();
    let EngineError::Failed { status, kind, .. } = err else {
        panic!("a refusal must arrive as Failed: {err:?}");
    };
    assert_eq!(status, Some(503));
    assert_eq!(kind, "sleep");
}

#[tokio::test]
async fn wake_stall_is_timed_out() {
    let fake = start(vec![Route::post("/wake_up", vec![vec![Step::Stall(STALL)]])]);
    let profile = builtin("vllm").unwrap();
    let calls = profile.sleep.clone().unwrap();
    let err = bounded(probe::wake(addr(fake.port), &calls, SHORT)).await.unwrap_err();
    assert!(
        matches!(err, EngineError::TimedOut { op: "wake", .. }),
        "the bound must end as TimedOut: {err:?}"
    );
}
