//! Tests of the `FakeBackend`'s side of the P0a freeze: the new `Backend`
//! methods (`health`, `slots`, `metrics`, `tokenize`, `detokenize`,
//! `answer_now`, `wrap_up`), the new request fields riding a generation, and
//! the `Delta`/`Done` the fake answers with.
//!
//! Python: no single twin — the fake stands in for the engines the phase-2
//! adapters speak for (`serve/engine/process.py`'s `DONE` figures, the
//! `--mock-engine`'s byte tokenizer of `docs/design.md` §5.5).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;

use flowtilla_config::sampling::SamplingValue;
use flowtilla_engine::backend::{Backend, Health};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::generate::{
    ContentPart, Delta, FinishReason, GenEvent, GenRequest, GenStream, Prompt, Role, Sampling, Timings, TokenLogprob,
    ToolCall, ToolCallDelta, ToolChoice, ToolSpec, Usage,
};
use flowtilla_engine::outcome::EngineError;

mod common;

use common::{gen, spec, swallow};

/// An engine that is up, under generation 5.
async fn up(reply: Vec<String>) -> FakeBackend {
    let be = FakeBackend::builder("A").reply(reply).build();
    be.start(&spec("A", &[0]), gen(5), swallow()).await.expect("start");
    be
}

/// The `Done`'s figures, as the test reads them.
struct DoneFigures {
    finish_reason: FinishReason,
    usage: Usage,
    timings: Timings,
}

/// Read a generation to its end: the deltas' content in order, the `Done`'s
/// figures. An engine failure is a test failure, not a value.
async fn drain(stream: &mut GenStream) -> (Vec<String>, DoneFigures) {
    let mut seen = Vec::new();
    let mut done = None;
    while let Some(event) = stream.next().await {
        match event {
            GenEvent::Delta(delta) => seen.push(delta.content),
            GenEvent::Done {
                finish_reason,
                usage,
                timings,
                ..
            } => {
                done = Some(DoneFigures {
                    finish_reason,
                    usage,
                    timings,
                });
                break;
            }
            GenEvent::Error(err) => panic!("the engine failed the request: {err}"),
            GenEvent::Counted { .. } => {}
        }
    }
    (seen, done.expect("the engine reported its end"))
}

/// Python: adapted: the engine's health the router's views read (plan §2:
/// "running health"): `Ready` while up, `Loading` before the first start,
/// `Failed` with the death note once the process is gone.
#[tokio::test]
async fn health_is_loading_before_up_ready_while_up_and_failed_after() {
    let be = FakeBackend::builder("A")
        .death_note("the engine was killed by signal 11")
        .build();
    assert_eq!(be.health().await.expect("health"), Health::Loading);
    be.start(&spec("A", &[]), gen(1), swallow()).await.expect("up");
    assert_eq!(be.health().await.expect("health"), Health::Ready);
    be.kill_now();
    assert_eq!(
        be.health().await.expect("health"),
        Health::Failed("the engine was killed by signal 11".to_string())
    );
}

/// Python: no fake answers a slot table today; the method exists for the
/// generic adapter's slots URL (plan §4). The fake keeps the `Unsupported`
/// default.
#[tokio::test]
async fn slots_is_unsupported() {
    let be = up(vec!["one".to_string()]).await;
    let err = be.slots().await.expect_err("the fake has no slot table");
    assert!(matches!(err, EngineError::Unsupported("slots")), "{err}");
}

/// Python: the engine's counters are the server's `/metrics` aggregate
/// (`serve/handler.py` 514); the fake keeps the `Unsupported` default.
#[tokio::test]
async fn metrics_is_unsupported() {
    let be = up(vec!["one".to_string()]).await;
    let err = be.metrics().await.expect_err("the fake has no metrics");
    assert!(matches!(err, EngineError::Unsupported("metrics")), "{err}");
}

/// Python: the `--mock-engine`'s byte tokenizer (`docs/design.md` §5.5): the
/// fake answers text as its bytes and back.
#[tokio::test]
async fn tokenize_and_detokenize_round_trip_the_bytes() {
    let be = up(vec!["one".to_string()]).await;
    let ids = be.tokenize("héllo").await.expect("tokenize");
    assert_eq!(ids, vec![104, 195, 169, 108, 108, 111]);
    let text = be.detokenize(&ids).await.expect("detokenize");
    assert_eq!(text, "héllo");
    let empty = be.tokenize("").await.expect("tokenize");
    assert_eq!(empty, Vec::<u32>::new());
    assert_eq!(be.detokenize(&empty).await.expect("detokenize"), "");
}

/// Python: `/v1/answer_now` (`serve/live.py` 83-96) stops a running engine
/// softly; the fake has no running engine to stop and keeps `Unsupported`.
#[tokio::test]
async fn answer_now_is_unsupported() {
    let be = up(vec!["one".to_string()]).await;
    let lease = flowtilla_engine::generate::Lease {
        replica: 0,
        generation: 5,
    };
    let err = be.answer_now(lease).await.expect_err("the fake never answers now");
    assert!(matches!(err, EngineError::Unsupported("answer_now")), "{err}");
}

/// Python: the thinking-budget wrap-up (`serve/service.py` 367-397); the fake
/// has no thinking to wrap up and keeps `Unsupported`.
#[tokio::test]
async fn wrap_up_is_unsupported() {
    let be = up(vec!["one".to_string()]).await;
    let lease = flowtilla_engine::generate::Lease {
        replica: 0,
        generation: 5,
    };
    let err = be.wrap_up(lease).await.expect_err("the fake never wraps up");
    assert!(matches!(err, EngineError::Unsupported("wrap_up")), "{err}");
}

/// A request carrying every new field rides the fake: the reply comes back as
/// content-only deltas and a `Done` with the tokens it sent as
/// `completion_tokens` and zero timings (the Python's `DONE` line answers its
/// own `generated` count, `serve/engine/process.py` 750).
#[tokio::test]
async fn a_request_carrying_every_field_answers_content_deltas_and_done_usage() {
    let be = up(vec!["one".to_string(), "two".to_string(), "three".to_string()]).await;
    let mut extra = BTreeMap::new();
    extra.insert("tfs".to_string(), SamplingValue::Decimal(0.95));
    let request = GenRequest {
        sampling: Sampling {
            temperature: Some(0.7),
            top_p: Some(0.9),
            top_k: Some(40),
            min_p: Some(0.05),
            repeat_penalty: Some(1.1),
            presence_penalty: Some(0.0),
            frequency_penalty: Some(0.0),
            penalty_last_n: Some(64),
            seed: Some(7),
            logit_bias: vec![(3, -1.5)],
            extra,
        },
        stop: vec!["</think>".to_string()],
        logprobs: Some(3),
        tools: vec![ToolSpec {
            description: Some("answer now".to_string()),
            ..ToolSpec::new("now".to_string(), "{}".to_string())
        }],
        grammar: Some("{\"type\": \"object\"}".to_string()),
        session: Some("sess-1".to_string()),
        reasoning: flowtilla_engine::generate::ReasoningSpec {
            effort: Some("low".to_string()),
            budget_tokens: Some(512),
            ..flowtilla_engine::generate::ReasoningSpec::default()
        },
        ..GenRequest::new(
            Prompt::Messages(vec![flowtilla_engine::generate::ChatMessage::new(
                Role::User,
                vec![ContentPart::Text("hi".to_string())],
            )]),
            0,
        )
    };
    let mut stream = be
        .generate(
            flowtilla_engine::generate::Lease {
                replica: 0,
                generation: 5,
            },
            request,
        )
        .await
        .expect("the engine answers");
    let (seen, done) = drain(&mut stream).await;
    assert_eq!(seen, vec!["one", "two", "three"]);
    assert_eq!(done.finish_reason, FinishReason::Stop);
    assert_eq!(done.usage.completion_tokens, 3);
    assert_eq!(done.usage.prompt_tokens, 0);
    assert_eq!(done.usage.cached_tokens, 0);
    assert_eq!(done.timings.prompt_ms, 0.0);
    assert_eq!(done.timings.generate_ms, 0.0);
}

/// The number as it reaches the engine's wire: the Python's JSON double. The
/// bound takes whatever the request's field holds, so an f32 field's widening
/// to the wire's f64 is the conversion under test - and the f64 field is the
/// double whole.
fn on_the_wire(x: impl Into<f64>) -> f64 {
    x.into()
}

/// The sampling numbers ride the request as the Python's JSON doubles: a
/// `temperature` of 0.1 reaches the engine's wire as exactly 0.1. An f32 held
/// the word and widened back to f64 would put `0.10000000149011612` on the GEN
/// line (LA1 maps `Sampling` onto the wire), so the request the fake's
/// `generate` takes carries the double whole.
#[tokio::test]
async fn sampling_temperature_round_trips_as_the_json_double() {
    let be = up(vec!["one".to_string()]).await;
    let request = GenRequest {
        sampling: Sampling {
            temperature: Some(0.1),
            ..Sampling::default()
        },
        ..GenRequest::text("hi".to_string(), 1)
    };
    let temperature = request.sampling.temperature;
    let mut stream = be
        .generate(
            flowtilla_engine::generate::Lease {
                replica: 0,
                generation: 5,
            },
            request,
        )
        .await
        .expect("the engine answers");
    drain(&mut stream).await;
    let x = on_the_wire(temperature.expect("the temperature rides the request"));
    assert_eq!(x.to_string(), "0.1");
}

/// The cap cuts the reply and the `Done` counts the tokens it sent, not the
/// tokens the reply held (`serve/engine/process.py` 750: `generated`).
#[tokio::test]
async fn a_capped_generation_counts_the_tokens_it_sent() {
    let be = up(vec!["one".to_string(), "two".to_string(), "three".to_string()]).await;
    let mut stream = be
        .generate(
            flowtilla_engine::generate::Lease {
                replica: 0,
                generation: 5,
            },
            GenRequest::text(String::new(), 2),
        )
        .await
        .expect("the engine answers");
    let (seen, done) = drain(&mut stream).await;
    assert_eq!(seen, vec!["one", "two"]);
    assert_eq!(done.finish_reason, FinishReason::Length);
    assert_eq!(done.usage.completion_tokens, 2);
}

/// A request cancelled as too slow ends with the cut-off error after the
/// tokens the channel kept (T4.5): the producer stops at the channel's
/// capacity (`docs/design.md` §3.2, `generate.rs`'s `Stopped::TooSlow`).
#[tokio::test]
async fn a_too_slow_request_ends_with_the_cut_off_error() {
    let reply: Vec<String> = (0..flowtilla_engine::generate::TOKEN_CHANNEL_CAPACITY + 136)
        .map(|n| format!("t{n}"))
        .collect();
    let be = up(reply).await;
    let mut stream = be
        .generate(
            flowtilla_engine::generate::Lease {
                replica: 0,
                generation: 5,
            },
            GenRequest::text(String::new(), 0),
        )
        .await
        .expect("the engine answers");
    // Read nothing: the channel fills to its capacity and the producer stops
    // there, cancelled as too slow. Wait for the engine to release the request
    // (the terminal event rides the stream's tail by then), then read.
    for _ in 0..500 {
        if be.generating() == 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(be.generating(), 0, "the engine never released the request");
    let mut seen = 0_usize;
    let mut terminal = None;
    while let Some(event) = stream.next().await {
        match event {
            GenEvent::Delta(_) => seen += 1,
            GenEvent::Done { .. } => panic!("a too-slow request ended with a clean finish"),
            GenEvent::Error(err) => {
                terminal = Some(GenEvent::Error(err));
                break;
            }
            GenEvent::Counted { .. } => {}
        }
    }
    assert_eq!(
        seen,
        flowtilla_engine::generate::TOKEN_CHANNEL_CAPACITY,
        "the full channel kept its tokens"
    );
    assert!(
        matches!(
            &terminal,
            Some(GenEvent::Error(EngineError::Failed { status: Some(503), .. }))
        ),
        "the too-slow request ends with the cut-off error, got {terminal:?}"
    );
}

/// A delta carrying every field survives the channel: the tool-call fragments
/// and the logprobs ride with the content. The fake answers content-only
/// deltas, so this drives the channel the way every adapter's producer does
/// (`docs/design.md` §3.2: one bounded channel per request).
#[tokio::test]
async fn a_delta_carrying_every_field_survives_the_channel() {
    let (mut stream, producer) = flowtilla_engine::generate::channel();
    let delta = Delta {
        content: "hi".to_string(),
        reasoning: "think".to_string(),
        tool_calls: vec![ToolCallDelta {
            index: 0,
            id: Some("call-1".to_string()),
            name: Some("now".to_string()),
            arguments: "{}".to_string(),
        }],
        logprobs: vec![TokenLogprob {
            token: 7,
            logprob: -0.25,
        }],
        lp: Vec::new(),
        prompt_ms: None,
        reused: None,
    };
    producer.delta(&delta).expect("the channel takes it");
    producer.done_simple(FinishReason::Stop);
    producer.end();
    // The sender goes away: the stream's tail is the terminal event, and the
    // read ends there (as every other channel test's does).
    drop(producer);
    let mut seen = None;
    while let Some(event) = stream.next().await {
        if let GenEvent::Delta(got) = event {
            seen = Some(got);
        }
    }
    assert_eq!(seen, Some(delta));
}

/// The fake's capabilities are the static ones: the new capability bools are
/// `false` by default and a test's set rides back through the fake.
#[tokio::test]
async fn capabilities_carry_the_new_fields_through_the_fake() {
    let plain = FakeBackend::builder("A").build();
    let caps = plain.capabilities();
    assert!(!caps.prompt_cache);
    assert!(!caps.token_prompts);
    let be = FakeBackend::builder("A")
        .capabilities(
            Capabilities::new()
                .with_can_unload(true)
                .with_prompt_cache(true)
                .with_token_prompts(true),
        )
        .build();
    let caps = be.capabilities();
    assert!(caps.can_unload);
    assert!(caps.prompt_cache);
    assert!(caps.token_prompts);
}

/// `GenRequest::text` defaults every other field: today's callers build one
/// call.
#[test]
fn the_text_constructor_defaults_every_other_field() {
    let request = GenRequest::text("hi".to_string(), 12);
    assert_eq!(request.input, Prompt::Text("hi".to_string()));
    assert_eq!(request.max_new, 12);
    assert_eq!(request.sampling, Sampling::default());
    assert_eq!(request.stop, Vec::<String>::new());
    assert_eq!(request.logprobs, None);
    assert_eq!(request.tools, Vec::<ToolSpec>::new());
    assert_eq!(request.tool_choice, ToolChoice::Auto);
    assert_eq!(request.grammar, None);
    assert_eq!(request.session, None);
    assert_eq!(request.reasoning, flowtilla_engine::generate::ReasoningSpec::default());
}

/// A whole tool call rides a message: the `ChatMessage`/`ToolCall` shapes
/// round-trip through the request.
#[test]
fn a_tool_call_rides_a_message() {
    let call = ToolCall {
        id: "call-1".to_string(),
        name: "now".to_string(),
        arguments: "{}".to_string(),
    };
    let message = flowtilla_engine::generate::ChatMessage {
        tool_calls: vec![call.clone()],
        ..flowtilla_engine::generate::ChatMessage::new(Role::Assistant, vec![ContentPart::Text("done".to_string())])
    };
    assert_eq!(message.tool_calls, vec![call]);
    let result = flowtilla_engine::generate::ChatMessage {
        tool_call_id: Some("call-1".to_string()),
        name: Some("now".to_string()),
        ..flowtilla_engine::generate::ChatMessage::new(
            Role::Tool,
            vec![ContentPart::Image {
                url: "http://x/y.png".to_string(),
            }],
        )
    };
    assert_eq!(result.role, Role::Tool);
}
