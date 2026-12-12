//! C1a round 3b run 2a: the rendered prompt's ids, encoded OFF the session loop.
//!
//! A `Prompt::Messages` request on a `text_prompt` engine is rendered and handed over as text, and
//! the session encodes its ids on a blocking task while the first pass runs. A pass that ends in a
//! continuation before the ids exist PARKS THAT REQUEST ONLY (`RequestSide::parked`, the sink's
//! `PassStep::Wait`); the encode's `Event::Encoded` resumes it through `TokenSink::resume_pass`,
//! and an encode that failed fails the request with its own text.
//!
//! Both tests run the production `ShaperSink` (the fixture's `maker`) over the tee'd conformance
//! fake with TWO slots, so the fake advertises `text_prompt=1` - the switch the session's render
//! path reads - and the request reaches a continuation exactly as
//! `the_thinking_budget_wrap_up_runs_a_second_pass` does, only over a message list.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::basalt::render::{encode_rendered, render_text, RenderModel, RenderTemplate};
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, GenStream, Prompt, Role,
};
use flowtilla_engine::outcome::EngineError;
use flowtilla_models::bpe::Bpe;
use flowtilla_models::qwen4_encoding::EncodeOptions;

use super::render_helpers::junction_bpe;
use super::render_models::{fake_bpe, qwen4_effort, qwen_forced_opening};
use crate::fixture::{collect, maker, Served, MAX_NEW};

/// The bound of every await: the fake decodes one token per 20 ms (`fake_batch.py` 20, 240).
const WAIT: Duration = Duration::from_secs(30);

/// How long the parked request is watched before the encode is released: pass 1 is the budget's
/// four tokens (`fake_batch.py` 20, 240: ~80 ms of decode), so this is already six times that -
/// and a park that never comes, or an encode that was never held, FAILS here instead of hanging.
const PARK_WAIT: Duration = Duration::from_millis(500);

/// The context the fake advertises (`--ready`) and the words every rendered test starts it with:
/// TWO slots, because the fake advertises `text_prompt=1` only with `--max-running` at 2 or more
/// (`fake_batch.py`'s INFO line) - and that word is the switch the session's render path reads.
/// 512 leaves a rendered prompt of ~73 of the fake's tokens and the answer's cap [`MAX_NEW`] both
/// inside the context.
const CTX: u32 = 512;
const WORDS: [&str; 4] = ["--max-running", "2", "--ready", "512"];

/// A model on the Qwen4 template with the given tokenizer (`tests/basalt_le4_render.rs` 48-58).
fn rendered_model(tok: &'static Bpe) -> RenderModel {
    RenderModel {
        template: RenderTemplate::Qwen4(EncodeOptions::default()),
        tok,
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: qwen4_effort,
        minimal_off: false,
    }
}

/// A thinking request over one user turn: the shape the fixture's `think_req` has over tokens, as
/// a message list - the prompt C1a renders and the session encodes in the background.
fn messages_req() -> GenRequest {
    let message = ChatMessage::new(Role::User, vec![ContentPart::Text("Hello".to_string())]);
    let mut request = GenRequest::new(Prompt::Messages(vec![message]), MAX_NEW);
    request.reasoning.thinking = true;
    // The gate (C): this is the complete translation the session may render.
    request.render_ok = true;
    request
}

/// The text the background encode of [`messages_req`] fails with on the junction tokenizer: the
/// same render and the same tokenizer the served model carries, so the failed-encode test compares
/// the request's error with the encode's own failure and not with a typed string.
fn encode_failure() -> String {
    let model = rendered_model(Box::leak(Box::new(junction_bpe())));
    let (text, _cap) = render_text(&model, &messages_req(), CTX)
        .expect("the text path's render does not encode, so it takes this request");
    encode_rendered(&model, &text)
        .expect_err("the junction tokenizer cannot encode a rendered prompt")
        .to_string()
}

/// The stream's next event under [`WAIT`]: a test that outlives it fails instead of hanging.
async fn next_event(stream: &mut GenStream) -> Option<GenEvent> {
    tokio::time::timeout(WAIT, stream.next())
        .await
        .expect("the test stayed inside its bound")
}

/// Read one stream to its `Error`, past the deltas of the pass that ran (as
/// `tests/basalt_c1a_render_text.rs` 447-457's `refusal_of` does).
async fn refusal(stream: &mut GenStream) -> EngineError {
    loop {
        match next_event(stream).await {
            Some(GenEvent::Error(error)) => return error,
            Some(GenEvent::Delta(_) | GenEvent::Counted { .. }) => {}
            Some(GenEvent::Done { .. }) => panic!("a failed encode ends the request, not a `Done`"),
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

/// Wait, bounded, until the recording holds `count` run lines.
async fn wait_for_runs(engine: &Served, count: usize) {
    for _ in 0..600 {
        if engine.runs().len() >= count {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("the engine never wrote {count} run line(s): {:?}", engine.runs());
}

/// (s2) A rendered prompt whose ids are still being encoded PARKS at its continuation: while the
/// encode is held no second-pass `GEN` reaches the engine and the stream has NOT ended - the park
/// is that one request's, and the loop went on. When the encode answers, the parked request is
/// resumed: the second pass runs on the encoded ids and the reply completes in ONE `Done`.
///
/// The encode is held by giving the runtime ONE blocking thread and taking it with a gate of this
/// test's own, so the session's `spawn_blocking` waits behind it and the release lets it run. That
/// is the simplest gate available: `RenderModel.tok` is a concrete `&'static Bpe` in lane A's file
/// (not this round's to widen), so there is no seam that makes the tokenizer itself block, and a
/// one-thread blocking pool needs no production hook at all.
#[test]
fn a_rendered_prompt_waits_for_its_ids_then_continues() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("a runtime with one blocking thread builds");
    runtime.block_on(async {
        let engine = Served::tee_rendered(
            "rendered-park",
            maker(""),
            &WORDS,
            Arc::new(rendered_model(Box::leak(Box::new(fake_bpe())))),
        );
        let _guard = engine.start(1).await;
        // The gate: it takes the runtime's ONE blocking thread and holds it until released.
        let (release, held) = std::sync::mpsc::channel::<()>();
        let running = Arc::new(AtomicBool::new(false));
        let seen = Arc::clone(&running);
        let gate = tokio::task::spawn_blocking(move || {
            seen.store(true, Ordering::SeqCst);
            let _ = held.recv();
        });
        // The request goes out only once the gate really holds the thread: before that the
        // encode could take it and finish while pass 1 still runs, and nothing would park.
        let mut waited = 0;
        while !running.load(Ordering::SeqCst) {
            tokio::time::sleep(Duration::from_millis(5)).await;
            waited += 1;
            assert!(waited < 600, "the gate never took the runtime's blocking thread");
        }
        let mut stream = engine.generate(messages_req(), 1).await;
        wait_for_runs(&engine, 1).await;
        // Pass 1 runs and its DONE parks the request on the empty cell. While the encode is held
        // the reply has NOT ended: a `Done`, an `Error` or a closed stream here is the park
        // answered as an end - which is what treating `Wait` as `End` does.
        let mut spoke = false;
        let ended = tokio::time::timeout(PARK_WAIT, async {
            loop {
                match stream.next().await {
                    Some(GenEvent::Done { .. } | GenEvent::Error(_)) | None => break,
                    Some(GenEvent::Delta(_)) => spoke = true,
                    Some(_) => {}
                }
            }
        })
        .await;
        assert!(
            ended.is_err(),
            "the stream ended while the prompt's ids were still being encoded"
        );
        assert!(spoke, "pass 1 never spoke, so its DONE could not have parked anything");
        assert_eq!(
            engine.runs().len(),
            1,
            "no second-pass GEN reaches the engine while the request is parked: {:?}",
            engine.runs()
        );
        // The encode runs: the cell is filled and the loop resumes the parked request. The second
        // run is waited for under a bound of its own, so a resume that never comes fails here
        // instead of hanging in `collect`.
        release.send(()).expect("the gate takes the release");
        gate.await.expect("the gate's blocking task answers");
        wait_for_runs(&engine, 2).await;
        let ended = collect(&mut stream).await;
        let runs = engine.runs();
        engine.unload().await;
        assert_eq!(
            runs.len(),
            2,
            "the resumed request runs its second pass on the encoded ids: {runs:?}"
        );
        assert_eq!(ended.dones, 1, "ONE `done` dict for the whole reply (S2379-2384)");
        assert_eq!(ended.finish, FinishReason::Stop, "pass 2 ends on the fake's end id");
        assert!(
            ended.content.contains("done."),
            "the reply completes after the resume: {:?}",
            ended.content
        );
    });
}

/// (s3) A rendered prompt its tokenizer cannot encode fails the CONTINUATION: the cell holds
/// `Err`, the sink's `pass_step` answers `Fail`, and the request ends on a 500 `server_error`
/// carrying the tokenizer's own text - with the first pass the only run the engine ever saw.
#[tokio::test]
async fn a_failed_encode_fails_the_rendered_request() {
    let engine = Served::tee_rendered(
        "rendered-fail",
        maker(""),
        &WORDS,
        Arc::new(rendered_model(Box::leak(Box::new(junction_bpe())))),
    );
    let _guard = engine.start(1).await;
    let why = encode_failure();
    let mut stream = engine.generate(messages_req(), 1).await;
    let error = refusal(&mut stream).await;
    let runs = engine.runs();
    engine.unload().await;
    let EngineError::Failed { status, kind, message } = error else {
        panic!("a rendered prompt its tokenizer cannot encode fails the request: {error:?}");
    };
    assert_eq!(status, Some(500), "the encode's failure is the engine's own 500");
    assert_eq!(kind, "server_error", "the failure is the server's, not the request's");
    assert_eq!(
        message, why,
        "the request carries the tokenizer's own text, not a message of our own"
    );
    assert_eq!(runs.len(), 1, "the continuation never reaches the engine: {runs:?}");
}
