//! `LB3b`: a failure of the **live** engine is the server's fault, not the
//! client's and not a "retry later".
//!
//! Python: `serve/handler.py:852-856` (basalt @ 0db0a4faa) catches `EngineError`
//! (the class a live engine fails a request with: `serve/engine/errors.py:57`
//! `class EngineError(ValueError)`, a SIBLING of the death/busy classes -
//! `EngineDied` 24, `EngineStuck` 66, `GpuBusy` 74 are `RuntimeError`s, so the
//! 503 arms below it never see it) and answers **500** with
//! `{"error": {"type": "server_error", "message": str(e)}}` (`856`); on
//! `/v1/responses` it answers `responses_error_body(str(e), "server_error",
//! code="server_error")`, also 500 (`853-854`, and the collected path
//! `1184-1185`). The 503s stay where Python gives them: `ServerStarting` and
//! `RamShort` answer `_starting` (`870-873`, `431-432`: 503 with `Retry-After`),
//! `GpuBusy`/`EngineStarting`/`ModelUnavailable` 503 bare (`874-875`),
//! `EngineDied` 503 with `_died`'s restart hint (`876-877`), `EngineStuck` 503
//! bare (`878-879`).
//!
//! Since lane A's IR-1/2/9 a Basalt DONE `"error"`/`"room"` ends the stream as
//! `EngineError::Failed { status: None, kind: "engine_error", .. }` carrying
//! Python's message, so it must answer 500 `server_error` here.
//!
//! The child's own HTTP 503 is its starting/busy signal: Python answers the
//! equivalents (`EngineStarting`, `GpuBusy`, `ModelUnavailable`) with a bare
//! 503 `server_error` and NO `Retry-After` (`handler.py:874-875` - that header
//! is `_starting`'s, `870-873`), so `Failed { status: Some(503), .. }` answers
//! 503 `server_error` with its message unchanged and no restart hint, while no
//! status and every other 5xx (500, 502, 504) answer 500. An `SGLang` 503 can
//! also mean a wedged engine - the LB4 note.
//!
//! The routes all read the one table: `routes::turn::engine_error` renders
//! `flowtilla_api::errors::engine_error_data` and each format writes its own
//! body from its three fields - `routes/chat.rs:232` and `routes/util.rs:397`
//! both render `err_body`, the `handler.py:856` body. `/v1/responses` and
//! `/v1/messages` are not mounted in `flowtilla-server` yet (their paths only
//! ride `routes/mod.rs`'s `POST_ONLY_PATHS`), so their families are tested
//! through the same table and the Responses body builder the route will call,
//! `flowtilla_api::responses::request::error_body` (Python `serve/api/
//! responses.py:47-48`).

use flowtilla_api::errors::{engine_error_data, engine_status_and_body, err_body};
use flowtilla_api::responses::request::error_body as responses_error_body;
use flowtilla_engine::outcome::EngineError;

/// The three `ErrorData` fields as one comparable tuple.
fn data_of(error: &EngineError) -> Option<(u16, String, String)> {
    engine_error_data(error).map(|d| (d.status, d.kind, d.message))
}

/// A live engine's refusal of *this* request.
fn failed(status: Option<u16>, kind: &str, message: &str) -> EngineError {
    EngineError::Failed {
        status,
        kind: kind.to_string(),
        message: message.to_string(),
    }
}

/// Chat and completions: a `Failed` with no status (the IR-1/2/9 Basalt DONE
/// `"error"`/`"room"`, a malformed or cut-short stream) and a `Failed` with
/// the child's own 5xx other than its starting 503 (500, 502, 504) are both a
/// server-side failure of an engine that is still alive -> 500 `server_error`
/// with the message unchanged, no restart hint (Python: `handler.py:852-856`).
#[test]
fn chat_and_completions_answer_a_failed_live_engine_with_500() {
    for (status, message) in [
        (None, "the engine answered an error event: room"),
        (Some(500u16), "the engine said internal error"),
        (Some(502u16), "the engine said bad gateway"),
        (Some(504u16), "the engine said gateway timeout"),
    ] {
        let error = failed(status, "engine_error", message);
        assert_eq!(
            data_of(&error),
            Some((500, "server_error".to_string(), message.to_string())),
            "Failed status={status:?}"
        );
        let (answered, body) = engine_status_and_body(&error);
        assert_eq!(answered, 500, "Failed status={status:?}");
        // The two formats' `error_body` (`routes/chat.rs:232`,
        // `routes/util.rs:397`) is exactly this `err_body`.
        assert_eq!(body, err_body("server_error", message));
        assert!(!body.contains("restarts it"), "{body}");
    }
}

/// Chat and completions: the 4xx pass-through stays (`handler.py:852` is
/// reached only by Python's `EngineError`, and a 4xx refusal keeps the child's
/// own status, type and message - the arm that LB3 added).
#[test]
fn a_failed_request_keeps_its_4xx_pass_through() {
    let error = failed(Some(400), "invalid_request_error", "bad");
    let (status, body) = engine_status_and_body(&error);
    assert_eq!(status, 400);
    assert_eq!(body, err_body("invalid_request_error", "bad"));
}

/// The child engine's own HTTP 503 (llama.cpp/SGLang "loading", overloaded)
/// is its starting/busy signal: Python's equivalents `EngineStarting`,
/// `GpuBusy`, `ModelUnavailable` answer a bare 503 `server_error` with NO
/// `Retry-After` (`handler.py:874-875` - `Retry-After` is `_starting`'s, for
/// `ServerStarting`/`RamShort`, `870-873`), so `Failed { status: Some(503),
/// .. }` answers 503 `server_error` with the message unchanged and no restart
/// hint. LB4 note: an `SGLang` 503 can also mean the engine is wedged.
#[test]
fn a_child_503_is_its_starting_busy_signal_and_stays_503() {
    let message = "model is loading, try again later";
    let error = failed(Some(503), "engine_error", message);
    assert_eq!(
        data_of(&error),
        Some((503, "server_error".to_string(), message.to_string())),
        "Failed status=Some(503)"
    );
    let (answered, body) = engine_status_and_body(&error);
    assert_eq!(answered, 503);
    assert_eq!(body, err_body("server_error", message));
    assert!(!body.contains("restarts it"), "{body}");
}

/// The death/starting/busy families are untouched: 503, with the restart hint
/// on the deaths (`handler.py:876-877`) and without it on the busy ones
/// (`874-875`).
#[test]
fn the_death_and_busy_variants_stay_503() {
    let died = EngineError::Died {
        note: "the engine died".to_string(),
    };
    let (status, body) = engine_status_and_body(&died);
    assert_eq!(status, 503);
    // `handler.py:876-877` + `_died` (`handler.py:449-451`): the hint is part
    // of the message, and the body is the `handler.py:856` shape around it.
    assert_eq!(
        body,
        err_body("server_error", "the engine died; the next request restarts it")
    );

    let timed_out = EngineError::TimedOut {
        op: "generate",
        after_s: 300,
    };
    let (status, _) = engine_status_and_body(&timed_out);
    assert_eq!(status, 503);

    let (status, body) = engine_status_and_body(&EngineError::Busy);
    assert_eq!(status, 503);
    assert!(!body.contains("restarts it"), "{body}");
}

/// Responses: the same `Failed` gives 500, and the body the route will render
/// from the table's three fields - `responses_error_body(str(e),
/// "server_error", code="server_error")` (`handler.py:853-854`, `1184-1185`;
/// Python's builder is `serve/api/responses.py:47-48`, Rust's
/// `responses::request::error_body`) - carries `type: "server_error"` AND
/// `code: "server_error"` with a `null` param and the message unchanged.
#[test]
fn responses_answer_a_failed_live_engine_500_with_the_server_error_code() {
    let error = failed(None, "engine_error", "the engine answered an error event: room");
    let body = engine_error_data(&error).map(|d| {
        assert_eq!(d.status, 500);
        assert_eq!(d.kind, "server_error");
        responses_error_body(&d.message, &d.kind, None, Some(d.kind.as_str()))
    });
    assert_eq!(
        body.as_deref(),
        Some(
            "{\"error\": {\"message\": \"the engine answered an error event: room\", \
             \"type\": \"server_error\", \"param\": null, \"code\": \"server_error\"}}"
        )
    );
}

/// Anthropic `/v1/messages`: the route is not mounted in `flowtilla-server`
/// yet, and Python has no messages-specific arm - `_anthropic` is dispatched
/// inside `do_POST`'s try (`handler.py:833-834`), so a live engine's
/// `EngineError` reaches `852` and its non-responses branch `856`: 500
/// `{"error": {"type": "server_error", "message": str(e)}}` (OpenAI-shaped
/// even on the messages path; only the mid-stream `1633` differs). `errors.rs`
/// decides the status for every route through `engine_error_data`, so the
/// table's 500 `server_error` is what a mounted `/v1/messages` will answer -
/// and until then this is the check that arm holds.
#[test]
fn the_one_table_the_messages_route_will_read_answers_500_server_error() {
    assert_eq!(
        data_of(&failed(Some(502), "engine_error", "engine is choking")),
        Some((500, "server_error".to_string(), "engine is choking".to_string()))
    );
}
