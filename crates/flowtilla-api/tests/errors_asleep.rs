//! Hook run la4-hk: `EngineError::Asleep` is the alive refusal the API answers
//! like the Python's `GpuBusy`: a 503 `server_error` whose message is exactly
//! the `Display` text - no pid, no path, nothing from the engine.
//!
//! Python: `basalt @ 0db0a4faa, serve/service.py` L489-490 - the service holds
//! the request in its FIFO and wakes the engine first, so the refusal is never
//! a client failure and never carries a restart promise (that is a death).

use flowtilla_api::errors::engine_status_and_body;
use flowtilla_engine::outcome::EngineError;

/// The Python's `server_error` body (`serve/handler.py:872-873`), the same
/// shape `tests/errors.rs` pins for the other 503 refusals.
fn server_error(message: &str) -> String {
    format!("{{\"error\": {{\"type\": \"server_error\", \"message\": \"{message}\"}}}}")
}

/// `Asleep` maps with the `Busy` arm's shape: 503 `server_error`, the body's
/// message exactly the `Display` text (`the engine is asleep: wake it, then
/// retry`), no `Retry-After` invented and no death hint: the engine is alive.
#[test]
fn asleep_is_a_503_whose_message_is_the_display_text() {
    let error = EngineError::Asleep;
    let (status, body) = engine_status_and_body(&error);
    assert_eq!(status, 503);
    assert_eq!(body, server_error("the engine is asleep: wake it, then retry"));
    assert_eq!(
        body,
        server_error(&error.to_string()),
        "the message is the Display text"
    );
    assert!(!body.contains("restarts it"), "not a death, so no restart hint: {body}");
    assert!(!body.contains("pid"), "no pid from the engine: {body}");
    assert!(!body.contains('/'), "no path from the engine: {body}");
}
