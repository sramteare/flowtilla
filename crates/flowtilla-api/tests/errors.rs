//! Port of the HTTP refusals `serve/handler.py` answers with
//! (Basalt's `serve/`, tree basalt-card-choice): every variant of the
//! router's `Outcome` and of the engine's `EngineError` mapped to the status
//! and the body text the Python sends. One table row per variant.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::errors::{engine_status_and_body, msg_body, retry_after_secs, status_and_body};
use flowtilla_engine::outcome::{EngineError, ShortCard};
use flowtilla_router::api::{Outcome, RETRY_AFTER_S};

const HINT: &str = "; the next request restarts it";

/// One card whose free VRAM fell short of the parked state, with who holds it
/// (`Service._wake_vram_check`'s `short` entry and `vram.holders`).
fn short_card(gpu: u32, need_mib: u64, free_mib: u64, holders: &[&str]) -> ShortCard {
    ShortCard {
        card: gpu,
        need_mib,
        free_mib,
        holders: holders.iter().map(|h| (*h).to_string()).collect(),
    }
}

fn died(message: &str) -> Outcome {
    Outcome::EngineDied {
        message: message.to_string(),
    }
}

fn server_error(message: &str) -> String {
    format!("{{\"error\": {{\"type\": \"server_error\", \"message\": \"{message}\"}}}}")
}

fn model_busy(message: &str) -> String {
    format!("{{\"error\": {{\"type\": \"model_busy\", \"message\": \"{message}\"}}}}")
}

/// The tail a death's body ends with: the hint closing the message string, then
/// the two braces the body closes with.
fn died_tail() -> String {
    format!("{HINT}\"") + "}}"
}

struct Row {
    /// The variant's name, so a failure names its own row.
    name: &'static str,
    outcome: Outcome,
    status: u16,
    body: &'static str,
}

struct EngineRow {
    name: &'static str,
    error: EngineError,
    status: u16,
    body: &'static str,
}

fn router_rows() -> Vec<Row> {
    vec![
        Row {
            // Python: tests/test_router.py::OutsideCards::test_a_model_with_no_card_left_is_refused_at_once
            // (a `GpuBusy` before the answer starts: `handler.py:872-873` -> 503 server_error).
            name: "GpuBusy",
            outcome: Outcome::GpuBusy {
                message: "GPU control is held; POST /wake before loading a model".to_string(),
                engine_refused: false,
            },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"GPU control is held; POST /wake before loading a model\"}}",
        },
        Row {
            // Python: `serve/handler.py:845-846` catches `RamShort` BEFORE
            // `GpuBusy` and answers `_starting` (`handler.py:430-431`): 503
            // `server_error` with `Retry-After` (rule R4.10, `RETRY_AFTER_S`).
            // The text is F2's `load_failure` output, which names the model twice:
            // `"<m> did not load: <m> needs ..."`.
            //
            // The row's text changed with rule R4.10: `Outcome::RamShort` used to
            // carry only the figures and F2 turned it into an `EngineDied`, so
            // this row pinned a body no route ever answered. It now pins the
            // refusal's own type and the Python's text.
            name: "RamShort",
            outcome: Outcome::RamShort {
                model: "B".to_string(),
                need_mib: 12300,
                available_mib: 9000,
                floor_mib: 2048,
                wrapped: Some(
                    "B did not load: B needs 12300 MiB of RAM, 9000 MiB available (floor 2048 MiB): not loaded"
                        .to_string(),
                ),
            },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"B did not load: B needs 12300 MiB of RAM, 9000 MiB available (floor 2048 MiB): not loaded\"}}",
        },
        Row {
            // Python: tests/test_router.py::FailedLoad::test_waiting_clients_get_the_error_and_the_server_stays_up
            // (`ModelUnavailable`, `handler.py:872-873` -> 503 server_error).
            name: "ModelUnavailable",
            outcome: Outcome::ModelUnavailable {
                message: "B did not start: not enough device memory".to_string(),
            },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"B did not start: not enough device memory\"}}",
        },
        Row {
            // Python: tests/test_lifecycle.py::Lifecycle::test_an_engine_that_died_on_load_is_reported_as_such
            // (`EngineDied`, `handler.py:874-875` -> 503 with `_died`'s restart hint, L449-451).
            name: "EngineDied",
            outcome: died("the engine ended while it started"),
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"the engine ended while it started; the next request restarts it\"}}",
        },
        Row {
            // Python: tests/test_router.py::FailedLoad::test_a_start_that_cannot_end_the_old_engine_keeps_it_current
            // (`EngineStuck`, `handler.py:876-877` -> 503 server_error, no restart hint).
            name: "EngineStuck",
            outcome: Outcome::EngineStuck {
                message: "the engine is still releasing GPU/RAM; retry unloading after it exits".to_string(),
            },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"the engine is still releasing GPU/RAM; retry unloading after it exits\"}}",
        },
        Row {
            // Python: tests/test_lifecycle.py::Lifecycle::test_busy_auth_and_foreign_origin_cannot_unload
            // (a busy `/v1/unload` refuses: `ModelBusy` -> `handler.py:868-869` 409 `model_busy`).
            name: "ModelBusy",
            outcome: Outcome::ModelBusy {
                message: "a request is running or queued".to_string(),
            },
            status: 409,
            body: "{\"error\": {\"type\": \"model_busy\", \"message\": \
                   \"a request is running or queued\"}}",
        },
    ]
}

#[allow(clippy::too_many_lines)] // one row per EngineError variant: the table grows with the enum
fn engine_rows() -> Vec<EngineRow> {
    vec![
        EngineRow {
            // Python: tests/test_lifecycle.py::Lifecycle::test_a_missing_engine_binary_is_a_503_with_the_reason
            // (`EngineStartError` is an `EngineDied` subclass -> `handler.py:874` 503 with the hint).
            name: "Start",
            error: EngineError::Start("the engine could not be started: no such file".to_string()),
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"the engine could not be started: no such file; the next request restarts it\"}}",
        },
        EngineRow {
            // Python: tests/test_lifecycle.py::Lifecycle::test_an_engine_that_died_on_load_is_reported_as_such
            // (`EngineDied` -> 503 with `_died`'s restart hint).
            name: "Died",
            error: EngineError::Died {
                note: "the engine was killed by SIGKILL".to_string(),
            },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"the engine was killed by SIGKILL; the next request restarts it\"}}",
        },
        EngineRow {
            // Python: adapted: `EngineStuck` -> `handler.py:876-877` 503 (its text is the one
            // `serve/tests/test_router.py` asserts with `assertIn("still releasing", ...)`).
            name: "Stuck",
            error: EngineError::Stuck { pid: 4321 },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"the engine (pid 4321) is still releasing GPU/RAM; retry unloading after it exits\"}}",
        },
        EngineRow {
            // Python: tests/test_sleep.py::IdleSleep::test_a_wake_into_a_card_someone_else_filled_names_the_holder_and_leaves_it_asleep
            // (503, and the body names the holder and `GPU 0 needs 30000 MiB and has 1000 MiB
            // free`); `serve/service.py:798-800` raises the refusal as `GpuBusy` with "the model
            // cannot wake: " in front of the reason `Service._wake_vram_check` built
            // (`serve/service.py:814-832`), which is the engine's own `Display` text.
            name: "WakeBlocked",
            error: EngineError::WakeBlocked {
                short: vec![short_card(0, 30000, 1000, &["pid 7 (some-program) 25.0 GiB on GPU 0"])],
            },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"the model cannot wake: GPU 0 needs 30000 MiB and has 1000 MiB free; \
                   held by pid 7 (some-program) 25.0 GiB on GPU 0 \
                   - the model stays asleep until that is free\"}}",
        },
        EngineRow {
            // Python: adapted: the same refusal of `service.py:814-832` when two cards are short:
            // every short card is named, and one `held by` clause names every holder.
            name: "WakeBlocked (two short cards)",
            error: EngineError::WakeBlocked {
                short: vec![
                    short_card(0, 30000, 1000, &["pid 7 (some-program) 25.0 GiB on GPU 0"]),
                    short_card(1, 20000, 500, &["pid 9 (seedvr2) 24.0 GiB on GPU 1"]),
                ],
            },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"the model cannot wake: GPU 0 needs 30000 MiB and has 1000 MiB free; \
                   GPU 1 needs 20000 MiB and has 500 MiB free; \
                   held by pid 7 (some-program) 25.0 GiB on GPU 0, pid 9 (seedvr2) 24.0 GiB on GPU 1 \
                   - the model stays asleep until that is free\"}}",
        },
        EngineRow {
            // Python: adapted: tests/test_sleep_control.py::SleepControl::test_ram_unsupported_and_dead_engine_are_not_success
            // (`can_sleep` false -> the POST answers `(501, {"status": "unsupported"})`,
            // `handler.py:663-667`; the body names no error object).
            name: "Unsupported",
            error: EngineError::Unsupported("sleep"),
            status: 501,
            body: "{\"status\": \"unsupported\"}",
        },
        EngineRow {
            // Python: adapted: the engine's busy refusal is a `GpuBusy` on the wire
            // (`serve/errors.py::GpuBusy`, retried by `serve/router.py::_park`) -> 503 server_error.
            name: "Busy",
            error: EngineError::Busy,
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the engine is busy\"}}",
        },
        EngineRow {
            // new: `TimeoutExpired` has no single Python twin: the engine's own timeout ends the
            // engine (`EngineSilent`, a `EngineDied` subclass -> 503 with the hint,
            // `engine/process.py:2158-2162`), so a timed-out operation answers the same way.
            name: "TimedOut",
            error: EngineError::TimedOut {
                op: "start",
                after_s: 300,
            },
            status: 503,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \
                   \"the engine did not finish start within 300 s; the next request restarts it\"}}",
        },
        EngineRow {
            // new (LB3): a live engine refused THIS request with a 4xx -> that
            // status and the child's own error type/message, with no restart hint.
            name: "Failed (400 invalid_request_error)",
            error: EngineError::Failed {
                status: Some(400),
                kind: "invalid_request_error".to_string(),
                message: "bad".to_string(),
            },
            status: 400,
            body: "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"bad\"}}",
        },
        EngineRow {
            // v0.10.0 `request_err`'s ContextOverflow: a coded context refusal
            // is the request's fault - 400 `invalid_request_error` with its
            // text, no restart hint (the engine is alive).
            name: "ContextOverflow",
            error: EngineError::ContextOverflow {
                prompt: 5200,
                context: 4096,
                max_new: None,
                message: "request exceeds the context window: prompt (5200 tokens) leaves no room to answer in the context (4096); requests are never truncated".to_string(),
            },
            status: 400,
            body: "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \
                   \"request exceeds the context window: prompt (5200 tokens) leaves no room to answer in the context (4096); requests are never truncated\"}}",
        },
        EngineRow {
            // new (LB3): a 5xx from the still-alive engine -> 503 `server_error`
            // (neither the 5xx nor the child's own type pass through), no hint.
            name: "Failed (500)",
            error: EngineError::Failed {
                status: Some(500),
                kind: "upstream_error".to_string(),
                message: "boom".to_string(),
            },
            // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
            status: 500,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \"boom\"}}",
        },
        EngineRow {
            // new (LB3): a malformed/cut-short stream answers with no HTTP
            // status at all -> 503 `server_error`, no hint.
            name: "Failed (no status)",
            error: EngineError::Failed {
                status: None,
                kind: "server_error".to_string(),
                message: "the stream ended mid-answer".to_string(),
            },
            // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
            status: 500,
            body: "{\"error\": {\"type\": \"server_error\", \"message\": \"the stream ended mid-answer\"}}",
        },
    ]
}

/// Python: the table above, one row per `Outcome` variant
/// (`handler.py:868-877`, `docs/design.md:382-384`).
#[test]
fn every_router_outcome_has_its_status_and_body() {
    for row in router_rows() {
        let (status, body) = status_and_body(&row.outcome);
        assert_eq!(status, row.status, "{}: status", row.name);
        assert_eq!(body, row.body, "{}: body", row.name);
    }
}

/// Python: the table above, one row per `EngineError` variant
/// (`handler.py:638-667,868-877`).
#[test]
fn every_engine_error_has_its_status_and_body() {
    for row in engine_rows() {
        let (status, body) = engine_status_and_body(&row.error);
        assert_eq!(status, row.status, "{}: status", row.name);
        assert_eq!(body, row.body, "{}: body", row.name);
    }
}

/// Python: `handler.py:430-431` `_starting` - a `RamShort` is answered with
/// `Retry-After` (`serve/startup.py:16`), and every request path catches it before
/// `GpuBusy` for that (L645-646, L845-846, L878-879, L1070-1071). The plain
/// `GpuBusy` of `_nowhere` (rule R1.10) and every other 503 are answered bare
/// (`handler.py:847-853`). Rule R4.10, `docs/design.md:209` (#7).
#[test]
fn only_a_ram_refusal_asks_for_a_retry() {
    for row in router_rows() {
        let expected = if row.name == "RamShort" {
            Some(RETRY_AFTER_S)
        } else {
            None
        };
        assert_eq!(retry_after_secs(&row.outcome), expected, "{}: Retry-After", row.name);
    }
}

/// new: `handler.py:449-451` `_died` - only an error the engine died of gets the
/// restart hint; a stuck engine and a busy one keep their own text.
#[test]
fn only_a_death_promises_a_restart() {
    let (_, body) = status_and_body(&died("it ended"));
    assert!(body.ends_with(&died_tail()), "{body}");
    for error in [
        EngineError::Start("no such file".to_string()),
        EngineError::Died {
            note: "SIGKILL".to_string(),
        },
        EngineError::TimedOut {
            op: "wake",
            after_s: 60,
        },
    ] {
        let (_, body) = engine_status_and_body(&error);
        assert!(body.ends_with(&died_tail()), "{error:?}: {body}");
    }
    for error in [
        EngineError::Stuck { pid: 7 },
        EngineError::Busy,
        EngineError::WakeBlocked {
            short: vec![short_card(1, 10, 1, &[])],
        },
        // new (LB3): a refused request on a live engine is not a death either.
        EngineError::Failed {
            status: Some(500),
            kind: "upstream_error".to_string(),
            message: "boom".to_string(),
        },
    ] {
        let (_, body) = engine_status_and_body(&error);
        assert!(!body.contains("restarts it"), "{error:?}: {body}");
    }
    // Python: `service.py:829-830` adds the `held by` clause only when it read a
    // holder, so a refusal that names none says nothing about who holds the card.
    let (_, body) = engine_status_and_body(&EngineError::WakeBlocked {
        short: vec![short_card(1, 10, 1, &[])],
    });
    assert_eq!(
        body,
        "{\"error\": {\"type\": \"server_error\", \"message\": \
         \"the model cannot wake: GPU 1 needs 10 MiB and has 1 MiB free \
         - the model stays asleep until that is free\"}}"
    );
    let (_, body) = status_and_body(&Outcome::EngineStuck {
        message: "cannot be ended".to_string(),
    });
    assert!(!body.contains("restarts it"), "{body}");
}

/// new: the two busy refusals are different families: the router's `ModelBusy`
/// is the Python's 409 `model_busy`, the engine's busy answer is a 503.
#[test]
fn a_model_busy_is_409_and_an_engine_busy_is_503() {
    let (status, body) = status_and_body(&Outcome::ModelBusy {
        message: "a request is running or queued".to_string(),
    });
    assert_eq!(status, 409);
    assert_eq!(body, model_busy("a request is running or queued"));
    let (status, body) = engine_status_and_body(&EngineError::Busy);
    assert_eq!(status, 503);
    assert_eq!(body, server_error("the engine is busy"));
}

/// Python: tests/test_sleep_control.py::SleepControl::test_ram_unsupported_and_dead_engine_are_not_success
/// - the unsupported control answers `{"status": "unsupported"}`, not an error body.
#[test]
fn an_unsupported_control_answers_a_status_object() {
    assert_eq!(
        engine_status_and_body(&EngineError::Unsupported("sleep")),
        (501, "{\"status\": \"unsupported\"}".to_string())
    );
}

/// new: `handler.py:439` sends `json.dumps(obj, ensure_ascii=False)`: one space
/// after every `:` and `,`, and the JSON escapes as Python's does.
#[test]
fn the_body_is_the_python_s_json_text() {
    let (status, body) = status_and_body(&died("he said \"no\" \\ (x), y\nand 日本語"));
    assert_eq!(status, 503);
    assert_eq!(
        body,
        "{\"error\": {\"type\": \"server_error\", \"message\": \
         \"he said \\\"no\\\" \\\\ (x), y\\nand 日本語; the next request restarts it\"}}"
    );
    // Python: `\b` and `\f` are their own escapes and the other control
    // characters go as `\u00XX`.
    let (_, body) = status_and_body(&Outcome::GpuBusy {
        message: "a\u{d}b\u{c}c\u{8}d\u{1}e\u{1f}".to_string(),
        engine_refused: false,
    });
    assert_eq!(
        body,
        "{\"error\": {\"type\": \"server_error\", \"message\": \
         \"a\\rb\\fc\\bd\\u0001e\\u001f\"}}"
    );
}

/// new (LB3): a request the live engine refused keeps its own 4xx and error
/// type; a 5xx or a status-less (malformed/cut-short) failure becomes a 503
/// `server_error` - the child's 5xx and type do not pass through - and none of
/// them carry the restart hint, because the engine is alive.
#[test]
fn a_failed_request_keeps_its_4xx_and_never_a_restart_hint() {
    let (status, body) = engine_status_and_body(&EngineError::Failed {
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message: "bad".to_string(),
    });
    assert_eq!(status, 400);
    assert_eq!(
        body,
        "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"bad\"}}"
    );
    assert!(!body.contains("restarts it"), "{body}");

    let (status, body) = engine_status_and_body(&EngineError::Failed {
        status: Some(500),
        kind: "upstream_error".to_string(),
        message: "boom".to_string(),
    });
    // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
    assert_eq!(status, 500);
    assert_eq!(body, server_error("boom"));
    assert!(!body.contains("restarts it"), "{body}");

    let (status, body) = engine_status_and_body(&EngineError::Failed {
        status: None,
        kind: "server_error".to_string(),
        message: "the stream ended mid-answer".to_string(),
    });
    // basalt @ 0db0a4faa serve/handler.py 852-856: 500 `server_error`.
    assert_eq!(status, 500);
    assert_eq!(body, server_error("the stream ended mid-answer"));
    assert!(!body.contains("restarts it"), "{body}");
}

/// Python: the other error body of the request paths is the bare
/// `{"error": {"message": ...}}` with no type - `handler.py:612` (the 404
/// `not found`), `handler.py:678` and the `model not found` 404s - written by
/// `_json` (`handler.py:434-444`, `json.dumps(obj, ensure_ascii=False)`).
/// `msg_body` is that writer's text byte for byte, so a client reads the same
/// bytes from either server, including what a message the client wrote must be
/// escaped out of.
#[test]
fn the_bare_message_body_is_the_python_s() {
    assert_eq!(msg_body("not found"), "{\"error\": {\"message\": \"not found\"}}");
    assert_eq!(
        msg_body("model not found"),
        "{\"error\": {\"message\": \"model not found\"}}"
    );
    // The escaping is the same writer `err_body` uses (the `handler.py:439`
    // `json.dumps`), only without the `"type"` key.
    assert_eq!(
        msg_body("he said \"no\" \\ (x), y\nand 日本語"),
        "{\"error\": {\"message\": \"he said \\\"no\\\" \\\\ (x), y\\nand 日本語\"}}"
    );
    assert_eq!(
        msg_body("a\u{d}b\u{c}c\u{8}d\u{1}e\u{1f}"),
        "{\"error\": {\"message\": \"a\\rb\\fc\\bd\\u0001e\\u001f\"}}"
    );
}
