//! The card routes: `GET /v1/cards` (the rule R2.9 rows) and `POST /v1/cards`
//! (the R2.2 booking, the R2.5 answer table).
//!
//! Python: `serve/router.py` 88-99 and 845-921, `serve/handler.py` 723-795.

use axum::extract::{Request, State};
use axum::http::StatusCode;
use axum::response::Response;
use flowtilla_router::api::{Reply, ReserveAnswer, Views};

use super::body::{
    await_reply, card_numbers, confused_reply, err_body, json_control_body, json_response, outcome_response,
    router_error_response, CONTROL_BODY_MAX,
};
use super::gates::post_gates;
use super::Shared;

/// R2.2 step 2's message (Python `serve/router.py` 964; the core guards it
/// too - `holds::booking::BAD_HOLDER`).
const BAD_HOLDER: &str = "\"holder\": the name of the work that takes the cards";
/// R2.2 step 3's message (`serve/router.py` 969).
const BAD_PID: &str = "\"pid\": the holder's process, a positive whole number";
/// R2.2 step 1's message (`serve/router.py` 961).
const ONE_OF: &str = "\"reserve\" or \"release\": one list of cards, not both and not neither";
/// ... of the card reserve (`serve/handler.py` 84).
const CARDS_WHAT: &str = "the cards can be reserved";

/// GET /v1/cards: the card view. Python: `serve/handler.py` 604-606
///
/// `router.card_state()`; the rows rule R2.9 shapes, `views::card_rows`
/// builds.
pub(crate) async fn cards_get(State(shared): State<Shared>, req: Request) -> Response {
    if let Some(deny) = super::gates::check_auth(&shared, req.headers()) {
        return deny;
    }
    cards_state(&shared).await
}

async fn placed_cards_state(shared: &Shared, rows: &[String]) -> Response {
    let reply = match shared.handle.views(Views::Telemetry) {
        Ok(waiter) => match await_reply(shared, waiter).await {
            Ok(reply) => reply,
            Err(answer) => return answer,
        },
        Err(err) => return router_error_response(err),
    };
    let Reply::Telemetry(telemetry) = reply else {
        return confused_reply("telemetry view", &reply);
    };
    let places = telemetry
        .places
        .iter()
        .map(|place| {
            format!(
                "{{\"holder\": {}, \"cards\": {}, \"waited_s\": {}, \"wait_left_s\": {}}}",
                super::body::q(&place.holder),
                place.cards,
                place.waited_s,
                place.wait_left_s
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let place_errors = format!(
        "{{{}}}",
        telemetry
            .place_errors
            .iter()
            .map(|(holder, reason)| format!("{}: {}", super::body::q(holder), super::body::q(reason)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    json_response(
        StatusCode::OK,
        &format!(
            "{{\"cards\": [{}], \"places\": [{}], \"place_errors\": {}}}",
            rows.join(", "),
            places,
            place_errors
        ),
    )
}

/// The `card_state()` answer: `{"cards": [...]}` with each R2.9 row, in the
/// rule's key order.
async fn cards_state(shared: &Shared) -> Response {
    let waiter = match shared.handle.views(Views::Cards) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    match reply {
        Reply::Cards(rows) => {
            let rows: Vec<String> = rows
                .iter()
                .map(|row| {
                    let over_budget = if shared.cfg.card_share {
                        format!(
                            ", \"over_budget\": [{}], \"usage\": [{}]",
                            row.over_budget
                                .iter()
                                .map(|m| super::body::q(m))
                                .collect::<Vec<_>>()
                                .join(", "),
                            row.usage
                                .iter()
                                .map(|u| {
                                    format!(
                                        "{{\"model\": {}, \"budget_mib\": {}, \"used_mib\": {}}}",
                                        super::body::q(&u.model),
                                        u.budget_mib
                                            .map_or("null".to_string(), |m| m.to_string()),
                                        u.used_mib
                                            .map_or("null".to_string(), |m| m.to_string())
                                    )
                                })
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    } else {
                        String::new()
                    };
                    format!(
                        "{{\"card\": {}, \"free_mib\": {}, \"reserved_by\": {}, \"residents\": [{}], \"last_error\": {}{}}}",
                        row.card,
                        row.free_mib.map_or("null".to_string(), |m| m.to_string()),
                        row.reserved_by.as_deref().map_or("null".to_string(), super::body::q),
                        row.residents
                            .iter()
                            .map(|m| super::body::q(m))
                            .collect::<Vec<_>>()
                            .join(", "),
                        row.last_error.as_deref().map_or("null".to_string(), super::body::q),
                        over_budget,
                    )
                })
                .collect();
            if shared.cfg.placed_holds {
                return placed_cards_state(shared, &rows).await;
            }
            json_response(StatusCode::OK, &format!("{{\"cards\": [{}]}}", rows.join(", ")))
        }
        Reply::Granted { .. }
        | Reply::Failed { .. }
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Vram { .. }
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Telemetry(_)
        | Reply::Stopped
        | Reply::Error { .. } => confused_reply("card view", &reply),
    }
}

/// POST /v1/cards: reserve or release (rules R2.2, R2.5, R2.6).
///
/// Python: `serve/handler.py` 764-794 and `serve/router.py` 843-921. The
/// body checks are R2.2 steps 1-4, the HTTP's (rule and `holds/booking.rs`);
/// the rest is the core's answer, mapped by the R2.5 HTTP table.
pub(crate) async fn cards_post(State(shared): State<Shared>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    if let Err(deny) = post_gates(&shared, "/v1/cards", CARDS_WHAT, &parts.headers) {
        return deny;
    }
    let req = Request::from_parts(parts, body);
    let fields = match json_control_body(req).await {
        Ok(fields) => fields,
        Err(deny) => return deny,
    };
    // A JSON `null` value for either key reads as absent, as the Python's
    // `req.get(...)` yields `None` when the key's value is null
    // (`serve/router.py` 959-961): `{"reserve": null, "release": [1]}` is a
    // release, not "both".
    let reserve = fields.get("reserve").filter(|value| !value.is_null());
    let place = fields.get("place").filter(|value| !value.is_null());
    let release = fields.get("release").filter(|value| !value.is_null());
    if reserve.is_some() && place.is_some() {
        return json_response(
            StatusCode::BAD_REQUEST,
            &err_body("invalid_request_error", "give reserve or place, not both"),
        );
    }
    let reserves = reserve.is_some() || place.is_some();
    if reserves == release.is_some() {
        return json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", ONE_OF));
    }
    if let Some(value) = reserve {
        return reserve_cards(&shared, value, &fields).await;
    }
    if let Some(value) = place {
        return place_cards(&shared, value, &fields).await;
    }
    // The release: `serve/router.py` 1036-1050 reads an optional `holder` -
    // a named release frees only that holder's holds, and a named card held
    // by another holder is the 409 naming them, with the top-level
    // `reserved_by` the handler adds (`serve/handler.py` 771-776). A holder
    // that is not a name is the 400 of R2.2 step 2's message (the review's
    // item 4: the route read no holder at all, so a named release freed
    // another holder's card and every non-name holder freed any hold).
    let value = release.unwrap_or(&serde_json::Value::Null);
    let cards = match card_numbers("release", value, shared.cfg.card_count) {
        Ok(cards) => cards,
        Err(deny) => return deny,
    };
    let holder = match fields.get("holder") {
        None => None,
        Some(serde_json::Value::String(name)) if !name.trim().is_empty() => Some(name.trim().to_string()),
        Some(_) => return json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", BAD_HOLDER)),
    };
    let waiter = match shared.handle.release(cards, holder) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(&shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    match reply {
        Reply::Released {
            held_by: Some(other), ..
        } => json_response(
            StatusCode::CONFLICT,
            &format!(
                "{{\"error\": {{\"type\": \"server_error\", \"message\": {}}}, \"reserved_by\": {}}}",
                super::body::q(&format!("those cards are held by {other}")),
                super::body::q(&other)
            ),
        ),
        Reply::Released { held_by: None, .. } => {
            with_cards(&shared, StatusCode::OK, &serde_json::json!({"status": "ok"})).await
        }
        Reply::Error { error } | Reply::Failed { error, .. } => outcome_response(&error),
        Reply::Granted { .. }
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Reserved { .. }
        | Reply::Slept { .. }
        | Reply::Vram { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Telemetry(_)
        | Reply::Stopped => confused_reply("card release", &reply),
    }
}

fn reservation_holder_pid(
    fields: &serde_json::Map<String, serde_json::Value>,
) -> Result<(String, Option<u32>), Response> {
    let holder = match fields.get("holder") {
        Some(serde_json::Value::String(name)) if !name.trim().is_empty() => name.trim().to_string(),
        _ => {
            return Err(json_response(
                StatusCode::BAD_REQUEST,
                &err_body("invalid_request_error", BAD_HOLDER),
            ));
        }
    };
    let pid = match fields.get("pid") {
        None => None,
        Some(serde_json::Value::Number(n)) => match n.as_i64() {
            Some(v) if v > 0 => match u32::try_from(v) {
                Ok(pid) => Some(pid),
                Err(_) => {
                    return Err(json_response(
                        StatusCode::BAD_REQUEST,
                        &err_body("invalid_request_error", BAD_PID),
                    ));
                }
            },
            _ => {
                return Err(json_response(
                    StatusCode::BAD_REQUEST,
                    &err_body("invalid_request_error", BAD_PID),
                ));
            }
        },
        Some(_) => {
            return Err(json_response(
                StatusCode::BAD_REQUEST,
                &err_body("invalid_request_error", BAD_PID),
            ));
        }
    };
    Ok((holder, pid))
}

/// The reserve half of `POST /v1/cards`: the R2.2 steps 1-4 that are the
/// HTTP's, then the core's booking and the R2.5 HTTP table.
async fn reserve_cards(
    shared: &Shared,
    value: &serde_json::Value,
    fields: &serde_json::Map<String, serde_json::Value>,
) -> Response {
    // R2.2 step 3: `"pid": null` is a 400 too - the key being there is
    // the ask (`serve/router.py` 868-873).
    let (holder, pid) = match reservation_holder_pid(fields) {
        Ok(value) => value,
        Err(deny) => return deny,
    };
    let cards = match card_numbers("reserve", value, shared.cfg.card_count) {
        Ok(cards) => cards,
        Err(deny) => return deny,
    };
    let turn = shared.handle.ids().next_turn();
    let waiter = match shared.handle.reserve(turn, cards, holder, pid) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    reserved_answer(shared, reply).await
}

const PLACE_BOUND_MAX_S: f64 = 604_800.0;

fn place_duration(value: &serde_json::Value, key: &str) -> Result<Option<std::time::Duration>, Response> {
    let invalid = || {
        json_response(
            StatusCode::BAD_REQUEST,
            &err_body(
                "invalid_request_error",
                &format!("\"place.{key}\": seconds, a positive number"),
            ),
        )
    };
    let too_large = || {
        json_response(
            StatusCode::BAD_REQUEST,
            &err_body(
                "invalid_request_error",
                &format!("\"place.{key}\": seconds, a positive number up to 604800"),
            ),
        )
    };
    let Some(value) = value.get(key) else {
        return Ok(None);
    };
    let Some(seconds) = value.as_f64() else {
        return Err(invalid());
    };
    if !seconds.is_finite() || seconds <= 0.0 {
        return Err(invalid());
    }
    if seconds > PLACE_BOUND_MAX_S {
        return Err(too_large());
    }
    Ok(Some(std::time::Duration::from_secs_f64(seconds)))
}

async fn place_cards(
    shared: &Shared,
    value: &serde_json::Value,
    fields: &serde_json::Map<String, serde_json::Value>,
) -> Response {
    let (holder, pid) = match reservation_holder_pid(fields) {
        Ok(value) => value,
        Err(deny) => return deny,
    };
    let invalid_cards = || {
        json_response(
            StatusCode::BAD_REQUEST,
            &err_body(
                "invalid_request_error",
                "\"place.cards\": how many cards, a positive whole number",
            ),
        )
    };
    let invalid_count = || {
        json_response(
            StatusCode::BAD_REQUEST,
            &err_body(
                "invalid_request_error",
                &format!(
                    "\"place.cards\": 1 or all {} cards on this server",
                    shared.cfg.card_count
                ),
            ),
        )
    };
    let count = match value.get("cards") {
        None => 1,
        Some(serde_json::Value::Number(n)) => match n.as_u64() {
            Some(count) if count > 0 => match u32::try_from(count) {
                Ok(count) => count,
                Err(_) => return invalid_cards(),
            },
            _ => return invalid_cards(),
        },
        Some(_) => return invalid_cards(),
    };
    if count != 1 && count != shared.cfg.card_count {
        return invalid_count();
    }
    let wait = match place_duration(value, "wait-s") {
        Ok(value) => value,
        Err(deny) => return deny,
    };
    let max = match place_duration(value, "max-s") {
        Ok(value) => value,
        Err(deny) => return deny,
    };
    let turn = shared.handle.ids().next_turn();
    let waiter = match shared.handle.place(turn, count, holder, pid, wait, max) {
        Ok(waiter) => waiter,
        Err(err) => return router_error_response(err),
    };
    let reply = match await_reply(shared, waiter).await {
        Ok(reply) => reply,
        Err(answer) => return answer,
    };
    reserved_answer(shared, reply).await
}

async fn reserved_answer(shared: &Shared, reply: Reply) -> Response {
    match reply {
        Reply::Reserved { answer, .. } => match answer {
            ReserveAnswer::Ok => with_cards(shared, StatusCode::OK, &serde_json::json!({"status": "ok"})).await,
            // R2.5 (the review's item 5): `pending` answers 202, as the
            // Python's handler does (`serve/handler.py` 787-790:
            // `202 if status == "pending" else 200`).
            ReserveAnswer::Pending => {
                with_cards(shared, StatusCode::ACCEPTED, &serde_json::json!({"status": "pending"})).await
            }
            ReserveAnswer::Held(holder) => json_response(
                StatusCode::CONFLICT,
                &err_body("server_error", &format!("those cards are held by {holder}")),
            ),
            ReserveAnswer::HeldPid(pid) => json_response(
                StatusCode::CONFLICT,
                &err_body("server_error", &format!("those cards are held by pid {pid}")),
            ),
            ReserveAnswer::Stuck(models) => json_response(
                StatusCode::CONFLICT,
                &err_body(
                    "server_error",
                    &format!(
                        "the cards are not clear: {} cannot be ended (their engines have no unload)",
                        models.join(", ")
                    ),
                ),
            ),
            ReserveAnswer::Invalid { message } => {
                json_response(StatusCode::BAD_REQUEST, &err_body("invalid_request_error", &message))
            }
            ReserveAnswer::ModelBusy { message } => {
                json_response(StatusCode::CONFLICT, &err_body("model_busy", &message))
            }
            ReserveAnswer::Failed(reason) => json_response(StatusCode::CONFLICT, &err_body("server_error", &reason)),
            ReserveAnswer::Released(reason) => json_response(
                StatusCode::CONFLICT,
                &err_body(
                    "server_error",
                    &format!("the reserve's hold left before the cards were ready: {reason}"),
                ),
            ),
        },
        Reply::Error { error } | Reply::Failed { error, .. } => outcome_response(&error),
        Reply::Granted { .. }
        | Reply::Turn { .. }
        | Reply::Preloaded { .. }
        | Reply::Unloaded { .. }
        | Reply::Released { .. }
        | Reply::Slept { .. }
        | Reply::Vram { .. }
        | Reply::Cards(_)
        | Reply::Slots(_)
        | Reply::Metrics(_)
        | Reply::History(_)
        | Reply::Telemetry(_)
        | Reply::Stopped => confused_reply("card reserve", &reply),
    }
}

/// The R2.5 step-12 answer: `{**result, **card_state()}` - the result's
/// status with the fresh card view behind it (`serve/handler.py` 787-790
/// answers `out`, which `serve/router.py` 1035 built as that merge). The
/// merge is built with `serde_json` so the body is JSON by construction (the
/// review's item 3: the old string splice produced `{{"status": "ok"},
/// ...}`, which no JSON reader accepts); the result's members come first,
/// as Python's dict merge keeps them.
async fn with_cards(shared: &Shared, status: StatusCode, result: &serde_json::Value) -> Response {
    let state = cards_state(shared).await;
    let body = axum::body::to_bytes(state.into_body(), CONTROL_BODY_MAX * 16).await;
    let cards = body
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|state| state.get("cards").cloned())
        .unwrap_or_else(|| serde_json::Value::Array(Vec::new()));
    let cards = serde_json::to_string(&cards).unwrap_or_else(|_| "[]".to_string());
    let result = serde_json::to_string(result).unwrap_or_else(|_| "{}".to_string());
    // The result is a JSON object, so its own closing brace is the merge
    // point; an empty result object merges without a separator.
    let head = result.strip_suffix('}').unwrap_or(&result);
    let separator = if head.trim_end().ends_with('{') { "" } else { ", " };
    json_response(status, &format!("{head}{separator}\"cards\": {cards}}}"))
}
