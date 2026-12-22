use std::sync::Arc;
use std::time::Duration;

use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::json;

async fn placed_server(placed_holds: bool) -> TestServer {
    let backends: Vec<Arc<dyn ReplicaBackend>> = vec![fake_backend("A"), fake_backend("B")];
    let router = flowtilla_router::api::Config {
        co_resident: true,
        placed_holds,
        ..Default::default()
    };
    let Ok(server) = TestServer::start_with_router(&[], backends, Some(router), |cfg| {
        cfg.card_count = 2;
        cfg.co_resident = true;
        cfg.placed_holds = placed_holds;
        cfg.control_wait = Duration::from_secs(5);
    })
    .await
    else {
        panic!("server");
    };
    server
}

#[tokio::test]
async fn place_reserves_one_of_two_idle_cards() {
    let server = placed_server(true).await;
    let (status, body) = server
        .post("/v1/cards", json!({"place": {"cards": 1}, "holder": "job"}))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
    assert!(body["cards"].is_array(), "{body}");

    let (status, state) = server.get_json("/v1/cards").await;
    assert_eq!(status, 200, "{state}");
    let Some(cards) = state["cards"].as_array() else {
        panic!("cards is not an array: {state}");
    };
    assert_eq!(cards.len(), 2, "{state}");
    let reserved = cards.iter().filter(|card| card["reserved_by"] == "job").count();
    assert_eq!(reserved, 1, "{state}");
    assert!(cards.iter().all(|card| card["residents"] == json!([])), "{state}");
}

#[tokio::test]
async fn reserve_and_place_are_rejected_together() {
    let server = placed_server(true).await;
    let (status, body) = server
        .post(
            "/v1/cards",
            json!({"reserve": [0], "place": {"cards": 1}, "holder": "job"}),
        )
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body["error"]["message"], "give reserve or place, not both", "{body}");
}

#[tokio::test]
async fn place_rejects_invalid_cards_and_wait() {
    let server = placed_server(true).await;
    let (status, body) = server
        .post("/v1/cards", json!({"place": {"cards": 0}, "holder": "job"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body["error"]["message"], "\"place.cards\": how many cards, a positive whole number",
        "{body}"
    );

    let (status, body) = server
        .post("/v1/cards", json!({"place": {"wait-s": -1}, "holder": "job"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body["error"]["message"], "\"place.wait-s\": seconds, a positive number",
        "{body}"
    );
}

#[tokio::test]
async fn place_requires_the_server_option_but_reserve_does_not() {
    let server = placed_server(false).await;
    let (status, body) = server
        .post("/v1/cards", json!({"place": {"cards": 1}, "holder": "job"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body["error"]["message"], "placed reserves need the placed-holds server option",
        "{body}"
    );

    let (status, body) = server
        .post("/v1/cards", json!({"reserve": [0], "holder": "job2"}))
        .await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body["status"], "ok", "{body}");
}

#[tokio::test]
async fn cards_show_waiting_places_when_option_is_on() {
    let server = placed_server(true).await;
    let _ = server
        .post("/v1/cards", json!({"place": {"cards": 2}, "holder": "occupier"}))
        .await;
    let handle = server.handle();
    let turn = handle.ids().next_turn();
    let Ok(_waiter) = handle.place(turn, 1, "job".to_string(), None, Some(Duration::from_secs(60)), None) else {
        panic!("place");
    };
    let (status, state) = server.get_json("/v1/cards").await;
    assert!(
        state["error"].is_null()
            && status == 200
            && state["places"].as_array().is_some_and(|places| {
                places.len() == 1
                    && places[0]["holder"] == "job"
                    && places[0]["cards"].as_u64() == Some(1)
                    && places[0]["waited_s"].is_number()
                    && places[0]["wait_left_s"].is_number()
            })
            && state["place_errors"].is_object(),
        "state={state}"
    );
}

#[tokio::test]
async fn cards_hide_places_when_option_is_off() {
    let server = placed_server(false).await;
    let (status, state) = server.get_json("/v1/cards").await;
    assert!(
        status == 200 && state.get("places").is_none() && state.get("place_errors").is_none(),
        "{state}"
    );
}

#[tokio::test]
async fn place_rejects_durations_above_the_seven_day_cap() {
    let server = placed_server(true).await;
    let (status, body) = server
        .post("/v1/cards", json!({"place": {"wait-s": 1e18}, "holder": "job"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body["error"]["message"], "\"place.wait-s\": seconds, a positive number up to 604800",
        "{body}"
    );
    let (status, body) = server
        .post("/v1/cards", json!({"place": {"max-s": 1e18}, "holder": "job"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body["error"]["message"], "\"place.max-s\": seconds, a positive number up to 604800",
        "{body}"
    );
}

#[tokio::test]
async fn place_rejects_a_count_between_one_and_all_cards() {
    let server = placed_server(true).await;
    let (status, body) = server
        .post("/v1/cards", json!({"place": {"cards": 3}, "holder": "job"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body["error"]["message"], "\"place.cards\": 1 or all 2 cards on this server",
        "{body}"
    );
}
