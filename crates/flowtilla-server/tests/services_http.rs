use std::sync::Arc;

use axum::body::to_bytes;
use flowtilla_engine::fake::{FakeBackend, FakeForward};
use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::testing::{fake_backend, TestServer};
use serde_json::{json, Value};

fn fake_with_forward(name: &str, answer: FakeForward) -> Arc<FakeBackend> {
    Arc::new(FakeBackend::builder(name).forward(answer).build())
}

fn forwarded_json(bytes: &[u8]) -> Value {
    let Ok(value) = serde_json::from_slice(bytes) else {
        panic!("forwarded JSON");
    };
    value
}

async fn service_server(answer: FakeForward) -> (TestServer, Arc<FakeBackend>) {
    let embed = fake_with_forward("embed", answer);
    let backends: Vec<Arc<dyn ReplicaBackend>> = vec![fake_backend("chat"), embed.clone()];
    let Ok(server) = TestServer::start_with(&["chat", "embed"], backends, |cfg| {
        cfg.service_names = vec!["embed".to_string()];
    })
    .await
    else {
        panic!("server");
    };
    (server, embed)
}

async fn two_service_server(answer: FakeForward) -> (TestServer, Arc<FakeBackend>) {
    let asr = fake_with_forward("asr", answer);
    let backends: Vec<Arc<dyn ReplicaBackend>> = vec![fake_backend("chat"), fake_backend("embed"), asr.clone()];
    let Ok(server) = TestServer::start_with(&["chat", "embed", "asr"], backends, |cfg| {
        cfg.service_names = vec!["embed".to_string()];
        cfg.asr_names = vec!["asr".to_string()];
    })
    .await
    else {
        panic!("server");
    };
    (server, asr)
}

async fn service_server_with_path(answer: FakeForward, path: &str) -> (TestServer, Arc<FakeBackend>) {
    let embed = fake_with_forward("embed", answer);
    let backends: Vec<Arc<dyn ReplicaBackend>> = vec![fake_backend("chat"), embed.clone()];
    let Ok(server) = TestServer::start_with(&["chat", "embed"], backends, |cfg| {
        cfg.service_names = vec!["embed".to_string()];
        cfg.service_paths.insert("embed".to_string(), path.to_string());
    })
    .await
    else {
        panic!("server");
    };
    (server, embed)
}

#[tokio::test]
async fn a_service_reply_keeps_its_content_type() {
    let (server, _fake) = service_server(FakeForward::ReplyTyped {
        status: 200,
        content_type: "text/plain; charset=utf-8".into(),
        body: b"hello".to_vec(),
    })
    .await;
    let response = server
        .response(server.build_post(
            "/v1/embeddings",
            json!({"model": "embed", "input": "hi"}).to_string().into_bytes(),
            &[],
        ))
        .await;
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("text/plain; charset=utf-8")
    );
    let Ok(body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert_eq!(body.as_ref(), b"hello");
}

#[tokio::test]
async fn embeddings_pass_through_the_service() {
    let reply = json!({"object": "list", "data": [{"embedding": [0.1, 0.2]}]});
    let (server, fake) = service_server(FakeForward::Reply {
        status: 200,
        body: reply.to_string().into_bytes(),
    })
    .await;
    let request = json!({"model": "embed", "input": "hi"});
    let (status, body) = server.post("/v1/embeddings", request.clone()).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(body, reply, "{body}");
    let Some((path, content_type, forwarded)) = fake.last_forward() else {
        panic!("forwarded request");
    };
    assert_eq!(path, "/v1/embeddings");
    assert_eq!(content_type, "application/json");
    assert_eq!(forwarded_json(&forwarded), request);
}

#[tokio::test]
async fn a_service_error_status_passes_through() {
    let reply = json!({"error": {"message": "bad input", "type": "invalid_request_error"}});
    let (server, _fake) = service_server(FakeForward::Reply {
        status: 400,
        body: reply.to_string().into_bytes(),
    })
    .await;
    let (status, body) = server
        .post("/v1/embeddings", json!({"model": "embed", "input": "hi"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(body, reply, "{body}");
}

#[tokio::test]
async fn embeddings_without_a_service_stay_501() {
    let Ok(server) = TestServer::start(&["chat"], vec![fake_backend("chat")]).await else {
        panic!("server");
    };
    let (status, body) = server
        .post("/v1/embeddings", json!({"model": "chat", "input": "hi"}))
        .await;
    assert_eq!(status, 501, "{body}");
    assert!(body.to_string().contains("/v1/embeddings"), "{body}");
}

#[tokio::test]
async fn a_chat_model_on_embeddings_is_400() {
    let (server, _fake) = service_server(FakeForward::Reply {
        status: 200,
        body: b"{}".to_vec(),
    })
    .await;
    let (status, body) = server
        .post("/v1/embeddings", json!({"model": "chat", "input": "hi"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {
            "message": "chat is a chat model; POST /v1/embeddings needs a model with \"kind\": \"embeddings\"",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_embeddings",
        }}),
        "{body}"
    );
}

#[tokio::test]
async fn an_unknown_model_on_embeddings_is_404() {
    let (server, _fake) = service_server(FakeForward::Reply {
        status: 200,
        body: b"{}".to_vec(),
    })
    .await;
    let (status, body) = server
        .post("/v1/embeddings", json!({"model": "nope", "input": "hi"}))
        .await;
    assert_eq!(status, 404, "{body}");
    assert!(body.to_string().contains("nope"), "{body}");
}

#[tokio::test]
async fn no_model_uses_the_one_service() {
    let reply = json!({"data": [{"embedding": [0.3]}]});
    let (server, fake) = service_server(FakeForward::Reply {
        status: 200,
        body: reply.to_string().into_bytes(),
    })
    .await;
    for request in [json!({"input": "hi"}), json!({"model": null, "input": "hi"})] {
        let (status, body) = server.post("/v1/embeddings", request).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(body, reply, "{body}");
    }
    let Some((path, content_type, forwarded)) = fake.last_forward() else {
        panic!("forwarded request");
    };
    assert_eq!(
        (path, content_type),
        ("/v1/embeddings".to_string(), "application/json".to_string())
    );
    assert_eq!(forwarded_json(&forwarded), json!({"model": null, "input": "hi"}));
}

#[tokio::test]
async fn a_chat_route_refuses_the_service_name() {
    let (server, _fake) = service_server(FakeForward::Reply {
        status: 200,
        body: b"{}".to_vec(),
    })
    .await;
    let (status, body) = server
        .post("/v1/chat/completions", json!({"model": "embed", "messages": []}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {
            "message": "embed serves embeddings: POST /v1/embeddings",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_is_a_service",
        }}),
        "{body}"
    );
}

#[tokio::test]
async fn a_service_death_mid_request_is_502_with_its_note() {
    let (server, _fake) = service_server(FakeForward::Dies("killed by signal 9".to_string())).await;
    let (status, body) = server
        .post("/v1/embeddings", json!({"model": "embed", "input": "hi"}))
        .await;
    assert_eq!(status, 502, "{body}");
    assert_eq!(body["error"]["type"], "server_error", "{body}");
    assert_eq!(
        body["error"]["message"], "the embeddings engine died: killed by signal 9",
        "{body}"
    );
}

#[tokio::test]
async fn the_turn_ends_after_an_embeddings_request() {
    let reply = json!({"data": [{"embedding": [0.4]}]});
    let (server, _fake) = service_server(FakeForward::Reply {
        status: 200,
        body: reply.to_string().into_bytes(),
    })
    .await;
    let first = server
        .post("/v1/embeddings", json!({"model": "embed", "input": "one"}))
        .await;
    let second = server
        .post("/v1/embeddings", json!({"model": "embed", "input": "two"}))
        .await;
    assert_eq!(first, (200, reply.clone()), "{first:?}");
    assert_eq!(second, (200, reply), "{second:?}");
    let (status, body) = server.post("/v1/unload", json!({"model": "embed"})).await;
    assert_ne!(status, 409, "{body}");
}

#[tokio::test]
async fn an_asr_model_on_embeddings_is_400() {
    let (server, _fake) = two_service_server(FakeForward::Reply {
        status: 200,
        body: b"{}".to_vec(),
    })
    .await;
    let (status, body) = server
        .post("/v1/embeddings", json!({"model": "asr", "input": "hi"}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {
            "message": "asr serves speech-to-text: POST /v1/audio/transcriptions",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_is_a_service",
        }}),
        "{body}"
    );
}

#[tokio::test]
async fn a_chat_route_refuses_an_asr_name() {
    let (server, _fake) = two_service_server(FakeForward::Reply {
        status: 200,
        body: b"{}".to_vec(),
    })
    .await;
    let (status, body) = server
        .post("/v1/chat/completions", json!({"model": "asr", "messages": []}))
        .await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {
            "message": "asr serves speech-to-text: POST /v1/audio/transcriptions",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_is_a_service",
        }}),
        "{body}"
    );
}

#[tokio::test]
async fn no_model_on_embeddings_skips_the_asr_service() {
    let (server, fake) = two_service_server(FakeForward::Reply {
        status: 200,
        body: b"{}".to_vec(),
    })
    .await;
    let (status, body) = server.post("/v1/embeddings", json!({"input": "hi"})).await;
    assert_ne!(status, 200, "{body}");
    assert!(fake.last_forward().is_none());
}

#[tokio::test]
async fn embeddings_use_the_profile_service_path() {
    let (server, fake) = service_server_with_path(
        FakeForward::Reply {
            status: 200,
            body: b"{}".to_vec(),
        },
        "/custom/embed",
    )
    .await;
    let (status, body) = server
        .post("/v1/embeddings", json!({"model": "embed", "input": "hi"}))
        .await;
    assert_eq!(status, 200, "{body}");
    let Some((path, _, _)) = fake.last_forward() else {
        panic!("forwarded request");
    };
    assert_eq!(path, "/custom/embed");
}

const CT: &str = "multipart/form-data; boundary=XyZ";

fn multipart(boundary: &str, parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
    let mut body = Vec::new();
    for (name, filename, data) in parts {
        body.extend_from_slice(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"").as_bytes());
        if let Some(filename) = filename {
            body.extend_from_slice(format!("; filename=\"{filename}\"").as_bytes());
            body.extend_from_slice(b"\r\nContent-Type: application/octet-stream");
        }
        body.extend_from_slice(b"\r\n\r\n");
        body.extend_from_slice(data);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

async fn asr_server_with(
    answer: FakeForward,
    adjust: impl FnOnce(&mut flowtilla_server::routes::ServerConfig) + Send + 'static,
) -> (TestServer, Arc<FakeBackend>) {
    let asr = fake_with_forward("asr", answer);
    let backends: Vec<Arc<dyn ReplicaBackend>> = vec![fake_backend("chat"), fake_backend("embed"), asr.clone()];
    let Ok(server) = TestServer::start_with(&["chat", "embed", "asr"], backends, move |cfg| {
        cfg.service_names = vec!["embed".to_string()];
        cfg.asr_names = vec!["asr".to_string()];
        adjust(cfg);
    })
    .await
    else {
        panic!("server");
    };
    (server, asr)
}

#[tokio::test]
async fn a_transcription_passes_through_byte_for_byte() {
    let srt = b"1\n00:00:00,000 --> 00:00:01,000\nhi\n".to_vec();
    let (server, fake) = asr_server_with(
        FakeForward::ReplyTyped {
            status: 200,
            content_type: "application/x-subrip".into(),
            body: srt.clone(),
        },
        |_| {},
    )
    .await;
    let request = multipart(
        "XyZ",
        &[
            ("file", Some("a.wav"), &b"RIFF\0\xff\r\n--not\r\n"[..]),
            ("model", None, &b"asr"[..]),
            ("response_format", None, &b"srt"[..]),
        ],
    );
    let response = server
        .response(server.build_post("/v1/audio/transcriptions", request.clone(), &[("content-type", CT)]))
        .await;
    assert_eq!(response.status().as_u16(), 200);
    assert_eq!(
        response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok()),
        Some("application/x-subrip")
    );
    let Ok(body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert_eq!(body.as_ref(), srt.as_slice());
    let Some((path, content_type, forwarded)) = fake.last_forward() else {
        panic!("forwarded request");
    };
    assert_eq!(path, "/inference");
    assert_eq!(content_type, CT);
    assert_eq!(forwarded, request);
}

#[tokio::test]
async fn a_transcription_with_no_model_uses_the_one_asr_service() {
    let (server, fake) = asr_server_with(
        FakeForward::Reply {
            status: 200,
            body: b"{}".to_vec(),
        },
        |_| {},
    )
    .await;
    let request = multipart(
        "XyZ",
        &[
            ("file", Some("a.wav"), &b"RIFF"[..]),
            ("response_format", None, &b"srt"[..]),
        ],
    );
    let response = server
        .response(server.build_post("/v1/audio/transcriptions", request.clone(), &[("content-type", CT)]))
        .await;
    assert_eq!(response.status().as_u16(), 200);
    let Ok(body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert_eq!(body.as_ref(), b"{}");
    let Some((path, content_type, forwarded)) = fake.last_forward() else {
        panic!("forwarded request");
    };
    assert_eq!(path, "/inference");
    assert_eq!(content_type, CT);
    assert_eq!(forwarded, request);
}

#[tokio::test]
async fn a_transcription_naming_an_embeddings_model_is_400() {
    let (server, fake) = asr_server_with(
        FakeForward::Reply {
            status: 200,
            body: b"{}".to_vec(),
        },
        |_| {},
    )
    .await;
    let request = multipart("XyZ", &[("model", None, &b"embed"[..])]);
    let response = server
        .response(server.build_post("/v1/audio/transcriptions", request, &[("content-type", CT)]))
        .await;
    assert_eq!(response.status().as_u16(), 400);
    let Ok(body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert_eq!(
        forwarded_json(&body),
        json!({"error": {
            "message": "embed serves embeddings: POST /v1/embeddings",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_is_a_service",
        }})
    );
    assert!(fake.last_forward().is_none());
}

#[tokio::test]
async fn a_transcription_naming_a_chat_model_is_400() {
    let (server, fake) = asr_server_with(
        FakeForward::Reply {
            status: 200,
            body: b"{}".to_vec(),
        },
        |_| {},
    )
    .await;
    let request = multipart("XyZ", &[("model", None, &b"chat"[..])]);
    let response = server
        .response(server.build_post("/v1/audio/transcriptions", request, &[("content-type", CT)]))
        .await;
    assert_eq!(response.status().as_u16(), 400);
    let Ok(body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert_eq!(
        forwarded_json(&body),
        json!({"error": {
            "message": "chat is a chat model; POST /v1/audio/transcriptions needs a model with \"kind\": \"asr\"",
            "type": "invalid_request_error",
            "param": "model",
            "code": "model_not_asr",
        }})
    );
    assert!(fake.last_forward().is_none());
}

#[tokio::test]
async fn a_transcription_naming_an_unknown_model_is_404() {
    let (server, fake) = asr_server_with(
        FakeForward::Reply {
            status: 200,
            body: b"{}".to_vec(),
        },
        |_| {},
    )
    .await;
    let request = multipart("XyZ", &[("model", None, &b"nope"[..])]);
    let response = server
        .response(server.build_post("/v1/audio/transcriptions", request, &[("content-type", CT)]))
        .await;
    assert_eq!(response.status().as_u16(), 404);
    let Ok(body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert!(String::from_utf8_lossy(&body).contains("nope"));
    assert!(fake.last_forward().is_none());
}

#[tokio::test]
async fn a_transcription_over_the_cap_by_content_length_is_413() {
    let (server, fake) = asr_server_with(
        FakeForward::Reply {
            status: 200,
            body: b"{}".to_vec(),
        },
        |cfg| cfg.audio_max = 1024,
    )
    .await;
    let file = vec![b'x'; 2048];
    let request = multipart("XyZ", &[("file", Some("a.wav"), &file)]);
    let response = server
        .response(server.build_post("/v1/audio/transcriptions", request, &[("content-type", CT)]))
        .await;
    assert_eq!(response.status().as_u16(), 413);
    let Ok(_body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert!(fake.last_forward().is_none());
}

#[tokio::test]
async fn a_transcription_body_past_the_cap_is_413() {
    let (server, fake) = asr_server_with(
        FakeForward::Reply {
            status: 200,
            body: b"{}".to_vec(),
        },
        |cfg| cfg.audio_max = 1024,
    )
    .await;
    let file = vec![b'x'; 2048];
    let request = multipart("XyZ", &[("file", Some("a.wav"), &file)]);
    let response = server
        .response(server.build_post(
            "/v1/audio/transcriptions",
            request,
            &[("content-type", CT), ("transfer-encoding", "chunked")],
        ))
        .await;
    assert_eq!(response.status().as_u16(), 413);
    let Ok(_body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert!(fake.last_forward().is_none());
}

#[tokio::test]
async fn a_transcription_without_multipart_is_400() {
    let (server, _fake) = asr_server_with(
        FakeForward::Reply {
            status: 200,
            body: b"{}".to_vec(),
        },
        |_| {},
    )
    .await;
    let (status, body) = server.post("/v1/audio/transcriptions", json!({"model": "asr"})).await;
    assert_eq!(status, 400, "{body}");
    assert_eq!(
        body,
        json!({"error": {
            "message": "POST /v1/audio/transcriptions needs a multipart/form-data body",
            "type": "invalid_request_error",
        }}),
        "{body}"
    );
}

#[tokio::test]
async fn transcriptions_without_an_asr_service_stay_501() {
    let (server, _fake) = service_server(FakeForward::Reply {
        status: 200,
        body: b"{}".to_vec(),
    })
    .await;
    let (status, body) = server.post("/v1/audio/transcriptions", json!({"model": "chat"})).await;
    assert_eq!(status, 501, "{body}");
    assert!(body.to_string().contains("/v1/audio"), "{body}");
}

#[tokio::test]
async fn a_transcription_death_is_502_with_its_note() {
    let (server, _fake) = asr_server_with(FakeForward::Dies("killed by signal 9".into()), |_| {}).await;
    let request = multipart("XyZ", &[("model", None, &b"asr"[..])]);
    let response = server
        .response(server.build_post("/v1/audio/transcriptions", request, &[("content-type", CT)]))
        .await;
    assert_eq!(response.status().as_u16(), 502);
    let Ok(body) = to_bytes(response.into_body(), usize::MAX).await else {
        panic!("could not read response body");
    };
    assert_eq!(
        forwarded_json(&body),
        json!({"error": {
            "message": "the speech-to-text engine died: killed by signal 9",
            "type": "server_error",
        }})
    );
}

#[tokio::test]
async fn a_translation_path_stays_501_with_an_asr_service() {
    let (server, _fake) = two_service_server(FakeForward::Reply {
        status: 200,
        body: b"{}".to_vec(),
    })
    .await;
    let (status, body) = server.post("/v1/audio/translations", json!({"model": "chat"})).await;
    assert_eq!(status, 501, "{body}");
    assert!(body.to_string().contains("/v1/audio"), "{body}");
}
