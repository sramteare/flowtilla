//! Drain-gate coverage guard: every POST route the app mounts is either
//! drain-gated or deliberately ungated, and the list below says which.
//!
//! The server is built through `TestServer` (hence `routes::app`), with the
//! live totals and monitor mounts switched on so the conditionally-mounted
//! POST routes are really mounted, not merely scanned. `drain.start()` is
//! called before any probe, so a gated route must answer its own 503
//! carrying "the server is stopping" without admitting anything
//! (`drain.active()` stays 0), and an ungated route must not answer that
//! stopping refusal - it may answer anything else (a normal control answer,
//! a body refusal, ...); ungated routes start no turn and no load, per
//! `routes/drain.rs`.
//!
//! Completeness is checked by source scan, not by an axum route listing
//! (axum exposes none): every `.route(...)` call in
//! `crates/flowtilla-server/src/routes/*.rs` is parsed at test time with a
//! balanced-parentheses text scan, and a mount whose handlers contain
//! `post(` or `gated_post!(...)` must appear in the list below. A new POST
//! mount that is not listed fails this test.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_router::api::ReplicaBackend;
use flowtilla_server::routes::drain::DrainState;
use flowtilla_server::routes::monitor::MonitorHub;
use flowtilla_server::telemetry::live_input::TotalsRegistry;
use flowtilla_server::testing::{fake_backend, TestServer};
use futures_util::future::BoxFuture;
use serde_json::{json, Value};

const STOPPING: &str = "the server is stopping";

/// One POST mount: its mounted `path` (as written in the source), the
/// `probe` actually sent (a wildcard mount is probed at a concrete path),
/// whether it is drain-gated, a one-line reason, and a minimal JSON body.
struct Case {
    path: &'static str,
    probe: &'static str,
    gated: bool,
    reason: &'static str,
    body: &'static str,
}

const CHAT_BODY: &str = r#"{"model": "A", "messages": [{"role": "user", "content": "hi"}]}"#;
const EMPTY: &str = "{}";
const MODEL_A: &str = r#"{"model": "A"}"#;

const CASES: &[Case] = &[
    // `routes/mod.rs` mounts, in source order.
    Case {
        path: "/v1/cards",
        probe: "/v1/cards",
        gated: false,
        reason: "reserve/release only; {} answers 400 before any router join",
        body: EMPTY,
    },
    Case {
        path: "/sleep",
        probe: "/sleep",
        gated: false,
        reason: "parks the engine, starts no turn or load",
        body: EMPTY,
    },
    Case {
        path: "/wake",
        probe: "/wake",
        gated: false,
        reason: "wakes the engine, starts no turn or load",
        body: EMPTY,
    },
    Case {
        path: "/load",
        probe: "/load",
        gated: true,
        reason: "starts a load of the shown model (gated_post! Load)",
        body: EMPTY,
    },
    Case {
        path: "/unload",
        probe: "/unload",
        gated: false,
        reason: "ends the shown engine, starts no turn or load",
        body: EMPTY,
    },
    Case {
        path: "/v1/vram",
        probe: "/v1/vram",
        gated: false,
        reason: "VRAM reserve only, starts no turn or load",
        body: EMPTY,
    },
    Case {
        path: "/v1/trace",
        probe: "/v1/trace",
        gated: false,
        reason: "engine trace dump only, starts no turn or load",
        body: EMPTY,
    },
    Case {
        path: "/v1/answer_now",
        probe: "/v1/answer_now",
        gated: false,
        reason: "flags a running request, starts no new turn or load",
        body: EMPTY,
    },
    Case {
        path: "/v1/load",
        probe: "/v1/load",
        gated: true,
        reason: "starts a named load (gated_post! Load)",
        body: MODEL_A,
    },
    Case {
        path: "/v1/unload",
        probe: "/v1/unload",
        gated: false,
        reason: "ends a named engine, starts no turn or load",
        body: MODEL_A,
    },
    Case {
        path: "/models/load",
        probe: "/models/load",
        gated: true,
        reason: "starts a named load (gated_post! Load)",
        body: MODEL_A,
    },
    Case {
        path: "/models/unload",
        probe: "/models/unload",
        gated: false,
        reason: "ends a named engine, starts no turn or load",
        body: MODEL_A,
    },
    Case {
        path: "/v1/chat/completions",
        probe: "/v1/chat/completions",
        gated: true,
        reason: "starts a turn (gated_post! Chat)",
        body: CHAT_BODY,
    },
    Case {
        path: "/v1/messages",
        probe: "/v1/messages",
        gated: true,
        reason: "starts a turn (gated_post! Messages)",
        body: CHAT_BODY,
    },
    Case {
        path: "/v1/messages/count_tokens",
        probe: "/v1/messages/count_tokens",
        gated: false,
        reason: "tokenizer only, model never runs",
        body: CHAT_BODY,
    },
    Case {
        path: "/v1/v1/messages",
        probe: "/v1/v1/messages",
        gated: true,
        reason: "alias of /v1/messages, starts a turn (gated_post! Messages)",
        body: CHAT_BODY,
    },
    Case {
        path: "/v1/v1/messages/count_tokens",
        probe: "/v1/v1/messages/count_tokens",
        gated: false,
        reason: "alias of count_tokens, tokenizer only",
        body: CHAT_BODY,
    },
    Case {
        path: "/v1/completions",
        probe: "/v1/completions",
        gated: true,
        reason: "starts a turn (gated_post! Completions)",
        body: r#"{"model": "A", "prompt": "hi"}"#,
    },
    Case {
        path: "/v1/responses",
        probe: "/v1/responses",
        gated: true,
        reason: "starts a turn (gated_post! Responses)",
        body: r#"{"model": "A", "input": "hi"}"#,
    },
    Case {
        path: "/v1/responses/",
        probe: "/v1/responses/",
        gated: true,
        reason: "trailing-slash responses, starts a turn (gated_post! Responses)",
        body: r#"{"model": "A", "input": "hi"}"#,
    },
    Case {
        path: "/v1/responses/{*rest}",
        probe: "/v1/responses/nested",
        gated: true,
        reason: "nested responses mount, gated as Responses so a drain never starts a turn there",
        body: r#"{"model": "A", "input": "hi"}"#,
    },
    Case {
        path: "/tokenize",
        probe: "/tokenize",
        gated: false,
        reason: "tokenizer only, no model_text port here answers 503",
        body: r#"{"model": "A", "content": "hi"}"#,
    },
    Case {
        path: "/detokenize",
        probe: "/detokenize",
        gated: false,
        reason: "tokenizer only, no model_text port here answers 503",
        body: r#"{"model": "A", "tokens": [0]}"#,
    },
    Case {
        path: "/apply-template",
        probe: "/apply-template",
        gated: false,
        reason: "renders a template, generates nothing",
        body: CHAT_BODY,
    },
    // Merged routers: monitor (live.monitor), pricing (live.totals).
    Case {
        path: "/api/monitor/clear",
        probe: "/api/monitor/clear",
        gated: false,
        reason: "clears monitor rings only, starts no turn or load",
        body: EMPTY,
    },
    Case {
        path: "/api/pricing",
        probe: "/api/pricing",
        gated: false,
        reason: "totals prices only, starts no turn or load",
        body: EMPTY,
    },
    Case {
        path: "/api/totals-reset",
        probe: "/api/totals-reset",
        gated: false,
        reason: "totals reset only, starts no turn or load",
        body: EMPTY,
    },
];

/// A monitor hub that answers the clear immediately: enough to mount the
/// monitor router; the probe only needs the route to be really mounted.
struct StubHub;

impl MonitorHub for StubHub {
    fn gather(&self, _request_id: Option<String>) -> BoxFuture<'_, Option<Value>> {
        Box::pin(async { Some(json!([])) })
    }

    fn clear(&self) -> BoxFuture<'_, Value> {
        Box::pin(async { json!({"remaining": 0}) })
    }
}

/// The mounted POST paths, by text scan: in every `src/routes/*.rs`, each
/// balanced `.route(...)` call whose text contains `post(` or
/// `gated_post!(...)` contributes its first quoted string.
fn mounted_post_paths() -> BTreeSet<String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/routes");
    let mut entries: Vec<std::fs::DirEntry> = std::fs::read_dir(&dir)
        .expect("routes dir")
        .collect::<Result<Vec<_>, _>>()
        .expect("routes entries");
    entries.sort_by_key(std::fs::DirEntry::file_name);
    let mut found = BTreeSet::new();
    for entry in entries {
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "rs") {
            scan_file(&std::fs::read_to_string(&path).expect("route source"), &mut found);
        }
    }
    found
}

fn scan_file(text: &str, found: &mut BTreeSet<String>) {
    let bytes = text.as_bytes();
    let mut from = 0;
    while let Some(rel) = text[from..].find(".route(") {
        let start = from + rel;
        let open = start + ".route".len();
        let Some(end) = balanced_end(bytes, open) else {
            break;
        };
        let call = &text[start..end];
        if call.contains("post(") || call.contains("gated_post!") {
            if let Some(path) = first_quoted(call) {
                found.insert(path);
            }
        }
        from = end;
    }
}

/// The index just past the `)` matching the `(` at `open`, or `None`.
fn balanced_end(bytes: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (index, &byte) in bytes.iter().enumerate().skip(open) {
        match byte {
            b'(' => depth += 1,
            b')' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(index + 1);
                }
            }
            _ => {}
        }
    }
    None
}

fn first_quoted(text: &str) -> Option<String> {
    let first = text.find('"')?;
    let rest = &text[first + 1..];
    let last = rest.find('"')?;
    Some(rest[..last].to_owned())
}

#[tokio::test]
async fn every_post_route_is_gated_or_ungated_as_listed() {
    // Completeness first: the list must name exactly the POST mounts the
    // source mounts, so a new mount cannot slip past unlisted.
    let listed: BTreeSet<String> = CASES.iter().map(|case| case.path.to_owned()).collect();
    assert_eq!(listed.len(), CASES.len(), "duplicate path in the coverage list");
    let mounted = mounted_post_paths();
    let missing: Vec<_> = mounted.difference(&listed).collect();
    let extra: Vec<_> = listed.difference(&mounted).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "POST mount list is incomplete: missing from the list {missing:?}, listed but not mounted {extra:?}"
    );

    let drain = DrainState::new();
    let carried = drain.clone();
    let server = TestServer::start_with(&["A"], vec![fake_backend("A") as Arc<dyn ReplicaBackend>], move |cfg| {
        cfg.drain = Arc::new(carried);
        cfg.queue_beat = Duration::from_secs(1);
        cfg.trace_timeout = Duration::from_millis(500);
        cfg.live.totals = Some(TotalsRegistry::default());
        cfg.live.monitor = Some(Arc::new(StubHub));
    })
    .await
    .expect("server");
    server.raise().await.expect("the engines start");

    drain.start();
    assert!(drain.is_draining());
    assert_eq!(drain.active(), 0);

    for case in CASES {
        let body: Value = serde_json::from_str(case.body).expect("probe body is JSON");
        let (status, answer) = server.post(case.probe, body).await;
        let text = answer.to_string();
        assert_eq!(
            drain.active(),
            0,
            "POST {} admitted work while draining: {status} {text}",
            case.probe
        );
        if case.gated {
            assert_eq!(
                status, 503,
                "GATED POST {} ({}) must answer 503 while draining: {status} {text}",
                case.path, case.reason
            );
            assert!(
                text.contains(STOPPING),
                "GATED POST {} ({}) must carry \"{STOPPING}\": {status} {text}",
                case.path,
                case.reason
            );
        } else {
            assert!(
                !(status == 503 && text.contains(STOPPING)),
                "UNGATED POST {} ({}) must not answer the stopping refusal: {status} {text}",
                case.path,
                case.reason
            );
        }
    }
    assert_eq!(drain.active(), 0, "no admitted work remains after the probes");
}
