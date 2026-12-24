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
//! (axum exposes none): every `.route(...)` call in every `.rs` file under
//! `crates/flowtilla-server/src` (recursively, `main.rs` included) is
//! parsed at test time with a balanced-parentheses text scan, and a mount
//! whose handlers contain `post(`, `any(`, `on(`, `route_service(`,
//! `post_service(` or `gated_post!(...)` must appear in the list below.
//! A mount whose path is not a string literal, and any `.nest(` /
//! `.nest_service(`, must fail with "add this mount to the list" unless
//! it is in the explicit allow-list below with a reason. The routers
//! merged into the app (web, `ui_state`, logs, monitor, pricing) are
//! listed in `MERGED_ROUTERS` and their POST paths are asserted to be
//! in the list too. A new POST mount that is not listed fails this
//! test.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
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
        path: "/v1/cache/clear",
        probe: "/v1/cache/clear",
        gated: false,
        reason: "conversation cache clear only, starts no turn or load",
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
        path: "/api/v1/generate",
        probe: "/api/v1/generate",
        gated: true,
        reason: "starts a turn (gated_post! Completions)",
        body: r#"{"model": "A", "prompt": "hi"}"#,
    },
    Case {
        path: "/api/extra/generate/stream",
        probe: "/api/extra/generate/stream",
        gated: true,
        reason: "starts a turn (gated_post! Completions)",
        body: r#"{"model": "A", "prompt": "hi"}"#,
    },
    Case {
        path: "/api/extra/tokencount",
        probe: "/api/extra/tokencount",
        gated: false,
        reason: "tokenizer only, no model_text port here answers 503",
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
        path: "/v1/embeddings",
        probe: "/v1/embeddings",
        gated: true,
        reason: "starts a turn (gated_post! Completions); mounted only with a service booked",
        body: r#"{"model": "A", "input": "hi"}"#,
    },
    Case {
        path: "/v1/audio/transcriptions",
        probe: "/v1/audio/transcriptions",
        gated: true,
        reason: "starts a turn (gated_post! Completions); mounted only with an asr service booked",
        body: r#"{"model": "A"}"#,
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

/// Mounts the scan deliberately does not require in `CASES`: test-only
/// routers that are never merged into the app. A `(file, path)` entry
/// here must carry a reason; anything else that is non-literal or
/// nested fails the test instead of being silently skipped.
const ALLOW_LIST: &[(&str, &str, &str)] = &[(
    "src/recorder/capture.rs",
    "/one",
    "test-only Router in recorder/capture.rs tests, never merged into the app",
)];

/// The routers merged into the app (`routes::app`), with the POST
/// paths each one mounts. Routers with no POST paths (web, `ui_state`,
/// logs) are listed so the scan proves they mount none; monitor and
/// pricing POST paths must appear in `CASES` as well as in the scan.
const MERGED_ROUTERS: &[(&str, &[&str])] = &[
    ("src/routes/web.rs", &[]),
    ("src/routes/ui_state.rs", &[]),
    ("src/routes/logs.rs", &[]),
    ("src/routes/monitor.rs", &["/api/monitor/clear"]),
    ("src/routes/pricing.rs", &["/api/pricing", "/api/totals-reset"]),
];

/// What the recursive source scan found.
struct Scan {
    /// POST-mount paths (string-literal first argument), by file.
    by_file: BTreeMap<String, BTreeSet<String>>,
    /// Failures: non-literal paths and `.nest(` / `.nest_service(`
    /// mounts not in the allow-list.
    problems: Vec<String>,
}

fn rel_path(path: &Path, root: &Path) -> String {
    format!(
        "src/{}",
        path.strip_prefix(root).unwrap_or(path).to_string_lossy().into_owned()
    )
}

/// Every `.rs` file under `crates/flowtilla-server/src`, recursively,
/// in sorted order.
fn src_rs_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(&dir)
            .expect("src dir")
            .collect::<Result<Vec<_>, _>>()
            .expect("src entries")
            .into_iter()
            .map(|entry| entry.path())
            .collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

/// The mounted POST paths, by text scan over every `.rs` file under
/// `src/`: each balanced `.route(...)` call whose handlers contain a
/// POST mount contributes its first quoted string, unless the
/// `(file, path)` pair is in the allow-list.
fn mounted_post_paths() -> Scan {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut scan = Scan {
        by_file: BTreeMap::new(),
        problems: Vec::new(),
    };
    for path in src_rs_files(&root) {
        let rel = rel_path(&path, &root);
        scan_file(&rel, &std::fs::read_to_string(&path).expect("route source"), &mut scan);
    }
    scan
}

fn scan_file(rel: &str, text: &str, scan: &mut Scan) {
    let bytes = text.as_bytes();
    let mut from = 0;
    while let Some(rel_off) = text[from..].find(".route(") {
        let start = from + rel_off;
        if in_comment(text, start) {
            from = start + ".route(".len();
            continue;
        }
        let open = start + ".route".len();
        let Some(end) = balanced_end(bytes, open) else {
            break;
        };
        let call = &text[start..end];
        if is_post_mount(call) {
            if let Some(path) = first_argument(call) {
                if !ALLOW_LIST
                    .iter()
                    .any(|(file, allowed, _)| *file == rel && *allowed == path)
                {
                    scan.by_file.entry(rel.to_string()).or_default().insert(path);
                }
            } else if !ALLOW_LIST
                .iter()
                .any(|(file, path, _)| *file == rel && *path == "<non-literal>")
            {
                let snippet = call.lines().next().unwrap_or("").trim();
                scan.problems.push(format!(
                    "{rel}: POST mount with a non-literal path ({snippet}) - add this mount to the list"
                ));
            }
        }
        from = end;
    }
    // `.nest(` / `.nest_service(` mounts hide their POST paths behind
    // a nested router: fail unless allow-listed for this file.
    let mut nest_from = 0;
    while nest_from < text.len() {
        let rest = &text[nest_from..];
        let next = [".nest_service(", ".nest("]
            .iter()
            .filter_map(|needle| rest.find(needle).map(|off| (off, *needle)))
            .min_by_key(|(off, _)| *off);
        let Some((off, needle)) = next else { break };
        let start = nest_from + off;
        if !in_comment(text, start)
            && !ALLOW_LIST
                .iter()
                .any(|(file, path, _)| *file == rel && path.starts_with(".nest"))
        {
            let line_end = text[start..].find('\n').map_or(text.len(), |n| start + n);
            scan.problems.push(format!(
                "{rel}: {needle} mount ({}) - add this mount to the list",
                text[start..line_end].trim()
            ));
        }
        nest_from = start + needle.len();
    }
}

/// Whether `offset` sits after a `//` on the same line (a comment, e.g.
/// a doc example), so a commented-out mount is not scanned.
fn in_comment(text: &str, offset: usize) -> bool {
    let line_start = text[..offset].rfind('\n').map_or(0, |n| n + 1);
    text[line_start..offset].contains("//")
}

/// A `.route(...)` call that mounts a POST: `post(`, `any(`, `on(`,
/// `route_service(`, `post_service(` or `gated_post!(...)` in its text.
fn is_post_mount(call: &str) -> bool {
    call.contains("gated_post!")
        || call.contains("route_service(")
        || call.contains("post_service(")
        || has_word_call(call, "post")
        || has_word_call(call, "any")
        || has_word_call(call, "on")
}

/// `name(` with a non-identifier character before it (so `format.route()`
/// and `option(` do not count as `on(`).
fn has_word_call(text: &str, name: &str) -> bool {
    let needle = format!("{name}(");
    let mut from = 0;
    while let Some(off) = text[from..].find(&needle) {
        let start = from + off;
        if start == 0 || !text.as_bytes()[start - 1].is_ascii_alphanumeric() && text.as_bytes()[start - 1] != b'_' {
            return true;
        }
        from = start + needle.len();
    }
    false
}

/// The first argument of a `.route(...)` call, when it is a string
/// literal: the quoted text right after the opening parenthesis.
fn first_argument(call: &str) -> Option<String> {
    let after = call.strip_prefix(".route(")?;
    let after = after.trim_start();
    if !after.starts_with('"') {
        return None;
    }
    let rest = &after[1..];
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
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

#[tokio::test]
async fn every_post_route_is_gated_or_ungated_as_listed() {
    // Completeness first: the list must name exactly the POST mounts the
    // source mounts, so a new mount cannot slip past unlisted.
    let listed: BTreeSet<String> = CASES.iter().map(|case| case.path.to_owned()).collect();
    assert_eq!(listed.len(), CASES.len(), "duplicate path in the coverage list");
    let scan = mounted_post_paths();
    assert!(
        scan.problems.is_empty(),
        "unlisted POST mounts in the source scan: {}",
        scan.problems.join("; ")
    );
    let mounted: BTreeSet<String> = scan.by_file.values().flatten().cloned().collect();
    let missing: Vec<_> = mounted.difference(&listed).collect();
    let extra: Vec<_> = listed.difference(&mounted).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "POST mount list is incomplete: missing from the list {missing:?}, listed but not mounted {extra:?}"
    );
    // The routers merged into the app: their POST paths (none for the
    // GET-only routers) are exactly what the scan found in their files
    // and are in the probe list.
    for (file, paths) in MERGED_ROUTERS {
        let found: BTreeSet<String> = scan
            .by_file
            .get(*file)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .collect();
        let want: BTreeSet<String> = paths.iter().map(ToString::to_string).collect();
        assert_eq!(
            found, want,
            "merged router {file} mounts POST paths {found:?}, expected {want:?}"
        );
        for path in *paths {
            assert!(
                listed.contains(*path),
                "merged router {file} POST path {path} is not in CASES"
            );
        }
    }

    let drain = DrainState::new();
    let carried = drain.clone();
    let server = TestServer::start_with(&["A"], vec![fake_backend("A") as Arc<dyn ReplicaBackend>], move |cfg| {
        cfg.drain = Arc::new(carried);
        cfg.queue_beat = Duration::from_secs(1);
        cfg.trace_timeout = Duration::from_millis(500);
        cfg.live.totals = Some(TotalsRegistry::default());
        cfg.live.monitor = Some(Arc::new(StubHub));
        // The services-only /v1/embeddings mount exists only with a booked service.
        cfg.service_names = vec!["A".to_string()];
        // ... and /v1/audio/transcriptions only with an asr service.
        cfg.asr_names = vec!["A".to_string()];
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
