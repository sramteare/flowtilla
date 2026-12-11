//! TM4 (lane F): the `POST /api/pricing` and `POST /api/totals-reset` routes
//! on the LIVE state (basalt @ 0db0a4faa serve/handler.py 705-730, 731-744):
//! the routes never re-read the file - the one owner task holds the state.
//! Every expected answer is a golden of `gen.py` (the handler's own blocks over
//! a scripted state), compared byte for byte - key order and float reprs
//! included. The routes are driven through a real server (`TcpListener` on
//! port 0) and a plain HTTP client, so the concurrency and the reset race ride
//! real connections.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod totals_tm4 {

    use std::fs;
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    use flowtilla_server::routes::pricing::router;
    use flowtilla_server::telemetry::totals::{CliPrices, RequestAdds, TotalsHandle, TotalsOwner, TotalsState};
    use serde_json::Value;

    const NOW: i64 = 1_700_000_000;

    fn goldens() -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_tm4/goldens.json");
        serde_json::from_str(&fs::read_to_string(path).expect("goldens.json is readable")).expect("valid JSON")
    }

    fn is_int_kind(n: &serde_json::Number) -> bool {
        n.is_i64() || n.is_u64()
    }

    fn py_eq(a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::Object(x), Value::Object(y)) => {
                x.len() == y.len()
                    && x.iter()
                        .zip(y.iter())
                        .all(|((k1, v1), (k2, v2))| k1 == k2 && py_eq(v1, v2))
            }
            (Value::Array(x), Value::Array(y)) => {
                x.len() == y.len() && x.iter().zip(y.iter()).all(|(u, v)| py_eq(u, v))
            }
            (Value::Number(x), Value::Number(y)) => {
                is_int_kind(x) == is_int_kind(y)
                    && if is_int_kind(x) {
                        x.to_string() == y.to_string()
                    } else {
                        x.as_f64().expect("float").to_bits() == y.as_f64().expect("float").to_bits()
                    }
            }
            (Value::String(x), Value::String(y)) => x == y,
            (Value::Bool(x), Value::Bool(y)) => x == y,
            (Value::Null, Value::Null) => true,
            _ => false,
        }
    }

    fn tmp_subdir(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch dir is creatable");
        dir
    }

    /// The golden's `cli`: the four pricing flags, each its command-line value
    /// or null for a flag that was not given (gen.py `apply_cli`, mirroring
    /// basalt @ 0db0a4faa serve/server.py 791-794 and serve/config.py 418-422).
    fn cli_prices(value: &Value) -> CliPrices {
        let given = |flag: &str| value.get(flag).and_then(Value::as_f64);
        CliPrices {
            cost_in: given("cost_in"),
            cost_out: given("cost_out"),
            cost_cache_write: given("cost_cache_write"),
            cost_cache_hit: given("cost_cache_hit"),
        }
    }

    /// One POST over a real connection: the answer's status and body. The
    /// client rides a blocking thread (the workspace's tokio carries no
    /// `io-util`, and the conformance runner's client is a blocking socket
    /// too); the bound fails the test - a timeout never makes a read succeed.
    async fn post_to(port: u16, path: &str, body: Vec<u8>) -> (u16, String) {
        let path = path.to_string();
        let answer = tokio::time::timeout(
            Duration::from_secs(30),
            tokio::task::spawn_blocking(move || post_blocking(port, &path, &body)),
        )
        .await
        .expect("the POST is not slow");
        answer.expect("the blocking task runs")
    }

    fn post_blocking(port: u16, path: &str, body: &[u8]) -> (u16, String) {
        use std::io::{Read, Write};
        use std::net::TcpStream;
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the listener is up");
        let head = format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\
             Content-Length: {len}\r\nConnection: close\r\n\r\n",
            len = body.len()
        );
        stream.write_all(head.as_bytes()).expect("the head is written");
        // The 413 route answers before the body is read and closes: a body
        // write that races that close is not an error here - the answer on
        // the wire is what the test asserts.
        let _ = stream.write_all(body);
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the answer arrives");
        let text = String::from_utf8(raw).expect("the answer is UTF-8");
        let (head, body) = text.split_once("\r\n\r\n").expect("the answer has a header block");
        let status = head
            .split_whitespace()
            .nth(1)
            .expect("a status line")
            .parse::<u16>()
            .expect("a status number");
        (status, body.to_string())
    }

    /// The router on a real server on port 0; dropped at the end of the test.
    struct Server {
        port: u16,
        shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    }

    impl Server {
        async fn start(app: axum::Router) -> Self {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("a port is free");
            let port = listener.local_addr().expect("the address is known").port();
            let (shutdown, stopped) = tokio::sync::oneshot::channel();
            tokio::spawn(async move {
                axum::serve(listener, app)
                    .with_graceful_shutdown(async move {
                        let _ = stopped.await;
                    })
                    .await
                    .expect("the server serves");
            });
            Self {
                port,
                shutdown: Some(shutdown),
            }
        }

        async fn post(&self, path: &str, body: Vec<u8>) -> (u16, String) {
            post_to(self.port, path, body).await
        }
    }

    impl Drop for Server {
        fn drop(&mut self) {
            if let Some(shutdown) = self.shutdown.take() {
                let _ = shutdown.send(());
            }
        }
    }

    fn fresh_handle() -> TotalsHandle {
        TotalsOwner::spawn(TotalsState::load(None, NOW, &CliPrices::default()))
    }

    #[test]
    fn the_owner_saves_on_the_blocking_pool() {
        // The owner task must not do file I/O on a runtime thread: the three
        // operations that save go through `tokio::task::spawn_blocking` and the
        // owner awaits each one before the next message, so the saves stay in
        // order (the pattern of crates/flowtilla-router/src/actor/core_task.rs
        // 739, and of this crate's routes/gates.rs 470).
        //
        // WHY THIS IS STRUCTURAL AND NOT BEHAVIOURAL: a test cannot make the
        // save block. `totals_write_file` creates a TEMP file in the directory
        // and renames it onto the path (basalt @ 0db0a4faa serve/totals.py
        // 84-90), so a FIFO standing at the path is never opened for writing -
        // the rename just replaces it - and no seam holds the write. And with
        // ordered saves a blocking save would stop a snapshot anyway, so the
        // first shape the review asked for cannot hold. The structure is what a
        // test can pin; the ordering itself is pinned behaviourally by
        // `the_routes_answer_what_the_python_handler_answers` and
        // `fifty_concurrent_pricing_posts_end_with_one_request_s_prices`.
        let source = include_str!("../src/telemetry/totals.rs");
        let start = source
            .find("async fn on_pool")
            .expect("the owner's pool helper is in the source");
        let end = source[start..]
            .find("pub struct TotalsHandle {")
            .map_or(source.len(), |at| start + at);
        let owner = &source[start..end];
        assert!(
            owner.contains("spawn_blocking"),
            "the owner's saves do not go through tokio::task::spawn_blocking"
        );
        assert!(
            owner.contains("rx.recv()"),
            "the owner still takes one message at a time"
        );
        let handed = owner.matches("on_pool(&mut state,").count();
        assert!(
            handed >= 3,
            "the three saving operations hand the state to the pool, found {handed}"
        );
        let pooled = owner.find("spawn_blocking").expect("the pool call stands");
        let sends = owner.matches("reply.send").count();
        assert!(sends >= 4, "the owner answers its four operations, found {sends}");
        for (at, _) in owner.match_indices("reply.send") {
            assert!(
                at > pooled,
                "a reply at byte {at} goes out before the owner's save at byte {pooled}"
            );
        }
    }

    #[tokio::test]
    async fn the_routes_answer_what_the_python_handler_answers() {
        // The goldens of gen.py: the handler's own blocks (serve/handler.py
        // 705-730) over a scripted state. The reply text must equal the
        // recorded `json.dumps` byte for byte - the key order and the float
        // reprs included - and every file the ops leave behind must equal the
        // recorded bytes (the RAW cache rates, service.py 335-336).
        let g = goldens();
        let cases = g["routes"].as_array().expect("routes is a list");
        assert!(cases.len() >= 6, "the route goldens are empty: {}", cases.len());
        let dir = tmp_subdir("totals_tm4_routes");
        for case in cases {
            let name = case["name"].as_str().expect("a case name");
            let case_dir = dir.join(name);
            let _ = fs::remove_dir_all(&case_dir);
            fs::create_dir_all(&case_dir).expect("the scratch dir is creatable");
            let path = case["path"].as_str().map(|p| case_dir.join(p));
            if let (Some(path), Some(text)) = (path.as_ref(), case["file"].as_str()) {
                fs::write(path, text).expect("writable");
            }
            let cli = cli_prices(&case["cli"]);
            let state = TotalsState::load(path.clone(), case["now"].as_i64().expect("a start time"), &cli);
            let handle = TotalsOwner::spawn(state);
            let server = Server::start(router(handle.clone())).await;
            for step in case["steps"].as_array().expect("steps is a list") {
                match step["op"].as_str().expect("an op name") {
                    "pricing" => {
                        let body = serde_json::to_vec(&step["body"]).expect("the body is JSON");
                        let (status, answer) = server.post("/api/pricing", body).await;
                        assert_eq!(
                            status,
                            u16::try_from(step["status"].as_u64().expect("a status")).expect("a status fits"),
                            "the {name} pricing status: {answer}"
                        );
                        assert_eq!(
                            answer,
                            step["reply"].as_str().expect("the recorded reply"),
                            "the {name} pricing answer"
                        );
                        if let Some(want) = step["file"].as_str() {
                            let got = fs::read(path.as_ref().expect("the case has a file")).expect("written");
                            assert_eq!(
                                String::from_utf8(got).expect("utf-8"),
                                want,
                                "the {name} file after the pricing op"
                            );
                        }
                    }
                    "add" => {
                        let adds = step["adds"].as_object().expect("the adds are a dict");
                        let request = RequestAdds {
                            prompt: adds["prompt"].clone(),
                            reused: adds["reused"].clone(),
                            written: adds["written"].clone(),
                            prompt_ms: adds["prompt_ms"].clone(),
                            decode_ms: adds["decode_ms"].clone(),
                        };
                        handle.add_request(request).await.expect("the owner answers the add");
                        if let Some(want) = step["file"].as_str() {
                            let got = fs::read(path.as_ref().expect("the case has a file")).expect("written");
                            assert_eq!(
                                String::from_utf8(got).expect("utf-8"),
                                want,
                                "the {name} file after the add"
                            );
                        }
                    }
                    "overwrite" => {
                        fs::write(
                            path.as_ref().expect("the case has a file"),
                            step["text"].as_str().expect("the text"),
                        )
                        .expect("writable");
                    }
                    other => panic!("unknown route op {other}"),
                }
            }
        }
    }

    #[tokio::test]
    async fn the_pricing_refusals_are_the_python_sentences() {
        // The goldens of gen.py: the ValueError sentences of
        // serve/handler.py 710-719 through the 400 arm (863-867), in the
        // field order the handler walks them.
        let g = goldens();
        let cases = g["refusals"].as_array().expect("refusals is a list");
        assert!(cases.len() >= 6, "the refusal goldens are empty: {}", cases.len());
        let server = Server::start(router(fresh_handle())).await;
        for case in cases {
            let body = serde_json::to_vec(&case["body"]).expect("the body is JSON");
            let (status, answer) = server.post("/api/pricing", body).await;
            assert_eq!(status, 400, "the refusal is a 400: {answer}");
            let message = case["message"].as_str().expect("the recorded message");
            assert_eq!(
                answer,
                format!("{{\"error\": {{\"type\": \"invalid_request_error\", \"message\": \"{message}\"}}}}"),
                "the refusal body of {case:?}"
            );
        }
    }

    /// The serde_json sentences for the four literals - the Rust side of the
    /// recorded difference (the golden carries the Python side; the generator
    /// only runs Python, so the Rust text is pinned here).
    fn serde_refusal(name: &str) -> &'static str {
        match name {
            "nan" => "expected value at line 1 column 28",
            "infinity" => "expected value at line 1 column 29",
            "negative_infinity" => "invalid number at line 1 column 35",
            "exp_overflow" => "number out of range at line 1 column 36",
            other => panic!("unknown rust_differs case {other}"),
        }
    }

    #[tokio::test]
    async fn the_body_literals_serde_json_refuses_keep_the_400() {
        // Python's json.loads reads NaN/Infinity/1e400 and the handler refuses
        // the non-finite price (serve/handler.py 715-716); serde_json refuses
        // the literal first. The 400 and the error shape are the same, the
        // sentence differs - the rust_differs cases of gen.py, listed and
        // pinned here.
        let g = goldens();
        let cases = g["body_rust_differs"].as_array().expect("body_rust_differs is a list");
        assert!(
            cases.len() >= 4,
            "the rust_differs body cases are empty: {}",
            cases.len()
        );
        let server = Server::start(router(fresh_handle())).await;
        for case in cases {
            let name = case["name"].as_str().expect("a case name");
            let body = case["body"].as_str().expect("the body text").as_bytes().to_vec();
            let (status, answer) = server.post("/api/pricing", body).await;
            assert_eq!(status, 400, "the {name} body keeps the 400: {answer}");
            let payload: Value = serde_json::from_str(&answer).expect("JSON");
            assert_eq!(payload["error"]["type"], "invalid_request_error", "{answer}");
            let message = payload["error"]["message"].as_str().expect("a message");
            let python = case["python_message"].as_str().expect("the recorded message");
            assert_ne!(
                message, python,
                "the {name} message is the recorded difference: {case:?}"
            );
            assert_eq!(message, serde_refusal(name), "the {name} serde sentence");
        }
    }

    #[tokio::test]
    async fn fifty_concurrent_pricing_posts_end_with_one_request_s_prices() {
        // One owner task, one op per POST (the Python's status_lock,
        // serve/handler.py 721-728): no two requests interleave inside a
        // pricing write, so every reply shows its own request's prices and the
        // state that stands afterwards is one request's pair, in and out
        // together.
        let handle = fresh_handle();
        let server = Server::start(router(handle)).await;
        let port = server.port;
        let mut tasks = Vec::new();
        for i in 1u32..=50 {
            let body = serde_json::json!({
                "cost_input_per_million": f64::from(i),
                "cost_output_per_million": f64::from(i * 2),
            })
            .to_string()
            .into_bytes();
            tasks.push(tokio::spawn(async move { post_to(port, "/api/pricing", body).await }));
        }
        for (index, task) in tasks.into_iter().enumerate() {
            let i = u32::try_from(index).expect("an index fits") + 1;
            let (status, answer) = task.await.expect("the task answers");
            assert_eq!(status, 200, "every POST answers: {answer}");
            let payload: Value = serde_json::from_str(&answer).expect("JSON");
            assert_eq!(
                payload["totals"]["cost_input_per_million"].as_f64(),
                Some(f64::from(i)),
                "reply {i} shows its own input price: {answer}"
            );
            assert_eq!(
                payload["totals"]["cost_output_per_million"].as_f64(),
                Some(f64::from(i * 2)),
                "reply {i} shows its own output price: {answer}"
            );
        }
        let (status, answer) = post_to(port, "/api/pricing", b"{}".to_vec()).await;
        assert_eq!(status, 200, "the settling POST answers: {answer}");
        let payload: Value = serde_json::from_str(&answer).expect("JSON");
        let got_in = payload["totals"]["cost_input_per_million"].as_f64().expect("a price");
        let got_out = payload["totals"]["cost_output_per_million"].as_f64().expect("a price");
        assert!(
            (1.0..=50.0).contains(&got_in) && (got_out - got_in * 2.0).abs() <= f64::EPSILON,
            "the state after the race is one request's pair: in {got_in}, out {got_out}"
        );
    }

    #[tokio::test]
    async fn a_pricing_post_racing_a_reset_never_brings_back_the_pre_reset_counters() {
        // The owner serialises the ops (the Python's status_lock over
        // serve/handler.py 721-743): whenever a pricing POST lands against
        // the reset, the state it saves is the post-reset one - the pre-reset
        // counters never come back, in the answer or on disk.
        let dir = tmp_subdir("totals_tm4_race");
        let path = dir.join("race.totals.json");
        fs::write(
            &path,
            br#"{"since": 1700000000, "requests": 5, "prompt": 1000, "reused": 250, "written": 40, "prompt_ms": 12.5, "decode_ms": 7.25}"#,
        )
        .expect("writable");
        let handle = TotalsOwner::spawn(TotalsState::load(Some(path.clone()), NOW, &CliPrices::default()));
        let server = Server::start(router(handle)).await;
        let port = server.port;
        let mut tasks = vec![tokio::spawn(async move {
            post_to(port, "/api/totals-reset", b"{}".to_vec()).await
        })];
        for i in 0..20u32 {
            let body = serde_json::json!({"cost_input_per_million": 1.0 + f64::from(i)})
                .to_string()
                .into_bytes();
            tasks.push(tokio::spawn(async move { post_to(port, "/api/pricing", body).await }));
        }
        for task in tasks {
            let (status, answer) = task.await.expect("the task answers");
            assert_eq!(status, 200, "every racer answers: {answer}");
        }
        let (status, answer) = post_to(port, "/api/pricing", b"{}".to_vec()).await;
        assert_eq!(status, 200, "the settling POST answers: {answer}");
        let payload: Value = serde_json::from_str(&answer).expect("JSON");
        assert_eq!(
            payload["totals"]["requests"],
            Value::from(0),
            "requests stayed zeroed: {answer}"
        );
        assert_eq!(
            payload["totals"]["prompt"],
            Value::from(0),
            "prompt stayed zeroed: {answer}"
        );
        assert!(
            py_eq(&payload["totals"]["prompt_ms"], &Value::from(0.0)),
            "the ms counters kept their float zero: {answer}"
        );
        let file: Value = serde_json::from_slice(&fs::read(&path).expect("the file")).expect("JSON");
        assert_eq!(file["requests"], Value::from(0), "the file kept the zeros");
        assert_eq!(file["prompt"], Value::from(0), "the file kept the zeros");
    }

    #[tokio::test]
    async fn pricing_refuses_a_negative_price_with_the_python_sentence() {
        let server = Server::start(router(fresh_handle())).await;
        let (status, body) = server
            .post("/api/pricing", br#"{"cost_output_per_million": -1}"#.to_vec())
            .await;
        assert_eq!(status, 400);
        assert_eq!(
            body,
            "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \
         \"cost_output_per_million: a non-negative number or null\"}}"
        );
    }

    #[tokio::test]
    async fn pricing_refuses_bad_json_and_a_non_object() {
        let server = Server::start(router(fresh_handle())).await;
        let (status, body) = server
            .post("/api/pricing", br#"{"cost_input_per_million": "#.to_vec())
            .await;
        assert_eq!(status, 400);
        let payload: Value = serde_json::from_str(&body).expect("JSON");
        assert_eq!(payload["error"]["type"], "invalid_request_error", "{body}");
        let (status, body) = server.post("/api/pricing", b"[1, 2]".to_vec()).await;
        assert_eq!(status, 400);
        assert_eq!(
            body,
            "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"send a JSON object\"}}"
        );
    }

    #[tokio::test]
    async fn pricing_refuses_an_oversize_body_like_the_control_routes() {
        // The 413 of `_body(CONTROL_BODY_MAX)` (handler.py 46, 290-292).
        let server = Server::start(router(fresh_handle())).await;
        let big = vec![b'a'; (64 << 10) + 1];
        let (status, body) = server.post("/api/pricing", big).await;
        assert_eq!(status, 413);
        assert_eq!(
            body,
            "{\"error\": {\"type\": \"invalid_request_error\", \"message\": \"the request body is larger than 64 KiB\"}}"
        );
    }

    #[tokio::test]
    async fn totals_reset_without_a_configured_file_is_the_python_s_400() {
        // handler.py 733-735: the BARE {"error": {"message": ...}} body.
        let server = Server::start(router(fresh_handle())).await;
        let (status, body) = server.post("/api/totals-reset", b"{}".to_vec()).await;
        assert_eq!(status, 400);
        assert_eq!(body, "{\"error\": {\"message\": \"no totals file configured\"}}");
    }

    #[tokio::test]
    async fn totals_reset_shares_the_control_body_rules() {
        // The body is parsed for EVERY control route before the route runs
        // (handler.py 657-660): a broken body is a 400 even on /api/totals-reset.
        let dir = tmp_subdir("totals_tm4_route_reset_body");
        let path = dir.join("app.totals.json");
        fs::write(&path, "{\"prompt\": 9}").expect("writable");
        let handle = TotalsOwner::spawn(TotalsState::load(Some(path.clone()), NOW, &CliPrices::default()));
        let server = Server::start(router(handle)).await;
        let (status, _) = server.post("/api/totals-reset", b"{".to_vec()).await;
        assert_eq!(status, 400, "a broken body is refused before the reset runs");
        assert!(path.is_file(), "and the reset did not run");
    }

    #[tokio::test]
    async fn python_reads_back_the_files_the_routes_wrote() {
        // The route-written files go under a fixed CARGO_TARGET_TMPDIR dir;
        // check_rust_files.py runs the REAL totals_load_file over them and the
        // recorded result is compared here.
        let dir = tmp_subdir("totals_tm4_route_readback");
        let path = dir.join("app.totals.json");
        fs::write(&path, "{\"since\": 1, \"prompt\": 3}").expect("writable");
        let handle = TotalsOwner::spawn(TotalsState::load(Some(path.clone()), NOW, &CliPrices::default()));
        let server = Server::start(router(handle)).await;
        let (status, _) = server
            .post("/api/pricing", br#"{"cost_input_per_million": 1.5}"#.to_vec())
            .await;
        assert_eq!(status, 200);
        let (status, _) = server.post("/api/totals-reset", b"{}".to_vec()).await;
        assert_eq!(status, 200);

        let golden_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_tm4/rust_readback.json");
        let golden: Value =
            serde_json::from_str(&fs::read_to_string(golden_path).expect("run check_rust_files.py first"))
                .expect("valid JSON");
        for name in ["app.totals.json", "app.totals.prev.json"] {
            let file = dir.join(name);
            let mut got = flowtilla_server::telemetry::totals::totals_load_file(&file);
            let key = format!("totals_tm4_route_readback/{name}");
            let want = golden
                .get(&key)
                .unwrap_or_else(|| panic!("rust_readback.json has no {key} - run check_rust_files.py"))
                .clone();
            let Value::Object(map) = want else {
                panic!("the readback golden for {key} is not a dict: {want}")
            };
            let mut want = map;
            // `since` is the wall clock (int(started_at) at reset, the file's own
            // value at the pricing save): the kind and presence are the property,
            // the value stands for "now" and the golden pins a different "now".
            let got_since = got.remove("since").expect("the file carries since");
            let want_since = want.remove("since").expect("the golden carries since");
            assert!(
                is_int_kind(got_since.as_number().expect("a number")),
                "{key}: since is an int like the Python's int(started_at)"
            );
            assert!(
                is_int_kind(want_since.as_number().expect("a number")),
                "{key}: Python read it back as an int too"
            );
            assert!(
                py_eq(&Value::Object(got.clone()), &Value::Object(want.clone())),
                "Python and Rust read {key} differently:\n rust   {got:?}\n python {want:?}"
            );
        }
    }
}
