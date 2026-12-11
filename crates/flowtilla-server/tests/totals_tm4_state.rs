//! TM4 (lane F): `TotalsState` - the live totals the Python's `Service` keeps
//! in memory (basalt @ 0db0a4faa serve/service.py 251-262): the start-up read
//! (`load_totals`, 295-325), the save with the once-only `_totals_broken` stop
//! (326-345) and the handler's reset block (serve/handler.py 731-744). The
//! route answers live in `totals_tm4_route.rs`. Goldens from `gen.py`, never
//! hand-typed.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod totals_tm4 {

    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::{Path, PathBuf};
    use std::time::{Duration, SystemTime};

    use flowtilla_server::telemetry::totals::{CliPrices, TotalsState};
    use serde_json::{Map, Value};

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

    fn expect_map(value: &Value) -> Map<String, Value> {
        if let Value::Object(map) = value {
            return map.clone();
        }
        panic!("the golden is a dict, found {value}")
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
        let map = expect_map(value);
        let given = |flag: &str| map.get(flag).and_then(Value::as_f64);
        CliPrices {
            cost_in: given("cost_in"),
            cost_out: given("cost_out"),
            cost_cache_write: given("cost_cache_write"),
            cost_cache_hit: given("cost_cache_hit"),
        }
    }

    #[test]
    fn the_start_up_load_matches_the_python_state() {
        // load_totals (basalt @ 0db0a4faa serve/service.py 295-325): the saved
        // file merged into the fresh state, `since` moved back to the saved one,
        // and the prices the file carries for the fields the CLI did not set.
        let g = goldens();
        let cases = g["state_load"].as_array().expect("state_load is a list");
        assert!(cases.len() >= 9, "the state_load goldens are empty: {}", cases.len());
        let dir = tmp_subdir("totals_tm4_state_load");
        for case in cases {
            let name = case["name"].as_str().expect("a case name");
            let now = case["now"].as_i64().expect("a start time");
            let cli = cli_prices(&case["cli"]);
            let path = dir.join(format!("{name}.json"));
            fs::write(&path, case["file"].as_str().expect("the file text")).expect("writable");
            let state = TotalsState::load(Some(path), now, &cli);
            let want = expect_map(&case["snapshot"]);
            let got = state.snapshot();
            assert!(
                py_eq(&Value::Object(got.clone()), &Value::Object(want.clone())),
                "load({name}) snapshot:\n rust   {got:?}\n python {want:?}"
            );
            let want_prices = case["prices"].as_array().expect("prices is a list");
            let got_prices = state.prices();
            for (slot, want) in got_prices.iter().zip(want_prices) {
                match slot {
                    None => assert!(
                        want.is_null(),
                        "load({name}): Rust left a price the Python set to {want}"
                    ),
                    Some(value) => {
                        assert!(!want.is_null(), "load({name}): Rust set {value}, the Python left None");
                        assert_eq!(
                            value.to_bits(),
                            want.as_f64().expect("a price is a number").to_bits(),
                            "load({name}) price"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_load_never_writes_the_file() {
        // The start-up read is a read. The Python's `load_totals` opens the file
        // and never writes it (basalt @ 0db0a4faa serve/service.py 295-325; only
        // `_save_totals`, 326-345, writes), so a Rust `load` that saved would
        // move the file's mtime even when the bytes came out the same - and the
        // atomic writer's rename always moves it. The fixture stands at an old
        // mtime on purpose: a rewrite cannot hide behind a fresh timestamp.
        let g = goldens();
        let cases = g["state_load"].as_array().expect("state_load is a list");
        let case = cases
            .iter()
            .find(|entry| entry["name"].as_str() == Some("good_file"))
            .expect("the good_file case");
        let dir = tmp_subdir("totals_tm4_load_no_write");
        let path = dir.join("totals.json");
        fs::write(&path, case["file"].as_str().expect("the file text")).expect("writable");
        // An old timestamp, seven seconds off the round one: clippy's
        // `duration_suboptimal_units` asks for a larger unit when the seconds
        // are a whole number of them, and 25000000 minutes reads worse than a
        // timestamp does.
        let old = SystemTime::UNIX_EPOCH + Duration::from_secs(1_500_000_007);
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .expect("the fixture is openable")
            .set_modified(old)
            .expect("the mtime is settable");
        let before = fs::read(&path).expect("readable");
        assert_eq!(
            fs::metadata(&path).expect("metadata").modified().expect("an mtime"),
            old,
            "the fixture stands at the old mtime before the load"
        );
        let state = TotalsState::load(Some(path.clone()), 1_700_000_000, &cli_prices(&case["cli"]));
        let want = expect_map(&case["snapshot"]);
        let got = state.snapshot();
        assert!(
            py_eq(&Value::Object(got.clone()), &Value::Object(want.clone())),
            "the load really read the file - without this the checks below could\n\
             pass on a load that does nothing: rust {got:?}, python {want:?}"
        );
        assert_eq!(
            fs::read(&path).expect("readable"),
            before,
            "the load rewrote the file's bytes"
        );
        assert_eq!(
            fs::metadata(&path).expect("metadata").modified().expect("an mtime"),
            old,
            "the load rewrote the file: its mtime moved"
        );
    }

    #[test]
    fn a_non_finite_counter_does_not_wipe_the_file() {
        // Python's `json` reads NaN/Infinity/-Infinity/1e400, so `load_totals`
        // gets a NON-EMPTY dict and keeps every finite counter while the merge
        // skips the bad one (basalt @ 0db0a4faa serve/service.py 295-325 with
        // serve/totals.py 42-53 and 55-70). A reader that calls such a file
        // broken answers a first start, and its next save zeroes the counters
        // the Python kept. Each golden records the Python's state after the load
        // and the bytes its next save writes from that state.
        let g = goldens();
        let cases = g["broken_load"].as_array().expect("broken_load is a list");
        assert!(cases.len() >= 5, "the broken_load goldens are empty: {}", cases.len());
        let dir = tmp_subdir("totals_tm4_broken_load");
        for case in cases {
            let name = case["name"].as_str().expect("a case name");
            let path = dir.join(format!("{name}.json"));
            fs::write(&path, case["file"].as_str().expect("the file text")).expect("writable");
            let now = case["now"].as_i64().expect("a start time");
            let mut state = TotalsState::load(Some(path.clone()), now, &cli_prices(&case["cli"]));
            let want = expect_map(&case["snapshot"]);
            let got = state.snapshot();
            assert!(
                py_eq(&Value::Object(got.clone()), &Value::Object(want.clone())),
                "load({name}) must keep the finite counters: rust {got:?}, python {want:?}"
            );
            let want_prices = case["prices"].as_array().expect("prices is a list");
            for (slot, want_price) in state.prices().iter().zip(want_prices) {
                match slot {
                    None => assert!(
                        want_price.is_null(),
                        "load({name}): Rust set a price the Python left None"
                    ),
                    Some(value) => {
                        assert!(
                            !want_price.is_null(),
                            "load({name}): Rust left a price the Python set to {want_price}"
                        );
                        assert_eq!(
                            value.to_bits(),
                            want_price.as_f64().expect("a price is a number").to_bits(),
                            "load({name}) price"
                        );
                    }
                }
            }
            state.save();
            let want_bytes = case["file_after"].as_str().expect("the saved text");
            assert_eq!(
                fs::read(&path).expect("readable"),
                want_bytes.as_bytes(),
                "the save after load({name}) must write the Python's bytes"
            );
        }
    }

    #[test]
    fn a_reset_zeroes_the_counters_requests_and_since() {
        // The handler's reset block (basalt @ 0db0a4faa serve/handler.py
        // 731-744): the move, the zeroed counters (the int/float kinds of 739),
        // `requests_done = 0`, `since` the fresh start, the save - and the
        // `.prev.json` the answer names.
        let g = goldens();
        let cases = g["reset_zeroes"].as_array().expect("reset_zeroes is a list");
        assert!(!cases.is_empty(), "the reset_zeroes goldens are empty");
        let dir = tmp_subdir("totals_tm4_reset_zeroes");
        for case in cases {
            let name = case["name"].as_str().expect("a case name");
            let path = dir.join(format!("{name}.json"));
            fs::write(&path, case["file_before"].as_str().expect("the file text")).expect("writable");
            let mut state = TotalsState::load(Some(path.clone()), 1_600_000_000, &CliPrices::default());
            // The `since` the load brought in - the golden file's own timestamp,
            // moved back by the merge. The reset must REPLACE it with the fresh
            // start's, so this is the value the assertion below must not keep.
            let loaded_since = state.snapshot()["since"].as_i64().expect("the load keeps a since");
            let prices = expect_map(&case["prices_set"]);
            let reply = state
                .set_prices(&Value::Object(prices))
                .expect("the prices of the case are good");
            assert_eq!(reply["status"], Value::from("ok"), "set_prices answered {reply}");
            let now = i64::try_from(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_secs()),
            )
            .expect("the clock is past the epoch");
            let reset = state.reset(now).expect("a configured file resets");
            let Value::Object(reply) = &reset else {
                panic!("the reset answers a dict, found {reset}")
            };
            let want_keys: Vec<&str> = case["reset_reply_keys"]
                .as_array()
                .expect("the reply keys")
                .iter()
                .map(|k| k.as_str().expect("a key"))
                .collect();
            assert_eq!(
                reply.keys().map(String::as_str).collect::<Vec<_>>(),
                want_keys,
                "the reset answer carries the Python's keys in order"
            );
            assert_eq!(reset["status"], Value::from("reset"));
            let prev = dir.join(format!("{name}.prev.json"));
            assert_eq!(
                reset["previous"],
                Value::from(prev.to_str().expect("utf-8")),
                "the answer names the .prev.json it moved to (handler.py 743)"
            );
            // The fresh file on disk: the golden's dict, `since` standing for
            // the reset's own `time.time()` (no golden can pin the wall clock).
            let got: Value = serde_json::from_slice(&fs::read(&path).expect("the fresh file")).expect("JSON");
            let mut got = expect_map(&got);
            let mut want = expect_map(&case["file_after"]);
            let got_since = got.remove("since").expect("the file carries since");
            let want_since = want.remove("since").expect("the golden carries since");
            assert!(
                is_int_kind(got_since.as_number().expect("a number")),
                "since is int(started_at) (handler.py 741)"
            );
            assert!(
                is_int_kind(want_since.as_number().expect("a number")),
                "Python read it back as an int too"
            );
            // The reset's `since` is the fresh start's `int(time.time())`
            // (handler.py 741) - the `now` this test passed in - and NOT the
            // value the load brought in from the file. Checking only the type
            // lets a reset that leaves `since` untouched pass.
            assert_ne!(
                now, loaded_since,
                "the fixture: the reset's now must differ from the loaded since, or the test proves nothing"
            );
            assert_eq!(
                got_since.as_i64(),
                Some(now),
                "the fresh file's since is the reset's now {now}, not the loaded {loaded_since}"
            );
            assert_ne!(
                got_since.as_i64(),
                Some(loaded_since),
                "the reset left the loaded since in place"
            );
            assert!(
                py_eq(&Value::Object(got.clone()), &Value::Object(want.clone())),
                "reset({name}) wrote {got:?}, the Python wrote {want:?}"
            );
            // And the live state itself: zeroed, the way the next answer reads it.
            let snap = state.snapshot();
            assert_eq!(snap["requests"], Value::from(0), "requests_done is 0 (handler.py 740)");
            assert_eq!(
                snap["prompt"],
                Value::from(0),
                "the counters are the INT zeros (handler.py 739)"
            );
            assert!(
                py_eq(&snap["prompt_ms"], &Value::from(0.0)),
                "the ms counters are the FLOAT zeros (handler.py 739)"
            );
            assert_eq!(
                snap["since"],
                Value::from(now),
                "the live state's since is the reset's now, not the loaded {loaded_since}"
            );
        }
    }

    #[test]
    fn a_broken_write_stops_further_writes_once() {
        // `_totals_broken` (basalt @ 0db0a4faa serve/service.py 293, 337-341):
        // a disk error is warned about once, and every later save stops trying
        // - even once the obstacle is gone, the file keeps its old bytes.
        let dir = tmp_subdir("totals_tm4_broken");
        let path = dir.join("totals.json");
        let old = br#"{"since": 1, "requests": 7}"#.to_vec();
        fs::write(&path, &old).expect("writable");
        let mut state = TotalsState::load(Some(path.clone()), 1_700_000_000, &CliPrices::default());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).expect("chmod works");
        state
            .set_prices(&serde_json::json!({"cost_input_per_million": 1.0}))
            .expect("a broken disk is not a refusal");
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).expect("chmod back");
        state
            .set_prices(&serde_json::json!({"cost_output_per_million": 2.0}))
            .expect("the broken stop answers like a good write");
        assert_eq!(
            fs::read(&path).expect("the file is readable"),
            old,
            "the once-only stop kept the old bytes - the second save never ran"
        );
    }
}
