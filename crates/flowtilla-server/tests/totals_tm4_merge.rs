//! TM4 (lane F): the merge of `serve/totals.py` (basalt @ 0db0a4faa 55-70):
//! only finite numbers are added - a bool is NOT a number - and `since` moves
//! back to the saved one. Goldens from `gen.py`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod totals_tm4 {

    use std::fs;
    use std::path::Path;

    use flowtilla_server::telemetry::totals::totals_add_saved;
    use serde_json::{Map, Value};

    fn goldens() -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_tm4/goldens.json");
        serde_json::from_str(&fs::read_to_string(path).expect("goldens.json is readable")).expect("valid JSON")
    }

    fn expect_map(value: &Value) -> Map<String, Value> {
        if let Value::Object(map) = value {
            return map.clone();
        }
        panic!("the golden is a dict, found {value}")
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

    #[test]
    fn add_saved_merges_exactly_like_the_python() {
        let g = goldens();
        let cases = g["merge"].as_array().expect("merge is a list");
        assert!(cases.len() >= 9, "the merge goldens are empty: {}", cases.len());
        for case in cases {
            let name = case["name"].as_str().expect("a case name");
            let mut live = expect_map(&case["live"]);
            let saved = expect_map(&case["saved"]);
            totals_add_saved(&mut live, &saved);
            let want = expect_map(&case["result"]);
            assert!(
                py_eq(&Value::Object(live.clone()), &Value::Object(want.clone())),
                "add_saved({name}):\n rust   {live:?}\n python {want:?}"
            );
        }
    }

    #[test]
    fn a_bool_is_not_a_number() {
        // The rule of serve/totals.py 55-57 on its own: `isinstance(v, (int,
        // float)) and not isinstance(v, bool)`. A True in a saved file must not
        // step the counters by one.
        let mut live: Map<String, Value> =
            expect_map(&serde_json::json!({"requests": 5, "prompt": 5.5, "prompt_ms": 1.0}));
        let saved: Map<String, Value> =
            expect_map(&serde_json::json!({"requests": true, "prompt": false, "prompt_ms": true, "since": true}));
        totals_add_saved(&mut live, &saved);
        assert_eq!(
            live["requests"],
            serde_json::json!(5),
            "True is not added to an int count"
        );
        assert_eq!(
            live["prompt"],
            serde_json::json!(5.5),
            "False is not added to a float count"
        );
        assert_eq!(
            live["prompt_ms"],
            serde_json::json!(1.0),
            "True is not added to a millisecond total"
        );
        assert!(
            !live.contains_key("since"),
            "True is not a since the window should move to"
        );
    }
}
