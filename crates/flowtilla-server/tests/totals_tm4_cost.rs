//! TM4 (lane F): the costing of `serve/totals.py` (basalt @ 0db0a4faa 108-132).
//! Goldens from `gen.py`: every expected `float` and every expected dict is the
//! reference's own output, recorded exactly.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod totals_tm4 {

    use std::fs;
    use std::path::Path;

    use flowtilla_server::telemetry::totals::{totals_cost, totals_with_cost};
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

    /// The four prices of a golden case: `null` is the Python's `None`.
    fn prices(case: &Value) -> [Option<f64>; 4] {
        let list = case["prices"].as_array().expect("prices is a list of four");
        let mut out = [None; 4];
        for (slot, value) in out.iter_mut().zip(list) {
            *slot = if value.is_null() {
                None
            } else {
                Some(value.as_f64().expect("a price is a number"))
            };
        }
        out
    }

    #[test]
    fn totals_cost_is_the_python_float_bit_for_bit() {
        let golden = goldens();
        let cases = golden["cost"].as_array().expect("cost is a list");
        assert!(cases.len() >= 14, "the cost goldens are empty: {}", cases.len());
        for case in cases {
            let name = case["name"].as_str().expect("a case name");
            let totals = expect_map(&case["totals"]);
            let [input, output, cache_write, cache_hit] = prices(case);
            let got = totals_cost(&totals, input, output, cache_write, cache_hit);
            let want: f64 = case["cost_repr"]
                .as_str()
                .expect("the recorded repr")
                .parse()
                .expect("the recorded repr parses");
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "totals_cost({name}): rust {got:?}, python {want:?}"
            );
        }
    }

    #[test]
    fn totals_with_cost_answers_like_the_python() {
        // Including the shapes the Python's `or` keeps: a price left None shows up
        // as the INT 0, an explicit 0.0 cache rate stays a FLOAT 0.0, and a cache
        // rate left None resolves to the plain input price.
        let golden = goldens();
        let cases = golden["cost"].as_array().expect("cost is a list");
        assert!(cases.len() >= 14, "the cost goldens are empty: {}", cases.len());
        for case in cases {
            let name = case["name"].as_str().expect("a case name");
            let mut totals = expect_map(&case["totals"]);
            let [input, output, cache_write, cache_hit] = prices(case);
            totals_with_cost(&mut totals, input, output, cache_write, cache_hit);
            let want = expect_map(&case["with_cost"]);
            assert!(
                py_eq(&Value::Object(totals.clone()), &Value::Object(want.clone())),
                "with_cost({name}):\n rust   {totals:?}\n python {want:?}"
            );
        }
    }
}
