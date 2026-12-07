use std::fs;

const MIN_ROWS: usize = 400;

struct Case {
    index: usize,
    bits: u64,
    x: f64,
    repr: String,
    g: String,
}

fn load() -> Vec<Case> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures.json");
    let text = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("cannot read {}: {}", path, e));
    let value: serde_json::Value =
        serde_json::from_str(&text).unwrap_or_else(|e| panic!("bad fixtures.json: {}", e));
    let rows = value.as_array().unwrap_or_else(|| panic!("fixtures.json is not a list"));
    let mut cases = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        let bits_s = row["bits"].as_str().unwrap_or_else(|| panic!("row {} bits", index));
        let bits: u64 = bits_s
            .parse()
            .unwrap_or_else(|e| panic!("row {} bits {}: {}", index, bits_s, e));
        cases.push(Case {
            index,
            bits,
            x: f64::from_bits(bits),
            repr: row["repr"].as_str().unwrap_or_else(|| panic!("row {} repr", index)).to_string(),
            g: row["g"].as_str().unwrap_or_else(|| panic!("row {} g", index)).to_string(),
        });
    }
    cases
}

fn report(kind: &str, mismatches: &[String]) {
    println!("{} mismatches: {}", kind, mismatches.len());
    for line in mismatches {
        println!("  {}", line);
    }
}

#[test]
fn fixtures_repr_and_g() {
    let cases = load();
    assert!(
        cases.len() >= MIN_ROWS,
        "expected at least {} fixtures, got {}",
        MIN_ROWS,
        cases.len()
    );

    let mut repr_bad: Vec<String> = Vec::new();
    let mut g_bad: Vec<String> = Vec::new();

    for case in &cases {
        let got_repr = basalt_pyfmt::repr(case.x);
        if got_repr != case.repr {
            repr_bad.push(format!(
                "[{}] bits={} x={:?} repr expected={} got={}",
                case.index, case.bits, case.x, case.repr, got_repr
            ));
        }
        let got_g = basalt_pyfmt::g(case.x);
        if got_g != case.g {
            g_bad.push(format!(
                "[{}] bits={} x={:?} g expected={} got={}",
                case.index, case.bits, case.x, case.g, got_g
            ));
        }
    }

    report("repr", &repr_bad);
    report("g", &g_bad);
    assert!(
        repr_bad.is_empty() && g_bad.is_empty(),
        "{} repr and {} g mismatches out of {} fixtures",
        repr_bad.len(),
        g_bad.len(),
        cases.len()
    );
}

#[test]
fn round_trip_is_stable() {
    for case in load() {
        let back = basalt_pyfmt::repr(case.x).parse::<f64>().unwrap_or(f64::NAN);
        if case.x.is_nan() {
            assert!(back.is_nan(), "repr {} did not parse back to nan", case.repr);
        } else {
            assert_eq!(back.to_bits(), case.bits, "repr {} lost bits", case.repr);
        }
    }
}
