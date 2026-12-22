use std::error::Error;
use std::fs;
use std::io;

use serde_json::Value;

use flowtilla_models::pyfmt;

fn field<'a>(case: &'a Value, key: &str) -> Result<&'a str, io::Error> {
    case[key]
        .as_str()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing string field {key}")))
}

#[test]
fn every_g9_golden_case() -> Result<(), Box<dyn Error>> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/pyfmt_g9/cases.json");
    let doc: Value = serde_json::from_str(&fs::read_to_string(path)?)?;
    let cases = doc
        .as_array()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "golden must be an array"))?;
    for (index, case) in cases.iter().enumerate() {
        let bits = field(case, "bits")?.parse::<u64>()?;
        let value_repr = field(case, "value_repr")?;
        let want = field(case, "g9")?;
        let got = pyfmt::g9(f64::from_bits(bits));
        assert_eq!(got, want, "row {index} ({value_repr}, bits {bits})");
    }
    Ok(())
}
