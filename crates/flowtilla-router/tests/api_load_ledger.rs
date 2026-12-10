//! `Setup::load_ledger` on the router's one public API (task LC5): the
//! start-up read of `ram-needs.json` (rule R4.4; Python's `_read_ram_needs`,
//! `serve/router.py:207-223` and `:342` @ basalt 0db0a4faa) taken through
//! `flowtilla_router::api` and nothing else — the same door the server wires
//! production hooks through (the gate
//! `flowtilla-workspace-checks/tests/router_api.rs`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;

use flowtilla_router::api::{serialize_ledger, Config, Hooks, Setup};

/// Two records in the format `serialize_ledger` writes (rule R4.4's
/// `_write_ram_needs`): a JSON list of `{"pack", "size_bytes", "cards",
/// "flags", "need_mib"}` records.
const GOOD_LEDGER: &str = r#"[
  {"pack": "/models/alpha", "size_bytes": 1000, "cards": [0], "flags": "aabbccddeeff", "need_mib": 1234},
  {"pack": "/models/beta", "size_bytes": 2000, "cards": [0, 1], "flags": "ffeeddccbbaa", "need_mib": 4321}
]"#;

/// A good text: no warning lines, and the records stand in the ledger of the
/// `Core` the actor stops with — `serialize_ledger` writes them back as the
/// same two JSON records.
#[tokio::test]
async fn good_ledger_loads_silently_and_arrives_in_the_core() {
    let mut setup = Setup::new(Config::default());
    let warnings = setup.load_ledger("ram-needs.json", GOOD_LEDGER);
    assert!(warnings.is_empty(), "a good text says nothing, got {warnings:?}");
    let handle = setup.spawn(BTreeMap::new(), None, Hooks::logging());
    let core = handle.stop().await.expect("stopped");
    assert_eq!(core.ram_needs.ledger.len(), 2, "both records booked");
    let written = serialize_ledger(&core.ram_needs.ledger);
    let back: serde_json::Value = serde_json::from_str(&written).unwrap();
    let want: serde_json::Value = serde_json::from_str(GOOD_LEDGER).unwrap();
    assert_eq!(back, want, "the text round-trips through the ledger");
}

/// A corrupt text — not JSON (`"not json"`), and JSON that is not a list
/// (`"{}"`) — gives exactly one warning line naming the file corrupt, and no
/// panic (rule R4.4: every model starts unmeasured).
#[test]
fn corrupt_text_gives_exactly_one_warning_line_each() {
    for text in ["not json", "{}"] {
        let mut setup = Setup::new(Config::default());
        let warnings = setup.load_ledger("ram-needs.json", text);
        assert_eq!(warnings.len(), 1, "text {text:?} gives one warning line");
        assert!(
            warnings[0].contains("not read (corrupt)"),
            "the line names the file corrupt: {}",
            warnings[0]
        );
    }
}

/// An empty text is corrupt, as in the Python: `_read_ram_needs`
/// (`serve/router.py:207-223` @ basalt 0db0a4faa) fails `json.load` on an
/// empty file, so an empty `ram-needs.json` prints the one warning there
/// too; only a missing file (`FileNotFoundError`) says nothing, and that
/// case is the caller's - the server checks the file exists before reading.
#[test]
fn an_empty_text_is_corrupt_as_in_the_python() {
    let mut setup = Setup::new(Config::default());
    let warnings = setup.load_ledger("ram-needs.json", "");
    assert_eq!(warnings.len(), 1, "the code calls an empty text corrupt");
    assert!(warnings[0].contains("not read (corrupt)"), "{}", warnings[0]);
}
