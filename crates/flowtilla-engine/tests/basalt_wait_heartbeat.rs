#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden rows from basalt v0.12.0 `EngineRun.read_output`
//! (`tools/wait_heartbeat_fixtures.py`), checked against `reader::route`,
//! `reader::logged_unparsed` and `reader::not_understood`.

use flowtilla_engine::basalt::backend::reader::{logged_unparsed, not_understood, route, Dest, NotUnderstood, Routed};
use serde_json::Value;
use std::path::Path;

fn golden() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/wait_heartbeat/routes.json");
    let text = std::fs::read_to_string(path).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn mapped_dest(row: &Value) -> Dest {
    let queue = row["queue"].as_str().unwrap();
    match queue {
        "none" => Dest::Wait,
        "lines" => Dest::Ctl,
        slot if slot.starts_with("slot") => {
            let n = slot[4..]
                .parse::<usize>()
                .unwrap_or_else(|_| panic!("invalid slot queue {queue:?} in row {row}"));
            Dest::Slot(n)
        }
        other => panic!("unexpected queue {other:?} in row {row}"),
    }
}

#[test]
fn wait_rows_route_like_python() {
    let golden = golden();
    let rows = golden["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 10);
    for row in rows {
        let line = row["line"].as_str().unwrap();
        let batch = usize::try_from(row["batch"].as_u64().unwrap()).unwrap();
        let Routed { dest, progress, .. } = route(line, batch);
        assert_eq!(dest, mapped_dest(row), "line {line:?} batch {batch}");
        assert_eq!(
            progress,
            row["progress"].as_bool().unwrap(),
            "line {line:?} batch {batch}"
        );
        assert_eq!(
            logged_unparsed(line),
            row["logged"].as_bool().unwrap(),
            "line {line:?} batch {batch}"
        );
    }
}

#[test]
fn wait_rows_are_understood() {
    let golden = golden();
    for row in golden["rows"].as_array().unwrap() {
        if row["queue"].as_str().unwrap() != "none" {
            continue;
        }
        let line = row["line"].as_str().unwrap();
        let batch = usize::try_from(row["batch"].as_u64().unwrap()).unwrap();
        let got: Option<NotUnderstood> = not_understood(line);
        assert_eq!(got, None, "line {line:?} batch {batch}");
    }
}

#[test]
fn the_golden_is_from_v0120() {
    let golden = golden();
    assert_eq!(
        golden["header"]["basalt_commit"].as_str(),
        Some("09a63c28966a905ba28752d74fd99a7ce970c961")
    );
}
