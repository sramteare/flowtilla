//! TM6, the ring and its readers against the goldens.
//!
//! Every expectation is `tests/data/logs_tm6/golden.json`: the real
//! `LogBuffer` / `LevelReader` of basalt @ 0db0a4faa `serve/util/logbuf.py`
//! and `serve/util/loglevel.py` with `time.time` patched and `instance_id`
//! fixed, recorded by `gen.py`. Never hand-edited.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use flowtilla_server::telemetry::logs::{
    engine_line, server_level, strip_ansi, unstamp, LevelReader, LogRing, CAPACITY, CMD_CHANNEL_CAPACITY, MAX_LINE,
};
use std::path::Path;
use std::sync::Arc;

use serde_json::{json, Value};

fn gold() -> Value {
    serde_json::from_str(include_str!("data/logs_tm6/golden.json")).expect("the golden parses")
}

/// Replay one recorded add-script into a ring with the golden's instance id.
/// The ring task is spawned and each `add` is followed by a `yield_now`, so
/// the task keeps draining the bounded command channel: a producer that fires
/// a whole script in one synchronous burst would otherwise meet the channel's
/// backpressure ([`CMD_CHANNEL_CAPACITY`]) and drop lines this replay means
/// to keep.
async fn replay(g: &Value, which: &str) -> Arc<LogRing> {
    let (ring, task) = LogRing::with_instance(g["instance_id"].as_str().expect("instance id"));
    tokio::spawn(task.run());
    for a in g["adds"][which].as_array().expect("adds") {
        ring.add(
            a["src"].as_str().expect("src"),
            a["text"].as_str().expect("text"),
            a["t"].as_f64().expect("t"),
        );
        tokio::task::yield_now().await;
    }
    ring
}

fn after_of(v: &Value) -> Option<i64> {
    if v.is_null() {
        None
    } else {
        Some(v.as_i64().expect("after"))
    }
}

fn instance_of(v: &Value) -> Option<&str> {
    if v.is_null() {
        None
    } else {
        Some(v.as_str().expect("instance"))
    }
}

fn since_value(lines: &[flowtilla_server::telemetry::logs::LogEntry], last: i64) -> Value {
    json!({"lines": lines.iter().map(flowtilla_server::telemetry::logs::LogEntry::to_value).collect::<Vec<_>>(),
           "last": last})
}

/// `add` of every recorded mixed line, then `snapshot(None, 500, None)`, is
/// the Python's answer line for line: ids, timestamps, sources, levels and
/// messages (ANSI stripped, `[server] ` removed after the level read, blank
/// lines skipped, long lines cut).
#[tokio::test]
async fn logs_tm6_ring_matches_python_on_the_mixed_log() {
    let g = gold();
    let ring = replay(&g, "mixed").await;
    let mine = ring.snapshot(None, 500, None).await.to_value();
    assert_eq!(mine, g["cases"]["mixed_snap_none_l500"]["result"]);
}

/// `since` of the overflowed ring for every recorded `after`/`limit` is the
/// Python's `(lines, last)`: above the cursor, the NEWEST `limit` of them,
/// oldest first, and `[]` for a limit of 0.
#[tokio::test]
async fn logs_tm6_since_returns_the_newest_lines_python_returns() {
    let g = gold();
    let ring = replay(&g, "overflow").await;
    let cases = g["cases"].as_object().expect("cases");
    let mut ran = 0;
    for (name, case) in cases {
        if !name.starts_with("ovf_since") {
            continue;
        }
        let after = case["args"]["after"].as_i64().expect("after");
        let limit = usize::try_from(case["args"]["limit"].as_u64().expect("limit")).expect("limit fits");
        let (lines, last) = ring.since(after, limit).await;
        assert_eq!(since_value(&lines, last), case["result"], "case {name}");
        ran += 1;
    }
    assert_eq!(ran, 16, "the golden carries sixteen `since` cases");
}

/// `snapshot` of every recorded case - the reset for an after past the last
/// id and for a foreign instance, the `dropped` flag under the ring start,
/// the forward page above a cursor, `next`, and the limit page - is the
/// Python's dict, key for key.
#[tokio::test]
async fn logs_tm6_snapshot_pages_and_flags_exactly_like_python() {
    let g = gold();
    let mixed = replay(&g, "mixed").await;
    let ovf = replay(&g, "overflow").await;
    let cases = g["cases"].as_object().expect("cases");
    let mut ran = 0;
    for (name, case) in cases {
        let args = &case["args"];
        let ring = if name.starts_with("ovf_snap") {
            &ovf
        } else if name.starts_with("mixed_snap") {
            &mixed
        } else {
            continue;
        };
        let mine = ring
            .snapshot(
                after_of(&args["after"]),
                usize::try_from(args["limit"].as_u64().expect("limit")).expect("limit fits"),
                instance_of(&args["instance"]),
            )
            .await;
        assert_eq!(mine.to_value(), case["result"], "case {name}");
        ran += 1;
    }
    assert!(ran >= 37, "the golden carries the snapshot matrix, ran {ran}");
}

/// An entry serialises with Python's keys in Python's order `{id, t, src,
/// lvl, msg}` and a snapshot with `{lines, last, next, instance_id, reset,
/// dropped}` (logbuf.py 41-42, 58-62).
#[tokio::test]
async fn logs_tm6_entry_and_snapshot_keys_are_pythons() {
    let g = gold();
    let ring = replay(&g, "mixed").await;
    let snap = ring.snapshot(None, 500, None).await.to_value();
    let keys: Vec<&str> = snap.as_object().expect("object").keys().map(String::as_str).collect();
    assert_eq!(keys, ["lines", "last", "next", "instance_id", "reset", "dropped"]);
    let entry = &snap["lines"][0];
    let keys: Vec<&str> = entry.as_object().expect("entry").keys().map(String::as_str).collect();
    assert_eq!(keys, ["id", "t", "src", "lvl", "msg"]);
}

/// A cursor past the newest id is the restart of the same instance: `reset`,
/// and the caller is served the ring from the front (logbuf.py 53-55).
#[tokio::test]
async fn logs_tm6_snapshot_resets_when_after_is_past_the_last_id() {
    let g = gold();
    let ring = replay(&g, "overflow").await;
    let mine = ring.snapshot(Some(2105), 500, None).await;
    assert!(mine.reset, "after=2105 past last=2100 resets");
    assert!(!mine.dropped, "a reset refetch is not a lost-lines report");
    let fresh = g["cases"]["ovf_snap_none_l500"]["result"]["lines"].clone();
    assert_eq!(
        Value::Array(
            mine.lines
                .iter()
                .map(flowtilla_server::telemetry::logs::LogEntry::to_value)
                .collect()
        ),
        fresh,
        "a reset returns the newest page, not the cursor's empty tail"
    );
}

/// A foreign `instance_id` resets even with a cursor the ring would honour
/// (logbuf.py 53): the Python's restart detector.
#[tokio::test]
async fn logs_tm6_snapshot_resets_for_a_foreign_instance() {
    let g = gold();
    let ring = replay(&g, "overflow").await;
    let mine = ring
        .snapshot(Some(5), 500, Some(g["other_instance"].as_str().expect("other")))
        .await;
    assert!(mine.reset);
    assert_eq!(mine.to_value(), g["cases"]["ovf_snap_other_l500"]["result"]);
}

/// `dropped` says a cursor below the ring's oldest line lost lines to the
/// overflow - and says nothing at the exact boundary `first id - 1`
/// (logbuf.py 57).
#[tokio::test]
async fn logs_tm6_dropped_marks_lines_lost_to_the_ring() {
    let g = gold();
    let ring = replay(&g, "overflow").await;
    assert!(
        ring.snapshot(Some(99), 500, None).await.dropped,
        "the ring starts at 101, a cursor at 99 lost line 100"
    );
    assert!(
        !ring.snapshot(Some(100), 500, None).await.dropped,
        "100 is exactly `first id - 1`: no line between 100 and 101 to lose"
    );
    assert_eq!(
        ring.snapshot(Some(99), 500, None).await.to_value(),
        g["cases"]["ovf_snap_a99_l500"]["result"]
    );
    assert_eq!(
        ring.snapshot(Some(100), 500, None).await.to_value(),
        g["cases"]["ovf_snap_a100_l500"]["result"]
    );
}

/// The ring holds exactly `CAPACITY` lines: 2100 recorded adds leave ids
/// 101..2100 and nothing more, whatever limit the read asks for
/// (logbuf.py 13, 22).
#[tokio::test]
async fn logs_tm6_the_ring_holds_the_last_capacity_lines() {
    let g = gold();
    let ring = replay(&g, "overflow").await;
    assert_eq!(CAPACITY, 2000);
    let snap = ring.snapshot(None, CAPACITY + 100, None).await;
    assert_eq!(snap.lines.len(), CAPACITY);
    assert_eq!(snap.lines.first().expect("first").id, 101);
    assert_eq!(snap.lines.last().expect("last").id, 2100);
    assert_eq!(snap.last, 2100);
    assert_eq!(
        ring.snapshot(None, 2100, None).await.to_value(),
        g["cases"]["ovf_snap_none_l2100"]["result"]
    );
}

/// [`strip_ansi`] removes exactly what `ANSI.sub("", s)` removes
/// (logbuf.py 15): the CSI sequence (parameter bytes `0-?`, intermediate
/// bytes ` -/`, one final `@-~`), the OSC string closed by BEL or ST, and a
/// Fe escape - each only when COMPLETE, and nothing else.
#[test]
fn logs_tm6_ansi_stripping_matches_python_sub() {
    let g = gold();
    let cases = g["ansi"].as_array().expect("ansi");
    assert_eq!(cases.len(), 30);
    for case in cases {
        let input = case["in"].as_str().expect("in");
        assert_eq!(strip_ansi(input), case["out"], "ANSI.sub of {input:?}");
    }
}

/// One [`LevelReader`] over one stream reads the markers of
/// `serve/util/loglevel.py` in order, traceback continuation included: a
/// blank line does NOT end the block, the first non-blank unindented line
/// does, and both chained-exception banners read as `err`.
#[test]
fn logs_tm6_level_reader_reads_markers_and_tracebacks_like_python() {
    let g = gold();
    let cases = g["levels"].as_array().expect("levels");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let mut reader = LevelReader::new();
        let names: Vec<&str> = case["seq"]
            .as_array()
            .expect("seq")
            .iter()
            .map(|line| reader.read(line.as_str().expect("line")).as_str())
            .collect();
        let want: Vec<&str> = case["lvls"]
            .as_array()
            .expect("lvls")
            .iter()
            .map(|l| l.as_str().expect("lvl"))
            .collect();
        assert_eq!(names, want, "case {}", case["case"]);
    }
}

/// The helpers of `serve/util/loglevel.py` on their own: `unstamp` (33-36),
/// `engine_line` (46-55) and `server_level` (58-61), golden case by case.
#[test]
fn logs_tm6_unstamp_engine_line_server_level_match_python() {
    let g = gold();
    for case in g["direct"]["unstamp"].as_array().expect("unstamp") {
        assert_eq!(
            unstamp(case["in"].as_str().expect("in")),
            case["out"].as_str().expect("out")
        );
    }
    for case in g["direct"]["engine_line"].as_array().expect("engine_line") {
        let mine = engine_line(case["in"].as_str().expect("in"));
        let out = &case["out"];
        match (mine, out.as_array()) {
            (Some(e), Some(want)) => {
                assert_eq!(
                    json!([e.tag, e.level.as_str(), e.text]),
                    Value::Array(want.clone()),
                    "engine_line of {:?}",
                    case["in"]
                );
            }
            (None, None) => {}
            (mine, want) => panic!(
                "engine_line of {:?}: {:?} vs {want:?}",
                case["in"],
                mine.map(|e| (e.tag, e.level.as_str().to_string(), e.text))
            ),
        }
    }
    for case in g["direct"]["server_level"].as_array().expect("server_level") {
        let mine = server_level(case["in"].as_str().expect("in"));
        if out_is_null(&case["out"]) {
            assert!(mine.is_none(), "server_level of {:?}", case["in"]);
        } else {
            assert_eq!(
                mine.map(flowtilla_server::telemetry::logs::Level::as_str),
                case["out"].as_str(),
                "server_level of {:?}",
                case["in"]
            );
        }
    }
}

fn out_is_null(v: &Value) -> bool {
    v.is_null()
}

/// The reference line split: every Python break separates (`str.splitlines`,
/// logbuf.py 36) - LF, CR, CRLF as ONE break, VT, FF, `0x1c..0x1e`, NEL
/// (U+0085), LS, PS - and an empty piece is not a line. Written from the
/// Python spec, not from the ring, so it can check the ring's split; the
/// split test also cross-checks it against the golden's recorded output.
fn py_lines(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let is_break = matches!(
            c,
            '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        );
        if is_break {
            if c == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            lines.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines.retain(|s| !s.is_empty());
    lines
}

/// A 2500-character line is cut to 2000 CHARACTERS (Python's string slice,
/// logbuf.py 37), multibyte ones included - and a level marker past the cut
/// is gone, so the cut line reads at the level the cut text states. The
/// golden records every cut line, so the ids and the texts are read off it
/// rather than hand-typed.
#[tokio::test]
async fn logs_tm6_long_lines_are_cut_at_max_line_characters() {
    let g = gold();
    let ring = replay(&g, "mixed").await;
    let snap = ring.snapshot(None, 500, None).await;
    let golden_lines = g["cases"]["mixed_snap_none_l500"]["result"]["lines"]
        .as_array()
        .expect("the golden's mixed snapshot");
    // Every line the golden cut to exactly MAX_LINE characters must come back
    // from the ring character-for-character and level-for-level: a marker that
    // sat past the cut is gone, so the entry reads at the golden's level.
    let cut: Vec<&Value> = golden_lines
        .iter()
        .filter(|e| e["msg"].as_str().is_some_and(|m| m.chars().count() == MAX_LINE))
        .collect();
    assert!(cut.len() >= 2, "the golden cut at least an ASCII and a multibyte line");
    for &e in &cut {
        let id = e["id"].as_i64().expect("id");
        let mine = snap
            .lines
            .iter()
            .find(|l| l.id == id)
            .unwrap_or_else(|| panic!("the ring kept entry {id}"));
        assert_eq!(
            mine.msg.as_str(),
            e["msg"].as_str().expect("msg"),
            "entry {id} is the golden's cut text"
        );
        assert_eq!(
            mine.lvl.as_str(),
            e["lvl"].as_str().expect("lvl"),
            "entry {id} reads at the golden's level - a marker past the cut is gone"
        );
    }
    // The cut counts CHARACTERS, not bytes: the golden's multibyte cut line is
    // longer in bytes than MAX_LINE while the ring still holds MAX_LINE chars.
    let mb = cut
        .iter()
        .find(|e| {
            let m = e["msg"].as_str().expect("msg");
            m.len() != m.chars().count()
        })
        .expect("a multibyte cut line");
    let id = mb["id"].as_i64().expect("id");
    let mine = snap.lines.iter().find(|l| l.id == id).expect("entry");
    assert_eq!(mine.msg.chars().count(), MAX_LINE);
    assert!(
        mine.msg.len() > MAX_LINE,
        "MAX_LINE multibyte chars are more than MAX_LINE bytes"
    );
}

/// Blank lines never enter the ring and never break the id run: the mixed
/// log holds ids 1..=40 with no empty message (logbuf.py 38).
#[tokio::test]
async fn logs_tm6_blank_lines_are_skipped_and_ids_rise_by_one() {
    let g = gold();
    let ring = replay(&g, "mixed").await;
    let snap = ring.snapshot(None, 500, None).await;
    let ids: Vec<i64> = snap.lines.iter().map(|e| e.id).collect();
    let want: Vec<i64> = (1..=g["mixed_last"].as_i64().expect("last")).collect();
    assert_eq!(ids, want);
    assert!(snap.lines.iter().all(|e| !e.msg.is_empty()));
}

/// `add` splits like Python's `str.splitlines`: the ASCII breaks plus the
/// Unicode ones - VT, FF, the `0x1c..0x1e` separators, NEL (U+0085), LS and
/// PS - and a `\r\n` is ONE break (logbuf.py 36). The split case is the add
/// carrying a CRLF; its expected lines and the page's cursor and length are
/// read off the golden, nothing hand-typed.
#[tokio::test]
async fn logs_tm6_add_splits_on_every_python_line_break() {
    let g = gold();
    let ring = replay(&g, "mixed").await;
    let adds = g["adds"]["mixed"].as_array().expect("the mixed adds");
    let split_text = adds
        .iter()
        .map(|a| a["text"].as_str().expect("text"))
        .find(|t| t.contains("\r\n"))
        .expect("the CRLF add");
    let want = py_lines(split_text);
    assert!(!want.is_empty(), "the CRLF add splits into lines");
    // The golden's own snapshot holds that run; find it to derive the page's
    // cursor (the id before the run) and its length.
    let golden_lines = g["cases"]["mixed_snap_none_l500"]["result"]["lines"]
        .as_array()
        .expect("the golden's mixed snapshot");
    let start = golden_lines
        .iter()
        .position(|e| e["msg"].as_str() == Some(want[0].as_str()))
        .expect("the split run starts in the golden");
    let cursor = golden_lines[start]["id"].as_i64().expect("id") - 1;
    let limit = want.len();
    // The forward page of `limit` above `cursor` is exactly the split run.
    let snap = ring.snapshot(Some(cursor), limit, None).await;
    let msgs: Vec<&str> = snap.lines.iter().map(|e| e.msg.as_str()).collect();
    assert_eq!(
        msgs,
        want.iter().map(String::as_str).collect::<Vec<_>>(),
        "one entry per split, in order"
    );
    // And the run the golden recorded is that same split, so `py_lines` agrees
    // with Python rather than merely with the ring.
    let golden_run: Vec<&str> = golden_lines[start..start + want.len()]
        .iter()
        .map(|e| e["msg"].as_str().expect("msg"))
        .collect();
    assert_eq!(
        golden_run,
        want.iter().map(String::as_str).collect::<Vec<_>>(),
        "the golden's recorded run is the split"
    );
}

/// A stored level is one of Python's three names (loglevel.py 21).
#[test]
fn logs_tm6_level_names_are_pythons() {
    use flowtilla_server::telemetry::logs::Level;
    assert_eq!(Level::Info.as_str(), "info");
    assert_eq!(Level::Warn.as_str(), "warn");
    assert_eq!(Level::Err.as_str(), "err");
}

/// The bounded command channel applies backpressure to `add` and never
/// blocks. The ring task is NOT run (its receiver is held by `_task`, so the
/// channel is full rather than closed, but nothing drains it): the channel
/// fills to [`CMD_CHANNEL_CAPACITY`] and every `add` past that is dropped and
/// counted. A blocking `add` (a `send().await`) would deadlock here, with no
/// task to drain - the test finishing at all proves `add` returned.
#[test]
fn logs_tm6_a_full_ring_channel_drops_and_counts() {
    let (ring, _task) = LogRing::with_instance("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
    let overflow = 10_usize;
    for _ in 0..CMD_CHANNEL_CAPACITY + overflow {
        ring.add("srv", "line", 1.0);
    }
    assert_eq!(ring.dropped(), u64::try_from(overflow).expect("10 fits in u64"));
}

/// `LogRing::snapshot` - the read the log API's snapshot answers come from -
/// is lossless like `since`: a FULL command channel makes it wait for room
/// (the ring task drains it) instead of answering `Snapshot::default()`, an
/// empty page with `instance_id ""` that a client reads as a ring reset. The
/// channel is full and stays full until the ring task starts and drains it.
#[tokio::test]
async fn logs_tm6_snapshot_answers_the_real_instance_id_while_the_channel_is_full() {
    let (ring, task) = LogRing::with_instance("dddddddddddddddddddddddddddddddd");
    // The ring task has NOT run: the command channel fills and stays full.
    for _ in 0..CMD_CHANNEL_CAPACITY + 10 {
        ring.add("srv", "line", 1.0);
    }
    tokio::spawn(task.run());
    let snap = tokio::time::timeout(std::time::Duration::from_secs(10), ring.snapshot(None, 10, None))
        .await
        .expect("the snapshot answers once the ring task drains the channel");
    assert_eq!(
        snap.instance_id, "dddddddddddddddddddddddddddddddd",
        "the real instance id, not the default's empty one"
    );
    assert_eq!(
        snap.last,
        i64::try_from(CMD_CHANNEL_CAPACITY).expect("2048 fits in i64"),
        "the ring task kept every command the channel could hold"
    );
    assert_eq!(snap.lines.len(), 10, "the requested page");
}

/// The entry's `t` is `round(time.time(), 3)` (basalt @ 0db0a4faa
/// `serve/util/logbuf.py` 32), and the tail's lines ride the same `add`, so
/// they are rounded too: a clock at x.12345 gives an entry whose `t` is x.123.
#[tokio::test]
async fn logs_tm6_add_rounds_the_entry_timestamp_to_three_decimals() {
    let (ring, task) = LogRing::with_instance("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb");
    tokio::spawn(task.run());
    ring.add("srv", "line", 1234.12345);
    let (lines, _) = ring.since(0, 10).await;
    assert_eq!(lines.len(), 1, "the one line");
    assert_eq!(lines[0].t, 1234.123, "round(1234.12345, 3)");
}

/// The entry stamp is Python's `round(x, 3)` (basalt @ 0db0a4faa
/// `serve/util/logbuf.py` 32) even on exact ties at the fourth decimal:
/// `py_round3` formats through Rust's `{:.3}`, which rounds the EXACT
/// decimal value like `CPython`'s `round`, and each pair below is
/// (input, Python 3's own `round(x, 3)`) carried through `ring.add` and
/// back out of `since`. The `0.0625` and `1766063141.4315` rows are the
/// cases where the old `(x * 1000).round() / 1000` (rounded product, half
/// away from zero) gave the other neighbour.
#[tokio::test]
async fn logs_tm6_the_stamp_rounding_matches_python_round() {
    let (ring, task) = LogRing::with_instance("ffffffffffffffffffffffffffffffff");
    tokio::spawn(task.run());
    // `round(x, 3)` as Python 3 answers it, one row per tie class.
    let cases: [(f64, f64); 6] = [
        (0.0625, 0.062),                          // exact binary tie: half-even keeps 0.062
        (1.0005, 1.0),                            // exact value below the .0005 tie
        (1_766_063_141.431_5, 1_766_063_141.431), // clock-scale tie: down to .431
        (1_765_476_752.230_5, 1_765_476_752.23),  // clock-scale tie: down to .23
        (1_765_512_025.445_5, 1_765_512_025.445), // clock-scale tie: down to .445
        (1234.12345, 1234.123),                   // not a tie: plain below-half
    ];
    for (i, (input, _)) in cases.iter().enumerate() {
        ring.add("srv", &format!("line {i}"), *input);
    }
    let (lines, last) = ring.since(0, cases.len()).await;
    assert_eq!(
        usize::try_from(last).expect("6 fits in usize"),
        cases.len(),
        "every line entered"
    );
    assert_eq!(lines.len(), cases.len(), "every line came back");
    for (i, (input, want)) in cases.iter().enumerate() {
        assert_eq!(lines[i].t, *want, "round({input}, 3) as Python answers it");
    }
}

/// Drop the entries of processes that are GONE, so the per-process fixture
/// files do not pile up across runs (Integrator LOW #125, #128). An entry is
/// dropped only when its name is exactly `<prefix><digits><suffix>`, the digits
/// parse as a pid that is not this process's, and `/proc/<pid>` does not exist.
/// A name that does not match exactly is never touched, and nothing is dropped
/// when a run ENDS: a failed run's log stays on disk for diagnosis. A missing
/// `parent` is fine, and so is every error - pruning is best-effort.
fn prune_dead(parent: &Path, prefix: &str, suffix: &str) {
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let own = std::process::id();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        let Some(digits) = name.strip_prefix(prefix).and_then(|rest| rest.strip_suffix(suffix)) else {
            continue;
        };
        let Ok(pid) = digits.parse::<u32>() else {
            continue;
        };
        if pid == own || Path::new(&format!("/proc/{pid}")).exists() {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            let _ = std::fs::remove_dir_all(&path);
        } else {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Integrator review L3: a 3000-line append lands in the ring WHOLE. One
/// 1 MiB tail read carries ~30 KB = 3000 lines, but the command channel
/// holds only [`CMD_CHANNEL_CAPACITY`] until the ring task drains it.
/// Python's `add` appends under its own lock and loses nothing (basalt @
/// 0db0a4faa `serve/util/logbuf.py` 30-42); the dropping `try_send` of
/// `add` exists only because the TRACING layer may not block its caller.
/// `tail_step` runs on the blocking pool, so the tail waits for room
/// instead (`LogRing::add_blocking`). The ring task is gated so nothing
/// drains the channel while the burst lands: a dropping `add` loses the
/// newest lines and the test sees it; a waiting one parks the tail's
/// blocking thread mid-burst and then carries all 3000 (the ring itself
/// keeps Python's deque semantics: its last [`CAPACITY`] lines, so the
/// check is "3001 ENTERED" - the marker and all 3000 lines - newest ones
/// still present, channel drops 0).
///
/// Two handshakes order the burst, replacing the fixed sleeps integrator
/// review #122 flagged. First: the file is created EMPTY before the tail
/// exists, and one poll by hand runs the tail's start probe (the
/// synchronous statement before the future's first await, as
/// `logs_tm6_tail_waits_for_a_missing_file` does), so the start position
/// is taken on the empty file whatever the machine's speed. The `ready
/// marker` line is appended, and the test waits until the gated channel
/// shows it ([`LogRing::queued_commands`] >= 1, every 10 ms, at most 20
/// s): the marker can only be echoed by a tail that took its position
/// before the marker - hence before the burst. Second: after the 3000
/// lines land, the test waits until the channel holds
/// [`CMD_CHANNEL_CAPACITY`] commands - `add_blocking` has parked the
/// tail's thread mid-burst and the gated task holds the channel full -
/// and only then opens the gate, so everything queued, plus what the
/// parked pass still holds, goes through.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn logs_tm6_a_3000_line_append_enters_the_ring_whole() {
    use std::fmt::Write as _;
    use std::future::Future as _;
    use std::io::Write as _;
    use std::path::PathBuf;
    use std::time::Duration;
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).expect("the tmpdir exists");
    // Per-process fixture (bb165eb's idiom): the 12-copies concurrency
    // proof runs this binary at once, and copies sharing one file would
    // read each other's lines.
    prune_dead(&dir, "logs_tm6_f1_big_append-", ".log");
    let path = dir.join(format!("logs_tm6_f1_big_append-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&path);
    // The file starts EMPTY, before the tail exists: the start probe below
    // takes its position on the empty file.
    {
        let empty = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .expect("the fixture creates the file empty");
        drop(empty);
    }
    let (ring, ring_task) = LogRing::new();
    // Gated ring task: nothing drains the command channel before the gate.
    let (gate, ungate) = tokio::sync::oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = ungate.await;
        ring_task.run().await;
    });
    let mut tail = Box::pin(flowtilla_server::telemetry::logs::tail_file(
        ring.clone(),
        path.clone(),
        "eng".to_string(),
        Duration::from_millis(10),
        None,
    ));
    // Handshake 1, first half: one poll by hand runs the start probe while
    // the file is still empty, so the position is taken whatever the
    // machine's speed (the missing-file test's trick: the probe is the
    // synchronous statement before the future's first await).
    std::future::poll_fn(|cx| {
        let _ = tail.as_mut().poll(cx);
        std::task::Poll::Ready(())
    })
    .await;
    let tail = tokio::spawn(tail);
    // Handshake 1, second half: the marker is appended after the probe, so
    // only a tail that took its position before the marker can echo it
    // into the gated channel; waiting for the echo proves the tail
    // preceded the burst.
    let mut marker = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .expect("the fixture opens");
    marker.write_all(b"ready marker\n").expect("the marker lands");
    drop(marker);
    let started = std::time::Instant::now();
    while ring.queued_commands() < 1 && started.elapsed() < Duration::from_secs(20) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        ring.queued_commands() >= 1,
        "the tail never took its start position: the `ready marker` line did not reach the gated channel within 20 s"
    );
    let mut blob = String::new();
    for i in 0..3000 {
        let _ = write!(blob, "appended line {i}");
        blob.push('\n');
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .expect("the fixture opens");
    file.write_all(blob.as_bytes()).expect("the append lands");
    drop(file);
    // Handshake 2: the burst (the marker plus 3000 lines) meets the full
    // channel - `add_blocking` parks the tail's thread mid-burst with the
    // rest, and the gated task holds the channel full - and only then does
    // the gate open. (With the old dropping `add` the channel also fills -
    // plant P26 - and whatever did not fit is dropped and counted.)
    let started = std::time::Instant::now();
    while ring.queued_commands() < CMD_CHANNEL_CAPACITY && started.elapsed() < Duration::from_secs(20) {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        ring.queued_commands(),
        CMD_CHANNEL_CAPACITY,
        "the burst never met the full command channel within 20 s"
    );
    gate.send(()).expect("the ring task waits for the gate");
    let started = std::time::Instant::now();
    let mut last = 0;
    while last < 3001 && started.elapsed() < Duration::from_secs(20) {
        last = ring.since(0, 1).await.1;
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(last, 3001, "the marker and all 3000 lines entered the ring");
    assert_eq!(ring.dropped(), 0, "the channel lost nothing");
    let (lines, _) = ring.since(0, CAPACITY).await;
    assert_eq!(lines.len(), CAPACITY, "the ring kept Python's last-CAPACITY");
    assert_eq!(lines[0].id, 1002, "the oldest survivors");
    assert_eq!(lines[lines.len() - 1].msg, "appended line 2999", "the newest line");
    tail.abort();
}
