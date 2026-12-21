//! Golden table of the engine-line router
//! (`flowtilla_engine::basalt::backend::reader`), a pure port of
//! `serve/engine/process.py` `_pump` (process.py:513-583): one row per Python
//! branch with its line number, beside `engine_line` (process.py:104-106),
//! `log_unparsed` (process.py:141-145), `PROTOCOL_LINES`
//! (process.py:137-138), `FATAL_PREFIXES` (process.py:197-198) and the
//! console's `LINES` (serve/engine/console.py:23).
//!
//! Line numbers are process.py lines as read with
//! basalt @ 0db0a4faa, `serve/engine/process.py` 513-590.
//! `batch` is `len(slot_q)`: 0 runs the engine solo, so the progress stamp
//! (process.py:558-559) and the slot routing (process.py:560) are off.

use flowtilla_engine::basalt::backend::lines::RoutedLine;
use flowtilla_engine::basalt::backend::reader::{logged_unparsed, route, Dest, ReaderState, Routed};
use flowtilla_engine::basalt::wire;

struct Row {
    line: &'static str,
    batch: usize,
    want: Routed,
    cite: &'static str,
}

fn routed(dest: Dest, progress: bool, slot_end: bool) -> Routed {
    Routed {
        dest,
        progress,
        slot_end,
    }
}

fn info(pairs: &[(&str, &str)]) -> Dest {
    Dest::Info(
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect(),
    )
}

fn rows() -> Vec<Row> {
    let mut rows = rows_swallowed();
    rows.extend(rows_facts());
    rows.extend(rows_slot_routing());
    rows.extend(rows_control_queue());
    rows.extend(rows_framing());
    rows
}

/// The checks that `continue` before the progress stamp (process.py:521-557),
/// first the swallowed and console lines (process.py:521-530).
fn rows_swallowed() -> Vec<Row> {
    vec![
        // `auto flags: ` is swallowed (process.py:521-522).
        Row {
            line: "auto flags: --top_k 40\n",
            batch: 0,
            want: routed(Dest::Drop, false, false),
            cite: "process.py:521-522",
        },
        // `INFO ` carries `info_facts` (process.py:523-526, 109-115), values as strings.
        Row {
            line: "INFO batch_slots=2 x=y\n",
            batch: 0,
            want: routed(info(&[("batch_slots", "2"), ("x", "y")]), false, false),
            cite: "process.py:523-526, 109-115",
        },
        // the console's figures, every `LINES` prefix (process.py:527-530; console.py:23).
        Row {
            line: "XSLOT 0 8 3 100 50 20 1.5\n",
            batch: 0,
            want: routed(Dest::Console, false, false),
            cite: "process.py:527-530",
        },
        Row {
            line: "XMAP model 1 2\n",
            batch: 2,
            want: routed(Dest::Console, false, false),
            cite: "process.py:527-530, 558 (console continues before the stamp)",
        },
        Row {
            line: "XGAP 3 1\n",
            batch: 0,
            want: routed(Dest::Console, false, false),
            cite: "process.py:527-530",
        },
    ]
}

/// Then the fact and trace queues, the fatal lines and the prompt queue
/// (process.py:531-557), all still before the progress stamp.
fn rows_facts() -> Vec<Row> {
    vec![
        // the conversation cache's figures (process.py:531-541).
        Row {
            line: "CONV restored=10 restored_ms=1.5\n",
            batch: 2,
            want: routed(Dest::Conv, false, false),
            cite: "process.py:531-541, 558 (CONV continues before the stamp)",
        },
        // the flight recorder's answer (process.py:542-545).
        Row {
            line: "TRACE 5 slots\n",
            batch: 0,
            want: routed(Dest::Trace, false, false),
            cite: "process.py:542-545",
        },
        Row {
            line: "CACHE conversations=1 ram_mib=2 disk_conversations=0 disk_mib=0\n",
            batch: 0,
            want: routed(Dest::Cache, false, false),
            cite: "serve/engine/process_run.py::EngineRun.read_output",
        },
        // every `FATAL_PREFIXES` line is fatal, before batch routing
        // (process.py:546-554, 197-198); even batched it gets no progress
        // stamp, its checks come first.
        Row {
            line: "ERR verify: timed out at layer 7\n",
            batch: 0,
            want: routed(Dest::Fatal, false, false),
            cite: "process.py:546-554",
        },
        Row {
            line: "ERR verify batch: timed out at layer 7\n",
            batch: 0,
            want: routed(Dest::Fatal, false, false),
            cite: "process.py:546-554",
        },
        Row {
            line: "ERR verify: an earlier window never finished\n",
            batch: 0,
            want: routed(Dest::Fatal, false, false),
            cite: "process.py:546-554",
        },
        Row {
            line: "ERR verify batch: an earlier window never finished\n",
            batch: 0,
            want: routed(Dest::Fatal, false, false),
            cite: "process.py:546-554",
        },
        Row {
            line: "ERR verify: timed out at layer 7\n",
            batch: 2,
            want: routed(Dest::Fatal, false, false),
            cite: "process.py:546-554 (fatal breaks before the stamp at 558-559)",
        },
        // the answer to a held prompt (process.py:555-557), batched or not.
        Row {
            line: "PROMPT 1 5\n",
            batch: 0,
            want: routed(Dest::Prompt, false, false),
            cite: "process.py:555-557",
        },
        Row {
            line: "PROMPT 1 5\n",
            batch: 2,
            want: routed(Dest::Prompt, false, false),
            cite: "process.py:555-557 (prompt continues before the stamp)",
        },
    ]
}

/// The stamp and the slot routing (process.py:558-568) with the bad-index
/// fall-throughs (process.py:569-571).
fn rows_slot_routing() -> Vec<Row> {
    vec![
        // a slot line reaches its queue and stamps progress (process.py:560-562, 568).
        Row {
            line: "BT 0 5 6\n",
            batch: 2,
            want: routed(Dest::Slot(0), true, false),
            cite: "process.py:560-562, 568",
        },
        Row {
            line: "BP 1 7\n",
            batch: 2,
            want: routed(Dest::Slot(1), true, false),
            cite: "process.py:560-562, 568",
        },
        // a `BDONE ` that reaches its slot also counts a slot end (process.py:563-567).
        Row {
            line: "BDONE 1 gen=4 finish=stop decode_ms=12.5\n",
            batch: 2,
            want: routed(Dest::Slot(1), true, true),
            cite: "process.py:560-568",
        },
        // an out-of-range index raises `IndexError` (process.py:562, 569-570):
        // the line falls through to the control queue, and only a slot end
        // that reached its queue counts (process.py:563-565).
        Row {
            line: "BT 2 5\n",
            batch: 2,
            want: routed(Dest::Ctl, true, false),
            cite: "process.py:562, 569-571",
        },
        Row {
            line: "BDONE 5 gen=1\n",
            batch: 2,
            want: routed(Dest::Ctl, true, false),
            cite: "process.py:562, 569-571 (no slot end without reaching the queue)",
        },
        // an unparsable index raises `ValueError` (process.py:562, 569-570),
        // and a missing field raises `IndexError` on `split()[1]`.
        Row {
            line: "BT x 5\n",
            batch: 2,
            want: routed(Dest::Ctl, true, false),
            cite: "process.py:562, 569-571",
        },
        Row {
            line: "BT\n",
            batch: 2,
            want: routed(Dest::Ctl, true, false),
            cite: "process.py:562, 569-571",
        },
        // Python's list index goes negative: `slot_q[-1]` is the last slot,
        // and only `|idx| >= len(slot_q)` raises (process.py:562).
        Row {
            line: "BT -1 5\n",
            batch: 2,
            want: routed(Dest::Slot(1), true, false),
            cite: "process.py:562",
        },
        Row {
            line: "BT -3 5\n",
            batch: 2,
            want: routed(Dest::Ctl, true, false),
            cite: "process.py:562, 569-571",
        },
    ]
}

/// Everything else: solo routing and the batched progress stamp, control
/// queue always (process.py:558-559, 571).
fn rows_control_queue() -> Vec<Row> {
    vec![
        // solo (`slot_q` false): slot lines and every other line go to the
        // control queue, and nothing stamps progress (process.py:558-560, 571).
        Row {
            line: "BT 0 5\n",
            batch: 0,
            want: routed(Dest::Ctl, false, false),
            cite: "process.py:560 (and slot_q), 571",
        },
        Row {
            line: "BDONE 1 gen=4 finish=stop decode_ms=12.5\n",
            batch: 0,
            want: routed(Dest::Ctl, false, false),
            cite: "process.py:560 (and slot_q), 571",
        },
        // every remaining line stamps progress while batched, control
        // queue always (process.py:558-559, 571).
        Row {
            line: "T 5\n",
            batch: 2,
            want: routed(Dest::Ctl, true, false),
            cite: "process.py:558-559, 571",
        },
        Row {
            line: "T 5\n",
            batch: 0,
            want: routed(Dest::Ctl, false, false),
            cite: "process.py:558, 571",
        },
    ]
}

/// The plain fall-throughs: `DONE `, a `\r\n` ending and empty lines
/// (process.py:519, 104-106, 571).
fn rows_framing() -> Vec<Row> {
    vec![
        // `DONE ` is not special in `_pump`: the control queue (process.py:571).
        Row {
            line: "DONE 5 100 1.5 2.0 stop\n",
            batch: 0,
            want: routed(Dest::Ctl, false, false),
            cite: "process.py:571",
        },
        // the `\r` a text-mode stream leaves before the `\n` is not part of
        // the line (`engine_line`, process.py:104-106, applied at 519):
        // routing sees the plain line.
        Row {
            line: "T 5\r\n",
            batch: 0,
            want: routed(Dest::Ctl, false, false),
            cite: "process.py:519, 104-106, 571",
        },
        // an empty line matches no prefix and falls through to the control
        // queue, stamped when batched like every other line (process.py:558-559, 571).
        Row {
            line: "",
            batch: 0,
            want: routed(Dest::Ctl, false, false),
            cite: "process.py:571",
        },
        Row {
            line: "",
            batch: 2,
            want: routed(Dest::Ctl, true, false),
            cite: "process.py:558-559, 571",
        },
    ]
}

/// Fix 1 (`MV1b` part 2): the `ENC ` replies' routing - the space is the
/// payload's DELIMITER, not part of the head: a bare `ENC OK` (a truncated
/// reply) goes to the encode queue like the whole ones, where its parse
/// answers nothing and the line is dropped - Python's `_encode` read loop
/// reads past a line that is neither reply (P948-962) - and `pending_ctl`
/// never sees it for the next request's core to read as a control line.
fn rows_enc_replies() -> Vec<Row> {
    vec![
        Row {
            line: "ENC OK 7 2 2 5\n",
            batch: 0,
            want: routed(Dest::Enc, false, false),
            cite: "process.py:571, 954",
        },
        Row {
            line: "ENC OK 7 2 2 5\n",
            batch: 2,
            want: routed(Dest::Enc, true, false),
            cite: "process.py:558-559, 571",
        },
        Row {
            line: "ENC ERR cannot read the image /x\n",
            batch: 0,
            want: routed(Dest::Enc, false, false),
            cite: "process.py:571, 955",
        },
        Row {
            line: "ENC ERR\n",
            batch: 0,
            want: routed(Dest::Enc, false, false),
            cite: "process.py:571, 955-956 (the bare refusal)",
        },
        Row {
            line: "ENC OK\n",
            batch: 0,
            want: routed(Dest::Enc, false, false),
            cite: "process.py:571 (the FIFO kept Python's _encode reads past)",
        },
        Row {
            line: "ENC ERR\n",
            batch: 2,
            want: routed(Dest::Enc, true, false),
            cite: "process.py:558-559, 571",
        },
    ]
}

#[test]
fn enc_reply_routing_keeps_the_space_a_delimiter() {
    for row in rows_enc_replies() {
        let got = route(row.line, row.batch);
        assert_eq!(got, row.want, "{:?} batch {} ({})", row.line, row.batch, row.cite);
    }
}

#[test]
fn route_matches_pump_branch_by_branch() {
    for row in rows() {
        let got = route(row.line, row.batch);
        assert_eq!(got, row.want, "{:?} batch {} ({})", row.line, row.batch, row.cite);
    }
}

#[tokio::test]
async fn a_cache_line_while_a_request_flows_leaves_its_lines_untouched() {
    let (request_tx, mut request_rx) = tokio::sync::mpsc::unbounded_channel();
    let (cache_tx, mut cache_rx) = tokio::sync::mpsc::unbounded_channel();
    for raw in [
        "T 5\n",
        "CACHE conversations=1 ram_mib=2 disk_conversations=0 disk_mib=0\n",
        "DONE 1 1 1.0 1.0 stop\n",
    ] {
        let routed = route(raw, 0);
        let dest = routed.dest;
        let line = RoutedLine {
            text: wire::unframe(raw).to_string(),
            dest: dest.clone(),
        };
        if dest == Dest::Cache {
            assert!(cache_tx.send(line).is_ok());
        } else if dest == Dest::Ctl {
            assert!(request_tx.send(line).is_ok());
        } else {
            panic!("unexpected destination {dest:?}");
        }
    }
    drop(request_tx);
    drop(cache_tx);
    let mut request_lines = Vec::new();
    while let Some(line) = request_rx.recv().await {
        request_lines.push(line.text);
    }
    let mut cache_lines = Vec::new();
    while let Some(line) = cache_rx.recv().await {
        cache_lines.push(line.text);
    }
    assert_eq!(request_lines, ["T 5", "DONE 1 1 1.0 1.0 stop"]);
    assert_eq!(
        cache_lines,
        ["CACHE conversations=1 ram_mib=2 disk_conversations=0 disk_mib=0"]
    );
}

#[test]
fn eof_reports_a_trailing_err() {
    // the `finally` (process.py:574-578): the last line read, when it starts
    // with `ERR`, its text after `ERR `; output closed marks `ended`.
    let mut state = ReaderState::default();
    state.note_line("BT 0 5\n");
    state.note_line("ERR out of memory\n");
    assert_eq!(state.on_eof().as_deref(), Some("out of memory"));
    assert!(state.ended());
}

#[test]
fn eof_without_a_trailing_err_is_silent() {
    let mut state = ReaderState::default();
    state.note_line("DONE 5 100 1.5 2.0 stop\n");
    assert_eq!(state.on_eof(), None);
    assert!(state.ended());
}

#[test]
fn eof_remembers_only_the_last_line() {
    // Python's `line` is re-assigned by the for-loop (process.py:518): an
    // `ERR` the loop kept reading past is not the last line at EOF.
    let mut state = ReaderState::default();
    state.note_line("ERR a request read it\n");
    state.note_line("DONE 1 2 3.0 4.0 stop\n");
    assert_eq!(state.on_eof(), None);
}

#[test]
fn eof_after_the_fatal_break_keeps_the_fatal_text() {
    // `break` (process.py:554) leaves the fatal line as the last line, and it
    // starts with `ERR`, so EOF still answers "why it exited" (process.py:577-578).
    let mut state = ReaderState::default();
    state.note_line("ERR verify: timed out at layer 4\n");
    assert_eq!(state.on_eof().as_deref(), Some("verify: timed out at layer 4"));
}

#[test]
fn eof_without_any_line() {
    // `line = None` (process.py:516): no line, no `last_err` (process.py:577 `line and`).
    let mut state = ReaderState::default();
    assert_eq!(state.on_eof(), None);
    assert!(state.ended());
}

#[test]
fn logged_unparsed_matches_the_predicate() {
    // `log_unparsed` (process.py:141-145): no `PROTOCOL_LINES` prefix
    // (process.py:137-138) and non-blank, or it logs.
    assert!(!logged_unparsed("auto flags: --x 1"));
    assert!(!logged_unparsed("INFO x=1"));
    assert!(!logged_unparsed("READY 4096"));
    assert!(!logged_unparsed("T 5"));
    assert!(!logged_unparsed("DONE 5 100 1.5 2.0 stop"));
    assert!(!logged_unparsed("ERR out of memory"));
    assert!(!logged_unparsed("PROMPT 1 5"));
    assert!(!logged_unparsed("XSLOT 0 8 3 100 50 20 1.5"));
    assert!(!logged_unparsed(""));
    assert!(!logged_unparsed("   "));
    assert!(logged_unparsed("loading the model...\n"));
    assert!(logged_unparsed("some other engine chatter"));
}
