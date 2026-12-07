//! The captured engine lines of docs/design.md §5.3, parsed by `EngineLine::parse`.

use basalt_engine::wire::EngineLine::*;
use basalt_engine::EngineLine;

fn f(s: &str) -> EngineLine {
    EngineLine::parse(s)
}

#[test]
fn ready_with_stop() {
    match f("READY 32768 stop") {
        Ready {
            max_context,
            can_stop,
        } => {
            assert_eq!(max_context, 32768);
            assert!(can_stop);
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn ready_without_stop() {
    match f("READY 8192") {
        Ready {
            max_context,
            can_stop,
        } => {
            assert_eq!(max_context, 8192);
            assert!(!can_stop);
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn info_facts() {
    match f("INFO batch_slots=2 text_prompt=1 eos_ids=1,2") {
        Info(kv) => {
            assert_eq!(
                kv,
                vec![
                    ("batch_slots".to_string(), "2".to_string()),
                    ("text_prompt".to_string(), "1".to_string()),
                    ("eos_ids".to_string(), "1,2".to_string()),
                ]
            );
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn done_full_positions() {
    // DONE generated prompt_tokens prompt_ms decode_ms finish draft_acc draft_off reused hits lookups
    //      ram_blobs file_blobs file_mb read_n offloaded windows   (process.py:739-755)
    match f("DONE 20 3000 1500.0 500.0 length 0 0 1000 0 0 0 0 0.0 2000 0") {
        Done(d) => {
            assert_eq!(d.generated, 20);
            assert_eq!(d.prompt_tokens, 3000);
            assert_eq!(d.prompt_ms, 1500.0);
            assert_eq!(d.decode_ms, 500.0);
            assert_eq!(d.finish, "length");
            assert_eq!(d.draft_acc, Some(0));
            assert_eq!(d.draft_off, Some(0));
            assert_eq!(d.reused, Some(1000), "reused is f[8]");
            assert_eq!(d.hits, Some(0));
            assert_eq!(d.lookups, Some(0));
            assert_eq!(d.read_n, Some(2000), "read_n is f[14]");
            assert_eq!(d.offloaded, Some(0));
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn done_short_leaves_the_rest_none() {
    match f("DONE 5 10 1.0 2.0 stop") {
        Done(d) => {
            assert_eq!(d.generated, 5);
            assert_eq!(d.prompt_tokens, 10);
            assert_eq!(d.prompt_ms, 1.0);
            assert_eq!(d.decode_ms, 2.0);
            assert_eq!(d.finish, "stop");
            assert_eq!(d.draft_acc, None);
            assert_eq!(d.draft_off, None);
            assert_eq!(d.reused, None);
            assert_eq!(d.hits, None);
            assert_eq!(d.lookups, None);
            assert_eq!(d.read_n, None);
            assert_eq!(d.offloaded, None);
            assert_eq!(d.windows, None);
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn bdone_full_and_short() {
    match f("BDONE 2 12 length 300.0 4 6 2 0 0 0") {
        Bdone(b) => {
            assert_eq!(b.slot, 2);
            assert_eq!(b.generated, Some(12));
            assert_eq!(b.finish, "length");
            assert_eq!(b.decode_ms, 300.0);
            assert_eq!(b.accepted, Some(4));
            assert_eq!(b.offered, Some(6));
            assert_eq!(b.windows, Some(2));
            assert_eq!(b.hits, Some(0));
            assert_eq!(b.lookups, Some(0));
            assert_eq!(b.offloaded, Some(0));
        }
        other => panic!("got {other:?}"),
    }
    match f("BDONE 1 3 stop 12.5") {
        Bdone(b) => {
            assert_eq!(b.slot, 1);
            assert_eq!(b.generated, Some(3));
            assert_eq!(b.finish, "stop");
            assert_eq!(b.decode_ms, 12.5);
            assert_eq!(b.accepted, None);
            assert_eq!(b.offered, None);
            assert_eq!(b.windows, None);
            assert_eq!(b.hits, None);
            assert_eq!(b.lookups, None);
            assert_eq!(b.offloaded, None);
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn bt_window() {
    match f("BT 1 5 6 7") {
        Bt { slot, ids } => {
            assert_eq!(slot, 1);
            assert_eq!(ids, vec![5, 6, 7]);
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn coded_err() {
    match f("ERR context_overflow prompt=40000 max_new=100 context=32768: too long") {
        Err(e) => {
            assert_eq!(e.code.as_deref(), Some("context_overflow"));
            assert_eq!(
                e.fields,
                vec![
                    ("prompt".to_string(), 40000),
                    ("max_new".to_string(), 100),
                    ("context".to_string(), 32768),
                ]
            );
            assert_eq!(e.message, "too long");
            assert!(!e.request, "an engine overflow is not the request's fault");
            assert!(!e.fatal);
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn fatal_line() {
    match f("ERR verify: timed out at layer 3") {
        Err(e) => {
            assert!(e.fatal, "FATAL_PREFIXES ends the process");
            assert_eq!(e.message, "verify: timed out at layer 3");
        }
        other => panic!("got {other:?}"),
    }
}

#[test]
fn reused_is_recognized_and_ignored() {
    assert!(matches!(f("REUSED 12"), Reused(_)), "got {:?}", f("REUSED 12"));
}

#[test]
fn unknown_line() {
    match f("the engine says something else entirely") {
        Other(s) => assert_eq!(s, "the engine says something else entirely"),
        other => panic!("got {other:?}"),
    }
}

#[test]
fn trailing_cr_is_framing() {
    assert!(matches!(
        f("READY 32768 stop\r\n"),
        Ready {
            max_context: 32768,
            can_stop: true
        }
    ));
    match f("INFO batch_slots=2\r\n") {
        Info(kv) => assert_eq!(kv, vec![("batch_slots".to_string(), "2".to_string())]),
        other => panic!("got {other:?}"),
    }
}

#[test]
fn cr_inside_a_line_is_data() {
    match f("ERR bad request: nope\rstill here") {
        Err(e) => {
            assert!(!e.fatal);
            assert!(e.request, "a REQUEST_ERRS prefix is a 400");
            assert_eq!(e.message, "bad request: nope\rstill here");
        }
        other => panic!("got {other:?}"),
    }
}
#[test]
fn the_rest_of_the_kinds() {
    // process.py:117-129 and 393-394: the lines before and after READY
    match f("auto flags: peer-exclusive off, pool-workers 4") {
        AutoFlags(s) => assert_eq!(s, "peer-exclusive off, pool-workers 4"),
        other => panic!("got {other:?}"),
    }
    match f("VIDEO off") {
        Video { state } => assert_eq!(state, "off"),
        other => panic!("got {other:?}"),
    }
    // the prompt-read lines: PT, PP, PL, RESUME
    match f("PT 12 -1") {
        Pt { n, max_new } => {
            assert_eq!(n, 12);
            assert_eq!(max_new, -1);
        }
        other => panic!("got {other:?}"),
    }
    match f("PP 100 400 250.5 399.2") {
        Pp { read, total, ms, tok_s } => {
            assert_eq!((read, total), (100, 400));
            assert_eq!(ms, Some(250.5));
            assert_eq!(tok_s, Some(399.2));
        }
        other => panic!("got {other:?}"),
    }
    assert!(matches!(f("PP 3 4"), Pp { read: 3, total: 4, ms: None, tok_s: None }), "PP without ms");
    match f("PL 120 400 300.0 400.0") {
        Pl { position, total, ms, tok_s } => {
            assert_eq!((position, total), (120, 400));
            assert_eq!(ms, Some(300.0));
            assert_eq!(tok_s, Some(400.0));
        }
        other => panic!("got {other:?}"),
    }
    assert!(matches!(f("RESUME 64"), Resume(Some(64))));
    // logprobs and the token they precede
    match f("P 12 -0.5 7:-3.25 9:-9.5") {
        Logprobs(Some(lp)) => {
            assert_eq!(lp.id, 12);
            assert_eq!(lp.lp, -0.5);
            assert_eq!(lp.alts, vec![(7, -3.25), (9, -9.5)]);
        }
        other => panic!("got {other:?}"),
    }
    assert!(matches!(f("P nonsense"), Logprobs(None)), "a malformed P line is recognized, not unknown");
    assert!(matches!(f("T 12"), Token(12)));
    // a held prompt's answer, and its refusal
    assert!(matches!(f("PROMPT 7 12"), PromptHandle { handle: 7, n: 12 }));
    match f("PROMPT ERR  prompt (4 tokens) is too short") {
        PromptErr(s) => assert_eq!(s, "prompt (4 tokens) is too short"),
        other => panic!("got {other:?}"),
    }
    match f("PMATCH 7 3:12 0:0") {
        Pmatch { handle, pairs } => {
            assert_eq!(handle, 7);
            assert_eq!(pairs, vec![(3, 12), (0, 0)]);
        }
        other => panic!("got {other:?}"),
    }
    // the batch scheduler's lines
    assert!(matches!(f("BADM 2 1"), Badm { slot: 2, code: 1 }));
    assert!(matches!(f("BWAIT 3"), Bwait(3)));
    match f("BP 1 12 -0.5 7:-3.25") {
        Bp { slot, logprobs: Some(lp) } => {
            assert_eq!(slot, 1);
            assert_eq!(lp.id, 12);
        }
        other => panic!("got {other:?}"),
    }
    assert!(matches!(f("YIELDED 2 128"), Yielded { slot: 2, read: 128 }));
    // the replies and the console's figures
    match f("CONV parked=1 bytes=2048 evictions=0 refused=0 restored=2 restored_ms=1.5") {
        Conv(kv) => assert_eq!(kv.len(), 6),
        other => panic!("got {other:?}"),
    }
    match f("VRAM expert_slots=4 vram_free_mib=1024") {
        Vram(kv) => assert_eq!(kv, vec![("expert_slots".to_string(), "4".to_string()), ("vram_free_mib".to_string(), "1024".to_string())]),
        other => panic!("got {other:?}"),
    }
    match f("TRACE path=/tmp/ring.basalt") {
        TraceOk(p) => assert_eq!(p, "/tmp/ring.basalt"),
        other => panic!("got {other:?}"),
    }
    assert!(matches!(f("TRACE ERR the recorder is off"), TraceErr(s) if s == "the recorder is off"));
    assert!(matches!(f("ENC OK 3 640 480 12.5"), EncOk(s) if s == "3 640 480 12.5"));
    assert!(matches!(f("ENC ERR cannot read it"), EncErr(s) if s == "cannot read it"));
    for (line, kind) in [
        ("XSLOT 0 run=1 tok=12", 0),
        ("XMAP 0 1 2", 1),
        ("XGAP 0 1.5", 2),
    ] {
        let got = f(line);
        match kind {
            0 => assert!(matches!(got, Xslot(s) if s == line), "XSLOT"),
            1 => assert!(matches!(got, Xmap(s) if s == line), "XMAP"),
            _ => assert!(matches!(got, Xgap(s) if s == line), "XGAP"),
        }
    }
}

#[test]
fn err_classification() {
    // a REQUEST_ERRS prefix is the request's fault (process.py:198-200, 203-208).  The prefixes are matched against
    // the message `split_err` leaves, so "sampling " needs the space: "ERR sampling: ..." is an engine error there too
    for text in [
        "ERR prompt (4 tokens) is too short",
        "ERR bad request: no such model",
        "ERR sampling temperature is out of range",
        "ERR logit_bias: it bans every token",
        "ERR grammar: the schema does not compile",
        "ERR ppl: the prompt is too long",
        "ERR a token id is outside the vocabulary",
        "ERR this engine was started without --vision",
        "ERR the prompt cannot end in an image",
    ] {
        match f(text) {
            Err(e) => assert!(e.request, "{text} should be a request error"),
            other => panic!("got {other:?}"),
        }
    }
    // any other ERR is the engine's own failure
    match f("ERR cudaErrorMemoryAllocation: out of memory") {
        Err(e) => {
            assert!(!e.request);
            assert!(!e.fatal);
            assert_eq!(e.message, "cudaErrorMemoryAllocation: out of memory");
            assert_eq!(e.code, None);
        }
        other => panic!("got {other:?}"),
    }
    // the coded form with a field that is not an integer is not coded at all (errors.py:9-24)
    match f("ERR context_overflow prompt=abc: too long") {
        Err(e) => {
            assert_eq!(e.code, None);
            assert!(e.fields.is_empty());
            assert_eq!(e.message, "context_overflow prompt=abc: too long");
        }
        other => panic!("got {other:?}"),
    }
    // every FATAL_PREFIXES entry ends the process
    for text in [
        "ERR verify: timed out at layer 3",
        "ERR verify batch: timed out at layer 1",
        "ERR verify: an earlier window never finished",
        "ERR verify batch: an earlier window never finished",
    ] {
        match f(text) {
            Err(e) => assert!(e.fatal, "{text} should be fatal"),
            other => panic!("got {other:?}"),
        }
    }
}
