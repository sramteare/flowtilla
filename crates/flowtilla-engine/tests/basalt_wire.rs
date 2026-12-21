//! The wire codec as the prototype tested it: the captured engine lines of docs/design.md §5.3 parsed by
//! `EngineLine::parse` (the prototype's `tests/lines.rs`), and the commands pinned against the strings process.py
//! writes to the engine's stdin (the prototype's `tests/commands.rs`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;

use serde_json::Value;

use flowtilla_engine::basalt::wire::{bdone_last, note_bdone, parse_done, py_split, Last};
use flowtilla_engine::basalt::wire::{
    cache_answer, py_decimal_digit_ranges, py_other_digit_ranges, CacheRefusal, CacheValue, Command, EngineLine,
    EngineLine::*, Ids, PmatchEntry,
};

fn parse(s: &str) -> EngineLine {
    EngineLine::parse(s)
}

fn write(c: &Command) -> String {
    c.to_line()
}

#[test]
fn ready_with_stop() {
    let got = parse("READY 32768 stop");
    if let Ready { max_context, can_stop } = got {
        assert_eq!(max_context, 32768);
        assert!(can_stop);
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn ready_without_stop() {
    let got = parse("READY 8192");
    if let Ready { max_context, can_stop } = got {
        assert_eq!(max_context, 8192);
        assert!(!can_stop);
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn info_facts() {
    let got = parse("INFO batch_slots=2 text_prompt=1 eos_ids=1,2");
    if let Info(kv) = got {
        assert_eq!(
            kv,
            vec![
                ("batch_slots".to_string(), "2".to_string()),
                ("text_prompt".to_string(), "1".to_string()),
                ("eos_ids".to_string(), "1,2".to_string()),
            ]
        );
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn done_full_positions() {
    // DONE generated prompt_tokens prompt_ms decode_ms finish draft_acc draft_off reused hits lookups
    //      ram_blobs file_blobs file_mb read_n offloaded windows   (process.py:739-755)
    let got = parse("DONE 20 3000 1500.0 500.0 length 0 0 1000 0 0 0 0 0.0 2000 0");
    if let Done(d) = got {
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
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn done_short_leaves_the_rest_none() {
    let got = parse("DONE 5 10 1.0 2.0 stop");
    if let Done(d) = got {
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
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn bdone_full_and_short() {
    let got = parse("BDONE 2 12 length 300.0 4 6 2 0 0 0");
    if let Bdone(b) = got {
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
    } else {
        panic!("got {got:?}");
    }
    let got = parse("BDONE 1 3 stop 12.5");
    if let Bdone(b) = got {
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
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn bt_window() {
    let got = parse("BT 1 5 6 7");
    if let Bt { slot, ids } = got {
        assert_eq!(slot, 1);
        assert_eq!(ids, vec![5, 6, 7]);
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn coded_err() {
    let got = parse("ERR context_overflow prompt=40000 max_new=100 context=32768: too long");
    if let Err(e) = got {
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
        // A coded `context_overflow` with its fields is the request's fault
        // (`request_err`, process_lines.py 162-163), whatever the message says.
        assert!(e.request, "a coded overflow with its fields is the request's fault");
        assert!(!e.fatal);
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn fatal_line() {
    let got = parse("ERR verify: timed out at layer 3");
    if let Err(e) = got {
        assert!(e.fatal, "FATAL_PREFIXES ends the process");
        assert_eq!(e.message, "verify: timed out at layer 3");
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn reused_is_recognized_and_ignored() {
    assert!(matches!(parse("REUSED 12"), Reused(_)), "got {:?}", parse("REUSED 12"));
}

#[test]
fn unknown_line() {
    let got = parse("the engine says something else entirely");
    if let Other(s) = got {
        assert_eq!(s, "the engine says something else entirely");
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn trailing_cr_is_framing() {
    assert!(matches!(
        parse("READY 32768 stop\r\n"),
        Ready {
            max_context: 32768,
            can_stop: true
        }
    ));
    let got = parse("INFO batch_slots=2\r\n");
    if let Info(kv) = got {
        assert_eq!(kv, vec![("batch_slots".to_string(), "2".to_string())]);
    } else {
        panic!("got {got:?}");
    }
}

#[test]
fn cr_inside_a_line_is_data() {
    let got = parse("ERR bad request: nope\rstill here");
    if let Err(e) = got {
        assert!(!e.fatal);
        assert!(e.request, "a REQUEST_ERRS prefix is a 400");
        assert_eq!(e.message, "bad request: nope\rstill here");
    } else {
        panic!("got {got:?}");
    }
}
#[test]
fn the_rest_of_the_kinds() {
    kinds_before_and_after_ready();
    kinds_prompt_reads_batch_and_replies();
}

fn kinds_before_and_after_ready() {
    // process.py:117-129 and 393-394: the lines before and after READY
    let got = parse("auto flags: peer-exclusive off, pool-workers 4");
    if let AutoFlags(s) = got {
        assert_eq!(s, "peer-exclusive off, pool-workers 4");
    } else {
        panic!("got {got:?}");
    }
    let got = parse("VIDEO off");
    if let Video { state } = got {
        assert_eq!(state, "off");
    } else {
        panic!("got {got:?}");
    }
    // the prompt-read lines: PT, PP, PL, RESUME
    let got = parse("PT 12 -1");
    if let Pt { n, max_new } = got {
        assert_eq!(n, 12);
        assert_eq!(max_new, -1);
    } else {
        panic!("got {got:?}");
    }
    let got = parse("PP 100 400 250.5 399.2");
    if let Pp { read, total, ms, tok_s } = got {
        assert_eq!((read, total), (100, 400));
        assert_eq!(ms, Some(250.5));
        assert_eq!(tok_s, Some(399.2));
    } else {
        panic!("got {got:?}");
    }
    assert!(
        matches!(
            parse("PP 3 4"),
            Pp {
                read: 3,
                total: 4,
                ms: None,
                tok_s: None
            }
        ),
        "PP without ms"
    );
    let got = parse("PL 120 400 300.0 400.0");
    if let Pl {
        position,
        total,
        ms,
        tok_s,
    } = got
    {
        assert_eq!((position, total), (120, 400));
        assert_eq!(ms, Some(300.0));
        assert_eq!(tok_s, Some(400.0));
    } else {
        panic!("got {got:?}");
    }
    assert!(matches!(parse("RESUME 64"), Resume(Some(64))));
    // logprobs and the token they precede
    let got = parse("P 12 -0.5 7:-3.25 9:-9.5");
    if let Logprobs(Some(lp)) = got {
        assert_eq!(lp.id, 12);
        assert_eq!(lp.lp, -0.5);
        assert_eq!(lp.alts, vec![(7, -3.25), (9, -9.5)]);
    } else {
        panic!("got {got:?}");
    }
    assert!(
        matches!(parse("P nonsense"), Logprobs(None)),
        "a malformed P line is recognized, not unknown"
    );
    assert!(matches!(parse("T 12"), Token(12)));
}

fn kinds_prompt_reads_batch_and_replies() {
    // a held prompt's answer, and its refusal
    assert!(matches!(parse("PROMPT 7 12"), PromptHandle { handle: 7, n: 12 }));
    let got = parse("PROMPT ERR  prompt (4 tokens) is too short");
    if let PromptErr(s) = got {
        assert_eq!(s, "prompt (4 tokens) is too short");
    } else {
        panic!("got {got:?}");
    }
    let got = parse("PMATCH 7 3:12 0:0");
    if let Pmatch { handle, entries, .. } = got {
        assert_eq!(handle, 7);
        assert_eq!(
            entries,
            vec![
                Ok(PmatchEntry {
                    matched: 3,
                    held: 12,
                    turn: false
                }),
                Ok(PmatchEntry {
                    matched: 0,
                    held: 0,
                    turn: false
                })
            ]
        );
    } else {
        panic!("got {got:?}");
    }
    // the batch scheduler's lines
    assert!(matches!(parse("BADM 2 1"), Badm { slot: 2, code: 1 }));
    assert!(matches!(parse("BWAIT 3"), Bwait(3)));
    let got = parse("BP 1 12 -0.5 7:-3.25");
    if let Bp {
        slot,
        logprobs: Some(lp),
    } = got
    {
        assert_eq!(slot, 1);
        assert_eq!(lp.id, 12);
    } else {
        panic!("got {got:?}");
    }
    assert!(matches!(parse("YIELDED 2 128"), Yielded { slot: 2, read: 128 }));
    // the replies and the console's figures
    let got = parse("CONV parked=1 bytes=2048 evictions=0 refused=0 restored=2 restored_ms=1.5");
    if let Conv(kv) = got {
        assert_eq!(kv.len(), 6);
    } else {
        panic!("got {got:?}");
    }
    let got = parse("VRAM expert_slots=4 vram_free_mib=1024");
    if let Vram(kv) = got {
        assert_eq!(
            kv,
            vec![
                ("expert_slots".to_string(), "4".to_string()),
                ("vram_free_mib".to_string(), "1024".to_string())
            ]
        );
    } else {
        panic!("got {got:?}");
    }
    let got = parse("TRACE path=/tmp/ring.basalt");
    if let TraceOk(p) = got {
        assert_eq!(p, "/tmp/ring.basalt");
    } else {
        panic!("got {got:?}");
    }
    assert!(matches!(parse("TRACE ERR the recorder is off"), TraceErr(s) if s == "the recorder is off"));
    // `ENC OK <n> ...` keeps `line[4:]` (process.py:954): the `ENC ` tag comes off,
    // `OK <n> ...` stays - the `OK` the vision cache's `reply_tokens` (vision.py:730) reads.
    assert!(matches!(parse("ENC OK 3 640 480 12.5"), EncOk(s) if s == "OK 3 640 480 12.5"));
    assert!(matches!(parse("ENC ERR cannot read it"), EncErr(s) if s == "cannot read it"));
    for (line, kind) in [("XSLOT 0 run=1 tok=12", 0), ("XMAP 0 1 2", 1), ("XGAP 0 1.5", 2)] {
        let got = parse(line);
        match kind {
            0 => assert!(matches!(got, Xslot(s) if s == line), "XSLOT"),
            1 => assert!(matches!(got, Xmap(s) if s == line), "XMAP"),
            _ => assert!(matches!(got, Xgap(s) if s == line), "XGAP"),
        }
    }
}

fn entry(matched: i64, held: i64, turn: bool) -> PmatchEntry {
    PmatchEntry { matched, held, turn }
}

#[test]
fn pmatch_a_malformed_pair_is_an_err_entry_not_a_whole_line_refusal() {
    // process.py:1925-1938 reads the pairs positionally, one per slot: the bad word is an
    // `Err` entry carrying it, the words around it still read.
    if let Pmatch { handle, entries, .. } = parse("PMATCH 7 3:4 x 5:6") {
        assert_eq!(handle, 7);
        assert_eq!(
            entries,
            vec![
                Ok(entry(3, 4, false)),
                Result::Err("x".to_string()),
                Ok(entry(5, 6, false))
            ]
        );
    } else {
        panic!("not a PMATCH line");
    }
    if let Pmatch { handle, entries, .. } = parse("PMATCH 7 3:4 5:6") {
        assert_eq!(handle, 7);
        assert_eq!(entries, vec![Ok(entry(3, 4, false)), Ok(entry(5, 6, false))]);
    } else {
        panic!("not a PMATCH line");
    }
}

#[test]
fn pmatch_turn_positions_are_read_and_the_suffix_comes_off() {
    // process_slots.py:326-330 (`_meet`): a `:turn` suffix comes off once, and its position is
    // recorded before the rest must be exactly `int:int`.
    if let Pmatch { handle, entries, .. } = parse("PMATCH 7 3:4:turn 5:6") {
        assert_eq!(handle, 7);
        assert_eq!(entries, vec![Ok(entry(3, 4, true)), Ok(entry(5, 6, false))]);
    } else {
        panic!("not a PMATCH line");
    }
    // an old engine's line carries no `:turn`: the entries read as before, no turns
    if let Pmatch { entries, .. } = parse("PMATCH 7 3:4 5:6") {
        assert_eq!(entries, vec![Ok(entry(3, 4, false)), Ok(entry(5, 6, false))]);
    } else {
        panic!("not a PMATCH line");
    }
    // a mix: the `:turn` entries, in order
    if let Pmatch { entries, .. } = parse("PMATCH 7 1:2:turn 3:4 5:6:turn") {
        assert_eq!(
            entries,
            vec![Ok(entry(1, 2, true)), Ok(entry(3, 4, false)), Ok(entry(5, 6, true))]
        );
    } else {
        panic!("not a PMATCH line");
    }
}

#[test]
fn pmatch_a_malformed_turn_entry_is_an_err_entry() {
    // the rest of a `:turn` entry must still be exactly `int:int`, and `:turn` comes off once:
    // a malformed entry is an `Err` carrying the word, the following entries still read.
    for bad in [
        "3:4:x",
        "3:turn",
        "3:4:turn:turn",
        ":turn",
        "3:4turn",
        "3:4:TURN",
        "3:4:5",
    ] {
        let line = format!("PMATCH 7 {bad} 5:6 0:0");
        if let Pmatch { handle, entries, .. } = parse(&line) {
            assert_eq!(handle, 7, "{bad}");
            assert_eq!(
                entries,
                vec![
                    Result::Err(bad.to_string()),
                    Ok(entry(5, 6, false)),
                    Ok(entry(0, 0, false))
                ],
                "{bad}: the entry must be refused"
            );
        } else {
            panic!("not a PMATCH line: {bad}");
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
        let got = parse(text);
        if let Err(e) = got {
            assert!(e.request, "{text} should be a request error");
        } else {
            panic!("got {got:?}");
        }
    }
    // any other ERR is the engine's own failure
    let got = parse("ERR cudaErrorMemoryAllocation: out of memory");
    if let Err(e) = got {
        assert!(!e.request);
        assert!(!e.fatal);
        assert_eq!(e.message, "cudaErrorMemoryAllocation: out of memory");
        assert_eq!(e.code, None);
    } else {
        panic!("got {got:?}");
    }
    // the coded form with a field that is not an integer is not coded at all (errors.py:9-24)
    let got = parse("ERR context_overflow prompt=abc: too long");
    if let Err(e) = got {
        assert_eq!(e.code, None);
        assert_eq!(e.fields, [] as [(String, i64); 0]);
        assert_eq!(e.message, "context_overflow prompt=abc: too long");
    } else {
        panic!("got {got:?}");
    }
    // every FATAL_PREFIXES entry ends the process
    for text in [
        "ERR verify: timed out at layer 3",
        "ERR verify batch: timed out at layer 1",
        "ERR verify: an earlier window never finished",
        "ERR verify batch: an earlier window never finished",
    ] {
        let got = parse(text);
        if let Err(e) = got {
            assert!(e.fatal, "{text} should be fatal");
        } else {
            panic!("got {got:?}");
        }
    }
}

#[test]
fn gen_and_geni() {
    assert_eq!(
        write(&Command::Gen {
            max_new: 300,
            keys: " temperature=0.7".into(),
            ids: Ids::Plain(vec![1, 2, 3])
        }),
        "GEN 300 temperature=0.7 1,2,3\n"
    );
    assert_eq!(
        write(&Command::Gen {
            max_new: 300,
            keys: String::new(),
            ids: Ids::Plain(vec![7])
        }),
        "GEN 300 7\n"
    );
    assert_eq!(
        write(&Command::GenI {
            max_new: 300,
            keys: String::new(),
            embeddings: "/m/img.bin".into(),
            ids: Ids::Plain(vec![1, 2])
        }),
        "GENI 300 /m/img.bin 1,2\n"
    );
    // process.py:2018 puts a space after the keys even when they are empty: `GENI {max_new}{keys} {embeddings}`
    assert_eq!(
        write(&Command::Gen {
            max_new: 1,
            keys: String::new(),
            ids: Ids::Held {
                handle: 7,
                extra: vec![4, 5]
            }
        }),
        "GEN 1 #7+4,5\n"
    );
    assert_eq!(
        write(&Command::Gen {
            max_new: 1,
            keys: String::new(),
            ids: Ids::Held {
                handle: 7,
                extra: vec![]
            }
        }),
        "GEN 1 #7\n"
    );
}

#[test]
fn gent_header_and_body() {
    let c = Command::GenT {
        max_new: 300,
        keys: " top_p=0.9".into(),
        clip: true,
        plain: vec![(0, 5)],
        cuts: vec![],
        body: b"hello".to_vec(),
    };
    let (head, body) = c.to_parts();
    assert_eq!(head, "GENT 300 top_p=0.9 clip=1 5 plain=0:5");
    assert_eq!(body.as_deref(), Some(&b"hello"[..]));
    // to_line is the header line alone; the bytes follow it, so a writer uses to_parts (process.py:2026-2028)
    assert_eq!(c.to_line(), "GENT 300 top_p=0.9 clip=1 5 plain=0:5\n");
    // no clip, no spans, and the byte count is the UTF-8 length (process.py:2026-2027)
    let c = Command::GenT {
        max_new: 8,
        keys: String::new(),
        clip: false,
        plain: vec![],
        cuts: vec![],
        body: "héllo".as_bytes().to_vec(),
    };
    assert_eq!(c.to_line(), "GENT 8 6\n");
    assert_eq!(c.to_parts().1.as_deref(), Some("héllo".as_bytes()));
    // the ` cut=` word comes right after ` plain=`, only when there are cuts (prompt.py:91-95)
    let c = Command::GenT {
        max_new: 8,
        keys: " top_p=0.9".into(),
        clip: true,
        plain: vec![(0, 5)],
        cuts: vec![40, 80],
        body: b"hello".to_vec(),
    };
    assert_eq!(c.to_line(), "GENT 8 top_p=0.9 clip=1 5 plain=0:5 cut=40,80\n");
}

#[test]
fn prompt_and_prompti() {
    let c = Command::Prompt {
        plain: vec![(2, 4)],
        cuts: vec![],
        body: b"abc".to_vec(),
    };
    assert_eq!(c.to_line(), "PROMPT 3 plain=2:4\n");
    assert_eq!(c.to_parts().1.as_deref(), Some(&b"abc"[..]));
    assert_eq!(
        write(&Command::Prompt {
            plain: vec![],
            cuts: vec![],
            body: vec![]
        }),
        "PROMPT 0\n"
    );
    // ` plain=` then ` cut=`, each only when non-empty (prompt.py:91-95); the n is the body's byte count
    assert_eq!(
        write(&Command::Prompt {
            plain: vec![(0, 5)],
            cuts: vec![40, 80],
            body: b"hello".to_vec()
        }),
        "PROMPT 5 plain=0:5 cut=40,80\n"
    );
    assert_eq!(
        write(&Command::Prompt {
            plain: vec![],
            cuts: vec![3],
            body: b"hi".to_vec()
        }),
        "PROMPT 2 cut=3\n"
    );
    assert_eq!(
        write(&Command::PromptI {
            ids: vec![1, 2, 3],
            img: false
        }),
        "PROMPTI 1,2,3\n"
    );
    assert_eq!(
        write(&Command::PromptI {
            ids: vec![9],
            img: true
        }),
        "PROMPTI img 9\n"
    );
}

#[test]
fn batch_and_slot_commands() {
    assert_eq!(write(&Command::PMatch { handle: 7 }), "PMATCH 7\n");
    assert_eq!(write(&Command::PFree { handle: 7 }), "PFREE 7\n");
    assert_eq!(
        write(&Command::SGen {
            slot: 2,
            max_new: 300,
            keys: String::new(),
            ids: Ids::Plain(vec![1, 2])
        }),
        "SGEN 2 300 1,2\n"
    );
    assert_eq!(
        write(&Command::SGenI {
            slot: 2,
            max_new: 300,
            keys: " seed=5".into(),
            embeddings: "/m/e.bin".into(),
            ids: Ids::Plain(vec![1])
        }),
        "SGENI 2 300 seed=5 /m/e.bin 1\n"
    );
    assert_eq!(
        write(&Command::BGen {
            slot: 1,
            max_new: 300,
            keys: String::new(),
            more: true,
            ids: Ids::Held {
                handle: 7,
                extra: vec![]
            }
        }),
        "BGEN 1 300 more=1 #7\n"
    );
    assert_eq!(
        write(&Command::BGenI {
            slot: 1,
            max_new: 30,
            keys: String::new(),
            more: false,
            embeddings: "/m/e.bin".into(),
            ids: Ids::Held {
                handle: 7,
                extra: vec![4]
            }
        }),
        "BGENI 1 30 /m/e.bin #7+4\n"
    );
    assert_eq!(write(&Command::Stop), "STOP\n");
    assert_eq!(write(&Command::BStop { slot: 3 }), "BSTOP 3\n");
    assert_eq!(write(&Command::BYield { slot: 1 }), "BYIELD 1\n");
}

#[test]
fn control_commands() {
    assert_eq!(write(&Command::Vram(None)), "VRAM\n");
    assert_eq!(write(&Command::Vram(Some(2048))), "VRAM 2048\n");
    assert_eq!(write(&Command::Sleep), "SLEEP\n");
    assert_eq!(write(&Command::Wake), "WAKE\n");
    assert_eq!(write(&Command::Trace), "TRACE\n");
    assert_eq!(write(&Command::CacheClear), "CACHE CLEAR\n");
    assert_eq!(write(&Command::Stats), "STATS\n");
    assert_eq!(write(&Command::Quit), "QUIT\n");
    assert_eq!(
        write(&Command::Enc(vec![
            ("a.png".to_string(), "a.out".to_string()),
            ("b.png".to_string(), "b.out".to_string())
        ])),
        "ENC a.png a.out b.png b.out\n"
    );
    // process.py:903 right-trims, so an empty `words` leaves no trailing space
    assert_eq!(
        write(&Command::EncV {
            video: "v.mp4".into(),
            out: "o.rec".into(),
            words: String::new()
        }),
        "ENCV v.mp4 o.rec\n"
    );
    assert_eq!(
        write(&Command::EncV {
            video: "v.mp4".into(),
            out: "o.rec".into(),
            words: "--fps 2".into()
        }),
        "ENCV v.mp4 o.rec --fps 2\n"
    );
    // process.py:903 only right-trims, so a leading space in `words` stays
    assert_eq!(
        write(&Command::EncV {
            video: "v.mp4".into(),
            out: "o.rec".into(),
            words: " --fps 2 ".into()
        }),
        "ENCV v.mp4 o.rec  --fps 2\n"
    );
}

/// The `rust_differs` case documented on `CacheValue::Int`.
const CACHE_RUST_DIFFERS: &[&str] = &["CACHE n=18446744073709551616\n"];

#[test]
fn cache_clear_answers_match_the_python_golden() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/cache_clear/answers.json");
    let golden: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    for row in golden["answers"].as_array().unwrap() {
        let line = row["line"].as_str().unwrap();
        let got = cache_answer(line);
        if CACHE_RUST_DIFFERS.contains(&line) {
            let object = row
                .get("result")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{line:?}: expected Python integer result"));
            assert!(
                !object.is_empty() && object.values().all(Value::is_number),
                "{line:?}: expected Python integer figures"
            );
            assert!(
                matches!(&got, std::result::Result::Err(CacheRefusal::BadNumber(_))),
                "{line:?}"
            );
            continue;
        }
        if let Some(result) = row.get("result") {
            let got = got.unwrap();
            let object = result.as_object().unwrap();
            assert_eq!(got.len(), object.len(), "{line:?}");
            let mut keys = Vec::new();
            for token in py_split(line).into_iter().skip(1) {
                let key = token.split_once('=').map_or(token, |(key, _)| key);
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
            assert_eq!(
                got.iter().map(|(key, _)| key.as_str()).collect::<Vec<_>>(),
                keys,
                "{line:?}: insertion order"
            );
            for (key, value) in got {
                let expected = object.get(&key).unwrap();
                match value {
                    CacheValue::Int(got) => assert_eq!(expected.as_u64(), Some(got), "{line:?}: {key}"),
                    CacheValue::Text(got) => {
                        assert_eq!(expected.as_str(), Some(got.as_str()), "{line:?}: {key}");
                    }
                }
            }
        } else {
            let error = row["error"].as_array().unwrap();
            assert_eq!(error[0].as_str(), Some("ValueError"), "{line:?}");
            let expected = error[1].as_str().unwrap();
            let err = got.unwrap_err();
            if expected.starts_with("invalid literal") {
                assert!(matches!(&err, CacheRefusal::BadNumber(_)), "{line:?}");
            } else {
                assert!(matches!(&err, CacheRefusal::Refused(_)), "{line:?}");
            }
            assert_eq!(err.to_string(), expected, "{line:?}");
        }
    }
    for row in golden["routes"].as_array().unwrap() {
        let line = row["route_line"].as_str().unwrap();
        let want = row["to_cache"].as_bool().unwrap();
        let got = parse(line);
        assert_eq!(matches!(&got, EngineLine::Cache(_)), want, "{line:?}");
        if let EngineLine::Cache(text) = got {
            assert_eq!(text, line.trim(), "{line:?}");
        }
    }
}

#[test]
fn cache_clear_digit_tables_match_the_python_golden() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/cache_clear/answers.json");
    let golden: Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let ranges = |key| {
        golden[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|range| {
                let range = range.as_array().unwrap();
                (
                    u32::try_from(range[0].as_u64().unwrap()).unwrap(),
                    u32::try_from(range[1].as_u64().unwrap()).unwrap(),
                )
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(py_decimal_digit_ranges().to_vec(), ranges("decimal_ranges"));
    assert_eq!(py_other_digit_ranges().to_vec(), ranges("other_digit_ranges"));
}

#[test]
fn cache_answer_keeps_dict_order_and_the_last_duplicate_value() {
    assert_eq!(
        cache_answer("CACHE a=1 b=x a=2").unwrap(),
        vec![
            ("a".to_string(), CacheValue::Int(2)),
            ("b".to_string(), CacheValue::Text("x".to_string())),
        ]
    );
}

/// One of the golden tables under `tests/data/basalt/`.
fn golden(name: &str) -> Value {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/basalt/");
    serde_json::from_str(&fs::read_to_string(format!("{dir}{name}")).unwrap()).unwrap()
}

/// A golden `last`/`prior_last` object as a `Last`: a key absent from the object is `None`.
fn last_from_json(v: &Value) -> Last {
    Last {
        generated: v.get("generated").and_then(Value::as_i64),
        prompt_tokens: v.get("prompt_tokens").and_then(Value::as_i64),
        drafts_accepted: v.get("drafts_accepted").and_then(Value::as_i64),
        drafts_offered: v.get("drafts_offered").and_then(Value::as_i64),
        reused: v.get("reused").and_then(Value::as_i64),
        hits: v.get("hits").and_then(Value::as_i64),
        lookups: v.get("lookups").and_then(Value::as_i64),
        file_reads: v.get("file_reads").and_then(Value::as_i64),
        prompt_read: v.get("prompt_read").and_then(Value::as_i64),
        offloaded: v.get("offloaded").and_then(Value::as_i64),
        windows: v.get("windows").and_then(Value::as_i64),
        prompt_ms: v.get("prompt_ms").and_then(Value::as_f64),
        decode_ms: v.get("decode_ms").and_then(Value::as_f64),
        finish: v.get("finish").and_then(Value::as_str).map(str::to_string),
    }
}

/// A `Last` as (field, `Debug` text) pairs, so a comparison can name the field that differs.
fn last_fields(l: &Last) -> [(&'static str, String); 14] {
    [
        ("generated", format!("{:?}", l.generated)),
        ("prompt_tokens", format!("{:?}", l.prompt_tokens)),
        ("drafts_accepted", format!("{:?}", l.drafts_accepted)),
        ("drafts_offered", format!("{:?}", l.drafts_offered)),
        ("reused", format!("{:?}", l.reused)),
        ("hits", format!("{:?}", l.hits)),
        ("lookups", format!("{:?}", l.lookups)),
        ("file_reads", format!("{:?}", l.file_reads)),
        ("prompt_read", format!("{:?}", l.prompt_read)),
        ("offloaded", format!("{:?}", l.offloaded)),
        ("windows", format!("{:?}", l.windows)),
        ("prompt_ms", format!("{:?}", l.prompt_ms)),
        ("decode_ms", format!("{:?}", l.decode_ms)),
        ("finish", format!("{:?}", l.finish)),
    ]
}

/// One `name: field got X want Y` line per field the two `Last`s disagree on; these golden floats are short
/// decimals that parse exactly, so text equality after `Debug` is field equality.
fn last_mismatches(name: &str, got: &Last, want: &Last) -> Vec<String> {
    let mut out = Vec::new();
    for ((field, g), (_, w)) in last_fields(got).into_iter().zip(last_fields(want)) {
        if g != w {
            out.push(format!("{name}: {field} got {g} want {w}"));
        }
    }
    out
}

fn print_and_fail(mismatches: &[String], what: &str) {
    for m in mismatches {
        println!("{m}");
    }
    assert!(mismatches.is_empty(), "{} {what}", mismatches.len());
}

#[test]
fn done_goldens() {
    // every case of `done_lines.json` against `parse_done` (process.py:750-768).
    let cases = golden("done_lines.json")["cases"].as_array().unwrap().clone();
    assert_eq!(cases.len(), 36, "the golden table's case count");
    let mut bad: Vec<String> = Vec::new();
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let line = c["line"].as_str().unwrap();
        if c.get("error").is_some() {
            if let Ok(got) = parse_done(line) {
                bad.push(format!(
                    "{name}: {} {:?} should be an error ({}), got {got:?}",
                    c["name"], line, c["error"]
                ));
            }
            continue;
        }
        let want = last_from_json(&c["last"]);
        match parse_done(line) {
            Ok(got) => bad.extend(last_mismatches(name, &got, &want)),
            core::result::Result::Err(e) => bad.push(format!("{name}: {line:?} failed: {e}")),
        }
        if !matches!(EngineLine::parse(line), Done(_)) {
            bad.push(format!("{name}: EngineLine::parse is not Done for {line:?}"));
        }
    }
    print_and_fail(&bad, "done-golden mismatches");
}

#[test]
fn bdone_goldens() {
    // every case of `bdone_lines.json` against `note_bdone` and `bdone_last` (process.py:1267-1286).
    let cases = golden("bdone_lines.json")["cases"].as_array().unwrap().clone();
    assert_eq!(cases.len(), 24, "the golden table's case count");
    let mut bad: Vec<String> = Vec::new();
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let f = py_split(c["line"].as_str().unwrap());
        let note = c["note_bdone"].as_array().unwrap().clone();
        let want_note = (note[0].as_i64(), note[1].as_i64());
        let got_note = note_bdone(&f);
        if got_note != want_note {
            bad.push(format!("{name}: note_bdone got {got_note:?} want {want_note:?}"));
        }
        let prior = last_from_json(&c["prior_last"]);
        let want = last_from_json(&c["last"]);
        match bdone_last(&prior, &f) {
            Ok(got) => bad.extend(last_mismatches(name, &got, &want)),
            core::result::Result::Err(e) => bad.push(format!("{name}: bdone_last failed: {e}")),
        }
    }
    print_and_fail(&bad, "bdone-golden mismatches");
}

#[test]
fn note_bdone_needs_both_draft_fields_numeric() {
    // `_note_bdone`'s `known` (process.py:1269): len(f) >= 7 AND f[5] AND f[6] all isdigit — one numeric field
    // beside a non-numeric one keeps the pair unknown, which no golden line covers on its own.
    assert_eq!(note_bdone(&py_split("BDONE 2 12 length 300.0 4 x 2")), (None, None));
    assert_eq!(note_bdone(&py_split("BDONE 2 12 length 300.0 x 6 2")), (None, None));
    assert_eq!(note_bdone(&py_split("BDONE 2 12 length 300.0 4 6")), (Some(4), Some(6)));
    assert_eq!(note_bdone(&py_split("BDONE 2 12 length 300.0 4")), (None, None));
}

#[test]
fn transcripts() {
    // every captured exchange: what the engine wrote parses as a known kind (and its DONE/BDONE figures parse),
    // and what the server wrote round-trips through `Command::to_line`.
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/basalt/transcripts");
    let mut paths: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().ends_with(".txt")))
        .collect();
    paths.sort();
    assert_eq!(paths.len(), 13, "the transcript set");
    let mut bad: Vec<String> = Vec::new();
    for path in &paths {
        let file = path.file_name().unwrap().to_string_lossy().to_string();
        let text = fs::read_to_string(path).unwrap();
        for (idx, raw) in text.lines().enumerate() {
            let at = format!("{file}:{}", idx + 1);
            if raw.starts_with('#') {
                continue;
            }
            if let Some(t) = raw.strip_prefix("< ") {
                if matches!(EngineLine::parse(t), Other(_)) {
                    bad.push(format!("{at}: engine line is Other: {t:?}"));
                }
                if t.starts_with("DONE") && parse_done(t).is_err() {
                    bad.push(format!("{at}: parse_done failed on {t:?}"));
                }
                if t.starts_with("BDONE") && bdone_last(&Last::default(), &py_split(t)).is_err() {
                    bad.push(format!("{at}: bdone_last failed on {t:?}"));
                }
            } else if let Some(t) = raw.strip_prefix("> ") {
                match command_from_words(&py_split(t)) {
                    Ok(cmd) => {
                        let back = cmd.to_line();
                        if back.strip_suffix('\n') != Some(t) {
                            bad.push(format!(
                                "{at}: command round-trip got {:?} want {t:?}",
                                back.strip_suffix('\n')
                            ));
                        }
                    }
                    core::result::Result::Err(why) => bad.push(format!("{at}: {why}")),
                }
            } else if !raw.is_empty() {
                bad.push(format!(
                    "{at}: a line that is neither a comment, `< ` nor `> `: {raw:?}"
                ));
            }
        }
    }
    assert_eq!(paths.len(), 13, "all 13 transcripts were read");
    print_and_fail(&bad, "transcript mismatches");
}

fn csv_ids(s: &str) -> Result<Vec<i64>, String> {
    s.split(',')
        .map(|x| x.parse::<i64>().map_err(|e| format!("{s:?}: {e}")))
        .collect()
}

fn word_int(w: &[&str], n: usize, verb: &str) -> Result<i64, String> {
    let word = w
        .get(n)
        .ok_or_else(|| format!("{verb}: word {n} is missing from {w:?}"))?;
    word.parse::<i64>().map_err(|e| format!("{verb}: {word:?}: {e}"))
}

/// The `Command` whose `to_line` is this `> ` transcript line's text, from its words.  Only the verbs the
/// transcripts drive are built; any other verb names itself and fails the test.
fn command_from_words(w: &[&str]) -> Result<Command, String> {
    let ids_word = |s: &str| -> Result<Ids, String> {
        let Some(body) = s.strip_prefix('#') else {
            return Ok(Ids::Plain(csv_ids(s)?));
        };
        let (handle, extra) = body.split_once('+').unwrap_or((body, ""));
        Ok(Ids::Held {
            handle: handle.parse::<i64>().map_err(|e| format!("{s:?}: {e}"))?,
            extra: if extra.is_empty() { Vec::new() } else { csv_ids(extra)? },
        })
    };
    // the sampling-key words: `GEN <max_new><keys> <ids>` sends them as one space-joined block with a leading
    // space, between the numbers and the last word (process.py:2018-2019).
    let keys_words = |lo: usize| -> String {
        if w.len() - 1 > lo {
            format!(" {}", w[lo..w.len() - 1].join(" "))
        } else {
            String::new()
        }
    };
    match w.first().copied().unwrap_or("") {
        "GEN" => {
            if w.len() < 3 {
                return core::result::Result::Err(format!("GEN needs at least 3 words: {w:?}"));
            }
            Ok(Command::Gen {
                max_new: word_int(w, 1, "GEN")?,
                keys: keys_words(2),
                ids: ids_word(w[w.len() - 1])?,
            })
        }
        "BGEN" => {
            if w.len() < 4 {
                return core::result::Result::Err(format!("BGEN needs at least 4 words: {w:?}"));
            }
            Ok(Command::BGen {
                slot: word_int(w, 1, "BGEN")?,
                max_new: word_int(w, 2, "BGEN")?,
                keys: keys_words(3),
                more: false,
                ids: ids_word(w[w.len() - 1])?,
            })
        }
        "PROMPTI" => {
            if w.len() < 2 {
                return core::result::Result::Err(format!("PROMPTI needs its ids: {w:?}"));
            }
            let img = w[1] == "img";
            Ok(Command::PromptI {
                ids: csv_ids(w[if img { 2 } else { 1 }])?,
                img,
            })
        }
        "PMATCH" => Ok(Command::PMatch {
            handle: word_int(w, 1, "PMATCH")?,
        }),
        "PFREE" => Ok(Command::PFree {
            handle: word_int(w, 1, "PFREE")?,
        }),
        "BSTOP" => Ok(Command::BStop {
            slot: word_int(w, 1, "BSTOP")?,
        }),
        "STOP" => Ok(Command::Stop),
        "STATS" => Ok(Command::Stats),
        "QUIT" => Ok(Command::Quit),
        other => core::result::Result::Err(format!("verb {other:?} has no test-side builder")),
    }
}

#[test]
fn py_split_matches_python() {
    // `str.split()` with no arguments: U+001C is whitespace to Python and not to `char::is_whitespace`, U+00A0 is
    // whitespace to both, U+200B to neither; empty and whitespace-only lines give no field at all.
    assert_eq!(py_split("  a \t b\u{1c} c  "), ["a", "b", "c"]);
    assert_eq!(py_split(""), Vec::<&str>::new());
    assert_eq!(py_split("   "), Vec::<&str>::new());
    assert_eq!(py_split("a\u{a0}b"), ["a", "b"]);
    assert_eq!(py_split("a\u{200b}b"), ["a\u{200b}b"]);
}
