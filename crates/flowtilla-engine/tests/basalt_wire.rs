//! The wire codec as the prototype tested it: the captured engine lines of docs/design.md §5.3 parsed by
//! `EngineLine::parse` (the prototype's `tests/lines.rs`), and the commands pinned against the strings process.py
//! writes to the engine's stdin (the prototype's `tests/commands.rs`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::basalt::wire::{Command, EngineLine, EngineLine::*, Ids};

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
        assert!(!e.request, "an engine overflow is not the request's fault");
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
    if let Pmatch { handle, pairs } = got {
        assert_eq!(handle, 7);
        assert_eq!(pairs, vec![(3, 12), (0, 0)]);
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
    assert!(matches!(parse("ENC OK 3 640 480 12.5"), EncOk(s) if s == "3 640 480 12.5"));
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
        body: "héllo".as_bytes().to_vec(),
    };
    assert_eq!(c.to_line(), "GENT 8 6\n");
    assert_eq!(c.to_parts().1.as_deref(), Some("héllo".as_bytes()));
}

#[test]
fn prompt_and_prompti() {
    let c = Command::Prompt {
        plain: vec![(2, 4)],
        body: b"abc".to_vec(),
    };
    assert_eq!(c.to_line(), "PROMPT 3 plain=2:4\n");
    assert_eq!(c.to_parts().1.as_deref(), Some(&b"abc"[..]));
    assert_eq!(
        write(&Command::Prompt {
            plain: vec![],
            body: vec![]
        }),
        "PROMPT 0\n"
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
