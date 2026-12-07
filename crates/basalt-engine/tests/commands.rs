//! The commands, pinned against the strings process.py writes to the engine's stdin.

use basalt_engine::wire::{Command, Ids};

fn line(c: &Command) -> String {
    c.to_line()
}

#[test]
fn gen_and_geni() {
    assert_eq!(
        line(&Command::Gen {
            max_new: 300,
            keys: " temperature=0.7".into(),
            ids: Ids::Plain(vec![1, 2, 3])
        }),
        "GEN 300 temperature=0.7 1,2,3\n"
    );
    assert_eq!(
        line(&Command::Gen {
            max_new: 300,
            keys: String::new(),
            ids: Ids::Plain(vec![7])
        }),
        "GEN 300 7\n"
    );
    assert_eq!(
        line(&Command::GenI {
            max_new: 300,
            keys: String::new(),
            embeddings: "/m/img.bin".into(),
            ids: Ids::Plain(vec![1, 2])
        }),
        "GENI 300 /m/img.bin 1,2\n"
    );
    // process.py:2018 puts a space after the keys even when they are empty: `GENI {max_new}{keys} {embeddings}`
    assert_eq!(
        line(&Command::Gen {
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
        line(&Command::Gen {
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
        line(&Command::Prompt {
            plain: vec![],
            body: vec![]
        }),
        "PROMPT 0\n"
    );
    assert_eq!(
        line(&Command::PromptI {
            ids: vec![1, 2, 3],
            img: false
        }),
        "PROMPTI 1,2,3\n"
    );
    assert_eq!(
        line(&Command::PromptI {
            ids: vec![9],
            img: true
        }),
        "PROMPTI img 9\n"
    );
}

#[test]
fn batch_and_slot_commands() {
    assert_eq!(line(&Command::PMatch { handle: 7 }), "PMATCH 7\n");
    assert_eq!(line(&Command::PFree { handle: 7 }), "PFREE 7\n");
    assert_eq!(
        line(&Command::SGen {
            slot: 2,
            max_new: 300,
            keys: String::new(),
            ids: Ids::Plain(vec![1, 2])
        }),
        "SGEN 2 300 1,2\n"
    );
    assert_eq!(
        line(&Command::SGenI {
            slot: 2,
            max_new: 300,
            keys: " seed=5".into(),
            embeddings: "/m/e.bin".into(),
            ids: Ids::Plain(vec![1])
        }),
        "SGENI 2 300 seed=5 /m/e.bin 1\n"
    );
    assert_eq!(
        line(&Command::BGen {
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
        line(&Command::BGenI {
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
    assert_eq!(line(&Command::Stop), "STOP\n");
    assert_eq!(line(&Command::BStop { slot: 3 }), "BSTOP 3\n");
    assert_eq!(line(&Command::BYield { slot: 1 }), "BYIELD 1\n");
}

#[test]
fn control_commands() {
    assert_eq!(line(&Command::Vram(None)), "VRAM\n");
    assert_eq!(line(&Command::Vram(Some(2048))), "VRAM 2048\n");
    assert_eq!(line(&Command::Sleep), "SLEEP\n");
    assert_eq!(line(&Command::Wake), "WAKE\n");
    assert_eq!(line(&Command::Trace), "TRACE\n");
    assert_eq!(line(&Command::Stats), "STATS\n");
    assert_eq!(line(&Command::Quit), "QUIT\n");
    assert_eq!(
        line(&Command::Enc(vec![
            ("a.png".to_string(), "a.out".to_string()),
            ("b.png".to_string(), "b.out".to_string())
        ])),
        "ENC a.png a.out b.png b.out\n"
    );
    // process.py:903 right-trims, so an empty `words` leaves no trailing space
    assert_eq!(
        line(&Command::EncV {
            video: "v.mp4".into(),
            out: "o.rec".into(),
            words: String::new()
        }),
        "ENCV v.mp4 o.rec\n"
    );
    assert_eq!(
        line(&Command::EncV {
            video: "v.mp4".into(),
            out: "o.rec".into(),
            words: "--fps 2".into()
        }),
        "ENCV v.mp4 o.rec --fps 2\n"
    );
    // process.py:903 only right-trims, so a leading space in `words` stays
    assert_eq!(
        line(&Command::EncV {
            video: "v.mp4".into(),
            out: "o.rec".into(),
            words: " --fps 2 ".into()
        }),
        "ENCV v.mp4 o.rec  --fps 2\n"
    );
}