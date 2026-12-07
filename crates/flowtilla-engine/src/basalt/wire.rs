//! The engine's stdout lines, as `serve/engine/process.py` reads them.
//!
//! Every variant names the line kind and its fields after the place that reads it: `Done` after
//! `ProcessEngine._parse_done` (process.py:739-755), `Bdone` after `_bdone_last` (process.py:1261-1273), `EngineErr`
//! after `split_err` (serve/engine/errors.py:9-24) with the classifications of process.py:196-208.
//!
//! `parse` never fails: a line whose kind is known but whose fields are not (a `DONE` with a non-numeric count) comes
//! back as [`EngineLine::Other`], so the caller can log it as the engine's own words rather than guess.

/// The framing of a line off the engine's stdout: split on `\n` alone, and the `\r` a text-mode stream leaves before
/// that `\n` is not part of the line (process.py:103-105, 151-160).  A `\r` anywhere else is data and stays.
#[must_use]
pub fn unframe(line: &str) -> &str {
    let s = line.strip_suffix('\n').unwrap_or(line);
    s.strip_suffix('\r').unwrap_or(s)
}

/// The whitespace-separated fields of a framed line.  `\r` is *not* a separator here: inside a line it is data
/// (process.py:103-105), so only a framing `\r\n` ever loses one.
#[must_use]
pub fn fields(line: &str) -> Vec<&str> {
    line.split([' ', '\t', '\u{b}', '\u{c}'])
        .filter(|s| !s.is_empty())
        .collect()
}

/// The `k=v` words of a line, as `info_facts` and `conversation_facts` read them (process.py:88-113): the values
/// stay strings, the caller decides which are numbers.
#[must_use]
pub fn facts(line: &str) -> Vec<(String, String)> {
    fields(line)
        .into_iter()
        .skip(1)
        .filter_map(|kv| {
            let (k, rest) = kv.split_once('=')?;
            Some((k.to_string(), rest.to_string()))
        })
        .collect()
}

/// `auto flags: ...`, printed once before READY (process.py:117).
pub const AUTO_FLAGS: &str = "auto flags: ";

/// The ERR codes with a machine-readable form: `ERR <code> key=N ...: <message>` (errors.py:6).
pub const ERR_CODES: [&str; 2] = ["context_overflow", "context_no_room"];

/// ERR texts that are the request's fault, so a 400; any other ERR of a request is an engine failure, a 500
/// (process.py:198-200).
pub const REQUEST_ERRS: [&str; 9] = [
    "prompt (",
    "bad request:",
    "sampling ",
    "logit_bias:",
    "grammar:",
    "ppl:",
    "a token id is outside the vocabulary",
    "this engine was started without --vision",
    "the prompt cannot end in an image",
];

/// Lines that end the process: an unrecoverable verifier (process.py:196-197).  Matched against the whole line.
pub const FATAL_PREFIXES: [&str; 4] = [
    "ERR verify: timed out at layer ",
    "ERR verify batch: timed out at layer ",
    "ERR verify: an earlier window never finished",
    "ERR verify batch: an earlier window never finished",
];

/// A `P <id> <lp> [<id>:<lp>...]` payload, as `logprob_line` reads it (serve/api/logprobs.py:36-46).
#[derive(Clone, Debug, PartialEq)]
pub struct Logprobs {
    pub id: i64,
    pub lp: f64,
    pub alts: Vec<(i64, f64)>,
}

/// A `DONE` line's fields, by the position the engine writes them in
/// (process.py:739-755; `DONE produced prompt_tokens prompt_ms decode_ms finish draft_acc draft_off reused hits
/// lookups ram_blobs file_blobs file_mb read_n offloaded windows`).  f[7], f[11]-f[13] carry nothing the server reads
/// but `file_reads` at f[12].  A short line (an older engine) leaves the rest `None`.
#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub generated: i64,
    pub prompt_tokens: i64,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
    pub draft_acc: Option<i64>,
    pub draft_off: Option<i64>,
    pub reused: Option<i64>,
    pub hits: Option<i64>,
    pub lookups: Option<i64>,
    pub file_reads: Option<i64>,
    pub read_n: Option<i64>,
    pub offloaded: Option<i64>,
    pub windows: Option<i64>,
}

/// A `BDONE <slot> <n> <finish> <ms> [accepted offered windows hits lookups offloaded]` line
/// (process.py:1261-1273).  The optional fields are positional and each has its own length gate.
#[derive(Clone, Debug, PartialEq)]
pub struct Bdone {
    pub slot: i64,
    pub generated: Option<i64>,
    pub finish: String,
    pub decode_ms: f64,
    pub accepted: Option<i64>,
    pub offered: Option<i64>,
    pub windows: Option<i64>,
    pub hits: Option<i64>,
    pub lookups: Option<i64>,
    pub offloaded: Option<i64>,
}

/// An `ERR` line, split as `split_err` does and classified as `request_err` does (process.py:203-208).
#[derive(Clone, Debug, PartialEq)]
pub struct EngineErr {
    /// `context_overflow` or `context_no_room`; `None` for a plain `ERR <text>`.
    pub code: Option<String>,
    /// The integer `key=N` fields of a coded error, in the order the engine wrote them.
    pub fields: Vec<(String, i64)>,
    /// The message: after `": "` for a coded error, the whole text otherwise.
    pub message: String,
    /// True when the message starts with a `REQUEST_ERRS` prefix: the request's fault, an HTTP 400.
    pub request: bool,
    /// True when the line starts with a `FATAL_PREFIXES` entry: the process must not take another request.
    pub fatal: bool,
}

/// One line of the engine's stdout.
#[derive(Clone, Debug, PartialEq)]
pub enum EngineLine {
    /// `READY <max_context> [stop]` (process.py:395-399): `stop` means STOP is honoured mid-request.
    Ready {
        max_context: i64,
        can_stop: bool,
    },
    /// `INFO k=v ...`, integers and all as the engine wrote them (process.py:108-113, 391-392).
    Info(Vec<(String, String)>),
    /// `VIDEO on|off ...`, whether the in-engine encoder reads video (process.py:393-394).
    Video {
        state: String,
    },
    /// `auto flags: ...`, the engine's own picks (process.py:117-129).
    AutoFlags(String),
    /// `PT <n> <max_new>`: the engine tokenized a GENT text prompt (process.py:2084-2089).
    Pt {
        n: i64,
        max_new: i64,
    },
    /// `PP <read> <total> <ms> [tok/s]`: prompt progress (process.py:1107-1111, 2090-2099).
    Pp {
        read: i64,
        total: i64,
        ms: Option<f64>,
        tok_s: Option<f64>,
    },
    /// `PL <position> <total> <ms> <tok/s>`: the live position inside a chunk (process.py:1297-1305).
    Pl {
        position: i64,
        total: i64,
        ms: Option<f64>,
        tok_s: Option<f64>,
    },
    /// `RESUME <n>`: the prompt tokens this request does not read again (process.py:285-292).
    Resume(Option<i64>),
    /// `P <id> <lp> [<id>:<lp>...]`, ahead of its `T` (process.py:1096-1098); `None` when malformed.
    Logprobs(Option<Logprobs>),
    /// `T <id>`: one decoded token (process.py:1099-1106).
    Token(i64),
    Done(Done),
    /// `BADM <slot> <0|1|2>`: 1 continues with the token already sent, 2 continues with no token yet, 0 is done
    /// (process.py:1138-1143).
    Badm {
        slot: i64,
        code: i64,
    },
    /// `BWAIT <slot>`: no KV room for the admission now, nothing ran (process.py:1135-1137).
    Bwait(i64),
    /// `BT <slot> <ids...>`: one decode window for a slot (process.py:1766-1769).
    Bt {
        slot: i64,
        ids: Vec<i64>,
    },
    /// `BP <slot> <id> <lp> [<id>:<lp>...]`: a kept pick's logprobs, ahead of its BT line (process.py:1763-1765).
    Bp {
        slot: i64,
        logprobs: Option<Logprobs>,
    },
    Bdone(Bdone),
    /// `YIELDED <slot> <read>` after a BYIELD (process.py:1144-1147).
    Yielded {
        slot: i64,
        read: i64,
    },
    /// `PROMPT <handle> <n>`: the answer to a held prompt (process.py:1896-1905).
    PromptHandle {
        handle: i64,
        n: i64,
    },
    /// `PROMPT ERR <why>` (process.py:1899-1901).
    PromptErr(String),
    /// `PMATCH <handle> <match>:<held> ...` (process.py:1910-1921).
    Pmatch {
        handle: i64,
        pairs: Vec<(i64, i64)>,
    },
    /// `VRAM k=v ...`: the expert cache's figures after a resize (process.py:844-852).
    Vram(Vec<(String, String)>),
    /// `TRACE path=<file>` (process.py:889-890).
    TraceOk(String),
    /// `TRACE ERR <why>` (process.py:887-888).
    TraceErr(String),
    /// `ENC OK <n> <nx> <ny> <ms>` per image (process.py:946-947).
    EncOk(String),
    /// `ENC ERR <why>` (process.py:944-945).
    EncErr(String),
    /// `CONV parked=N bytes=N ...`: the conversation cache's figures (process.py:88-100, 528-531).
    Conv(Vec<(String, String)>),
    /// The console's figures (STATS), kept raw: `console.parse_xslot` and its siblings read them (console.py:23, 118-133).
    Xslot(String),
    Xmap(String),
    Xgap(String),
    /// `REUSED ...`: a protocol line with no consumer (process.py:136); recognized, never logged as unexpected.
    Reused(Option<i64>),
    Err(EngineErr),
    /// Anything else: the engine talking to its own log (process.py:135-146).
    Other(String),
}

fn digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn signed_digits(s: &str) -> bool {
    let t = s.strip_prefix('-').unwrap_or(s);
    digits(t)
}

fn int(s: &str) -> Option<i64> {
    s.parse::<i64>().ok()
}

fn float(s: &str) -> Option<f64> {
    s.parse::<f64>().ok()
}

/// `split_err` (errors.py:9-24): (code, fields, message) of an ERR text, the line without its `ERR ` tag.
#[must_use]
pub fn split_err(text: &str) -> (Option<String>, Vec<(String, i64)>, String) {
    let (head, message) = match text.split_once(": ") {
        Some((h, m)) => (h, Some(m)),
        None => (text, None),
    };
    let words: Vec<&str> = head.split_whitespace().collect();
    if message.is_some() && words.len() > 1 && ERR_CODES.contains(&words[0]) {
        let mut out = Vec::new();
        for w in &words[1..] {
            let Some((k, v)) = w.split_once('=') else {
                return (None, Vec::new(), text.to_string());
            };
            if !signed_digits(v) {
                return (None, Vec::new(), text.to_string());
            }
            out.push((k.to_string(), v.parse::<i64>().unwrap_or(0)));
        }
        return (Some(words[0].to_string()), out, message.unwrap_or("").to_string());
    }
    (None, Vec::new(), text.to_string())
}

fn parse_logprobs(rest: &[&str]) -> Option<Logprobs> {
    let id = int(rest.first()?)?;
    let lp = float(rest.get(1)?)?;
    let mut alts = Vec::new();
    for f in rest.iter().skip(2) {
        let (i, v) = f.split_once(':')?;
        alts.push((int(i)?, float(v)?));
    }
    Some(Logprobs { id, lp, alts })
}

impl EngineLine {
    /// One framed line of the engine's stdout.  The framing (`\n` alone, a trailing `\r` removed, a `\r` inside the
    /// line as data) is `unframe`; the kinds are the `startswith` checks of `_pump` (process.py:515-585) and the
    /// control readers (process.py:1096-1150, 1763-1790, 2075-2120).
    #[must_use]
    pub fn parse(line: &str) -> EngineLine {
        let s = unframe(line);

        if let Some(kind) = parse_startup(s) {
            return kind;
        }
        if let Some(kind) = parse_batch(s) {
            return kind;
        }
        parse_solo(s)
    }
}

/// The lines before and around READY: the `auto flags` line, `INFO`, `VIDEO`, `READY`, the held-prompt answers,
/// the cache reports and the console's figures (process.py:515-560).
fn parse_startup(s: &str) -> Option<EngineLine> {
    if let Some(rest) = s.strip_prefix(AUTO_FLAGS) {
        return Some(EngineLine::AutoFlags(rest.to_string()));
    }
    if s.starts_with("INFO ") {
        return Some(EngineLine::Info(facts(s)));
    }
    if let Some(rest) = s.strip_prefix("VIDEO ") {
        return Some(EngineLine::Video {
            state: rest.trim().to_string(),
        });
    }
    if s.starts_with("READY") {
        let f = fields(s);
        if let (Some(ctx), true) = (f.get(1).copied().and_then(int), f.len() >= 2) {
            return Some(EngineLine::Ready {
                max_context: ctx,
                can_stop: f[2..].contains(&"stop"),
            });
        }
        return Some(EngineLine::Other(s.to_string()));
    }
    if s.starts_with("PROMPT ") {
        let f = fields(s);
        if f.get(1) == Some(&"ERR") {
            let rest = s.strip_prefix("PROMPT ERR ").unwrap_or("").trim();
            return Some(EngineLine::PromptErr(rest.to_string()));
        }
        if let (Some(h), Some(n)) = (f.get(1).copied().and_then(int), f.get(2).copied().and_then(int)) {
            return Some(EngineLine::PromptHandle { handle: h, n });
        }
        return Some(EngineLine::Other(s.to_string()));
    }
    if s.starts_with("PMATCH ") {
        let f = fields(s);
        if let Some(handle) = f.get(1).copied().and_then(int) {
            let mut pairs = Vec::new();
            for w in &f[2..] {
                if let Some((a, b)) = w.split_once(':') {
                    if let (Some(a), Some(b)) = (int(a), int(b)) {
                        pairs.push((a, b));
                    }
                }
            }
            return Some(EngineLine::Pmatch { handle, pairs });
        }
        return Some(EngineLine::Other(s.to_string()));
    }
    if s.starts_with("CONV ") {
        return Some(EngineLine::Conv(facts(s)));
    }
    if s.starts_with("VRAM ") {
        return Some(EngineLine::Vram(facts(s)));
    }
    if let Some(rest) = s.strip_prefix("TRACE path=") {
        return Some(EngineLine::TraceOk(rest.trim().to_string()));
    }
    if let Some(rest) = s.strip_prefix("TRACE ERR") {
        return Some(EngineLine::TraceErr(rest.trim().to_string()));
    }
    if let Some(rest) = s.strip_prefix("ENC OK ") {
        // process.py:947 keeps `line[4:]`, the tag and all; the payload is what the caller wants.
        return Some(EngineLine::EncOk(rest.trim().to_string()));
    }
    if let Some(rest) = s.strip_prefix("ENC ERR") {
        return Some(EngineLine::EncErr(rest.trim().to_string()));
    }
    if s.starts_with("XSLOT ") {
        return Some(EngineLine::Xslot(s.to_string()));
    }
    if s.starts_with("XMAP ") {
        return Some(EngineLine::Xmap(s.to_string()));
    }
    if s.starts_with("XGAP ") {
        return Some(EngineLine::Xgap(s.to_string()));
    }
    None
}

/// The fatal verifier lines and the batch scheduler's lines (process.py:196-197, 1135-1147, 1763-1769).
fn parse_batch(s: &str) -> Option<EngineLine> {
    if FATAL_PREFIXES.iter().any(|p| s.starts_with(p)) {
        return Some(EngineLine::Err(err_of(s, true)));
    }
    if s.starts_with("BT ") {
        let f = fields(s);
        if let Some(slot) = f.get(1).copied().and_then(int) {
            let mut ids = Vec::new();
            for w in &f[2..] {
                match int(w) {
                    Some(t) => ids.push(t),
                    None => return Some(EngineLine::Other(s.to_string())),
                }
            }
            return Some(EngineLine::Bt { slot, ids });
        }
        return Some(EngineLine::Other(s.to_string()));
    }
    if s.starts_with("BP ") {
        let f = fields(s);
        if let Some(slot) = f.get(1).copied().and_then(int) {
            return Some(EngineLine::Bp {
                slot,
                logprobs: parse_logprobs(f.get(2..).unwrap_or(&[])),
            });
        }
        return Some(EngineLine::Other(s.to_string()));
    }
    if s.starts_with("BDONE ") {
        return Some(match bdone(s) {
            Some(b) => EngineLine::Bdone(b),
            None => EngineLine::Other(s.to_string()),
        });
    }
    if s.starts_with("BADM ") {
        let f = fields(s);
        if let (Some(slot), Some(code)) = (f.get(1).copied().and_then(int), f.get(2).copied().and_then(int)) {
            return Some(EngineLine::Badm { slot, code });
        }
        return Some(EngineLine::Other(s.to_string()));
    }
    if s.starts_with("BWAIT ") {
        let f = fields(s);
        return Some(match f.get(1).copied().and_then(int) {
            Some(slot) => EngineLine::Bwait(slot),
            None => EngineLine::Other(s.to_string()),
        });
    }
    if s.starts_with("YIELDED ") {
        let f = fields(s);
        if f.len() >= 3 && signed_digits(f[1]) && digits(f[2]) {
            return Some(EngineLine::Yielded {
                slot: int(f[1]).unwrap_or(0),
                read: int(f[2]).unwrap_or(0),
            });
        }
        return Some(EngineLine::Other(s.to_string()));
    }
    None
}

/// The solo request's lines: the prompt-read progress, the token stream and its logprobs, `RESUME`, `REUSED`,
/// `DONE` and `ERR` (process.py:515-585, 1096-1111, 2084-2099).
fn parse_solo(s: &str) -> EngineLine {
    if s.starts_with("P ") {
        let f = fields(s);
        return EngineLine::Logprobs(parse_logprobs(&f[1..]));
    }
    if s.starts_with("T ") {
        let f = fields(s);
        return match f.get(1).copied().and_then(int) {
            Some(id) => EngineLine::Token(id),
            None => EngineLine::Other(s.to_string()),
        };
    }
    if s.starts_with("PT ") {
        let f = fields(s);
        if f.len() >= 3 && digits(f[1]) && signed_digits(f[2]) {
            return EngineLine::Pt {
                n: int(f[1]).unwrap_or(0),
                max_new: int(f[2]).unwrap_or(0),
            };
        }
        return EngineLine::Other(s.to_string());
    }
    if s.starts_with("PP ") {
        let f = fields(s);
        if f.len() >= 3 && digits(f[1]) && digits(f[2]) {
            return EngineLine::Pp {
                read: int(f[1]).unwrap_or(0),
                total: int(f[2]).unwrap_or(0),
                ms: f.get(3).copied().and_then(float),
                tok_s: f.get(4).copied().and_then(float),
            };
        }
        return EngineLine::Other(s.to_string());
    }
    if s.starts_with("PL ") {
        let f = fields(s);
        if f.len() >= 5 && digits(f[1]) && digits(f[2]) {
            return EngineLine::Pl {
                position: int(f[1]).unwrap_or(0),
                total: int(f[2]).unwrap_or(0),
                ms: float(f[3]),
                tok_s: float(f[4]),
            };
        }
        return EngineLine::Other(s.to_string());
    }
    if s.starts_with("RESUME ") {
        let f = fields(s);
        return EngineLine::Resume(f.get(1).copied().and_then(int));
    }
    if s.starts_with("REUSED") {
        let f = fields(s);
        return EngineLine::Reused(f.get(1).copied().and_then(int));
    }
    if s.starts_with("DONE") {
        return match done(s) {
            Some(d) => EngineLine::Done(d),
            None => EngineLine::Other(s.to_string()),
        };
    }
    if s.starts_with("ERR") {
        return EngineLine::Err(err_of(s, false));
    }
    EngineLine::Other(s.to_string())
}

fn err_of(s: &str, fatal: bool) -> EngineErr {
    let text = s.strip_prefix("ERR").unwrap_or(s).trim();
    let (code, fields, message) = split_err(text);
    EngineErr {
        request: REQUEST_ERRS.iter().any(|p| message.starts_with(p)),
        fatal,
        code,
        fields,
        message,
    }
}

/// `_parse_done` (process.py:739-755): the required fields first, then each optional group behind its own length gate.
fn done(s: &str) -> Option<Done> {
    let f = fields(s);
    if f.len() < 6 {
        return None;
    }
    let mut d = Done {
        generated: int(f[1])?,
        prompt_tokens: int(f[2])?,
        prompt_ms: float(f[3])?,
        decode_ms: float(f[4])?,
        finish: f[5].to_string(),
        draft_acc: None,
        draft_off: None,
        reused: None,
        hits: None,
        lookups: None,
        file_reads: None,
        read_n: None,
        offloaded: None,
        windows: None,
    };
    if f.len() >= 9 {
        d.draft_acc = int(f[6]);
        d.draft_off = int(f[7]);
        d.reused = int(f[8]);
    }
    if f.len() >= 11 {
        d.hits = int(f[9]);
        d.lookups = int(f[10]);
    }
    if f.len() >= 13 {
        d.file_reads = int(f[12]);
    }
    if f.len() >= 15 {
        d.read_n = int(f[14]);
    }
    if f.len() >= 16 {
        d.offloaded = int(f[15]);
    }
    if f.len() >= 17 {
        d.windows = int(f[16]);
    }
    Some(d)
}

/// `_bdone_last` (process.py:1261-1273): `BDONE <slot> <n> <finish> <ms>` and then, each behind its own length gate,
/// accepted, offered, windows, hits, lookups, offloaded.
fn bdone(s: &str) -> Option<Bdone> {
    let f = fields(s);
    if f.len() < 5 {
        return None;
    }
    let mut b = Bdone {
        slot: int(f[1])?,
        generated: if digits(f[2]) { int(f[2]) } else { None },
        finish: f[3].to_string(),
        decode_ms: float(f[4])?,
        accepted: None,
        offered: None,
        windows: None,
        hits: None,
        lookups: None,
        offloaded: None,
    };
    if f.len() >= 7 && digits(f[5]) && digits(f[6]) {
        b.accepted = int(f[5]);
        b.offered = int(f[6]);
    }
    if f.len() >= 8 && digits(f[7]) {
        b.windows = int(f[7]);
    }
    if f.len() >= 11 && f[8..11].iter().all(|&x| digits(x)) {
        b.hits = int(f[8]);
        b.lookups = int(f[9]);
        b.offloaded = int(f[10]);
    }
    Some(b)
}
/// Where a GEN line has its ids: a plain list (`generate`, process.py:2029), or a held prompt's handle with the
/// tokens generated so far (`ref`, process.py:1457-1458).
#[derive(Clone, Debug, PartialEq)]
pub enum Ids {
    Plain(Vec<i64>),
    Held { handle: i64, extra: Vec<i64> },
}

impl Ids {
    /// The ids as the engine reads them: `1,2,3`, or `#7` / `#7+4,5`.
    #[must_use]
    pub fn write(&self) -> String {
        match self {
            Ids::Plain(ids) => ids.iter().map(i64::to_string).collect::<Vec<_>>().join(","),
            Ids::Held { handle, extra } => {
                let mut s = format!("#{handle}");
                if !extra.is_empty() {
                    s.push('+');
                    s.push_str(&extra.iter().map(i64::to_string).collect::<Vec<_>>().join(","));
                }
                s
            }
        }
    }
}

/// A line the server writes to the engine's stdin, in the order and spelling process.py builds it.
///
/// `keys` is what [`crate::basalt::sampling::sampling_words`] returned: it begins with a space when there is anything to send and is
/// empty for greedy sampling with no other key, so `GEN {max_new}{keys} {ids}` needs no separator of its own.
#[derive(Clone, Debug, PartialEq)]
pub enum Command {
    /// `GEN <max_new><keys> <ids>` (process.py:2018-2019, 2029).
    Gen { max_new: i64, keys: String, ids: Ids },
    /// `GENI <max_new><keys> <embeddings> <ids>` (process.py:2018).
    GenI {
        max_new: i64,
        keys: String,
        embeddings: String,
        ids: Ids,
    },
    /// `GENT <max_new><keys>[ clip=1] <nbytes>[ plain=a:b,...]` then the raw text on the next line
    /// (process.py:2026-2027).  [`Command::to_parts`] returns the header and the bytes.
    GenT {
        max_new: i64,
        keys: String,
        clip: bool,
        plain: Vec<(i64, i64)>,
        body: Vec<u8>,
    },
    /// `PROMPT <nbytes>[ plain=a:b,...]` then the raw text (process.py:1877-1878).
    Prompt { plain: Vec<(i64, i64)>, body: Vec<u8> },
    /// `PROMPTI[ img] <ids>` (process.py:1880-1881).
    PromptI { ids: Vec<i64>, img: bool },
    /// `PMATCH <handle>` (process.py:1910).
    PMatch { handle: i64 },
    /// `PFREE <handle>`: the engine drops the held prompt (process.py:1427).
    PFree { handle: i64 },
    /// `SGEN <slot> <max_new><keys> <ref>` (process.py:1511-1515).
    SGen {
        slot: i64,
        max_new: i64,
        keys: String,
        ids: Ids,
    },
    /// `SGENI <slot> <max_new><keys> <embeddings> <ref>` (process.py:1511).
    SGenI {
        slot: i64,
        max_new: i64,
        keys: String,
        embeddings: String,
        ids: Ids,
    },
    /// `BGEN <slot> <max_new><keys>[ more=1] <ref>` (process.py:1660-1662).
    BGen {
        slot: i64,
        max_new: i64,
        keys: String,
        more: bool,
        ids: Ids,
    },
    /// `BGENI <slot> <max_new><keys>[ more=1] <embeddings> <ref>` (process.py:1660).
    BGenI {
        slot: i64,
        max_new: i64,
        keys: String,
        more: bool,
        embeddings: String,
        ids: Ids,
    },
    /// `STOP`: cancel the solo run in flight (process.py:1073, 2047).
    Stop,
    /// `BSTOP <slot>`: cancel a slot whose consumer left, and free it at its BDONE (process.py:1190).
    BStop { slot: i64 },
    /// `BYIELD <slot>`: a long prompt read gives way at its next chunk boundary (process.py:1542, 1673).
    BYield { slot: i64 },
    /// `VRAM[ <mib>]`: resize the expert cache (process.py:772).
    Vram(Option<i64>),
    /// `SLEEP` (process.py:783).
    Sleep,
    /// `WAKE` (process.py:790, 811).
    Wake,
    /// `TRACE`: the flight recorder's dump, asked any time (process.py:874).
    Trace,
    /// `ENC <img> <out> ...`: one pair per image (process.py:898).
    Enc(Vec<(String, String)>),
    /// `ENCV <video> <out>[ <words>]`, right-trimmed (process.py:903).
    EncV { video: String, out: String, words: String },
    /// `STATS`, sent once right after READY (process.py:484).
    Stats,
    /// `QUIT`, then stdin is closed so the engine sees EOF (process.py:2192-2194).
    Quit,
}

impl Command {
    /// The line to write, with its trailing `\n` (process.py:1041-1046 writes `text + "\n"`).  For `GenT` and
    /// `Prompt` the header only: the raw bytes follow on the next line, so use [`Command::to_parts`].
    #[must_use]
    pub fn to_line(&self) -> String {
        let (head, _) = self.to_parts();
        let mut line = head;
        line.push('\n');
        line
    }

    /// `(the header line without its `\n`, the raw prompt bytes when there are any)`.
    #[must_use]
    pub fn to_parts(&self) -> (String, Option<Vec<u8>>) {
        match self {
            Command::Gen { max_new, keys, ids } => (format!("GEN {}{} {}", max_new, keys, ids.write()), None),
            Command::GenI {
                max_new,
                keys,
                embeddings,
                ids,
            } => (format!("GENI {}{} {} {}", max_new, keys, embeddings, ids.write()), None),
            Command::GenT {
                max_new,
                keys,
                clip,
                plain,
                body,
            } => (gent_head(*max_new, keys, *clip, plain, body.len()), Some(body.clone())),
            Command::Prompt { plain, body } => {
                (format!("PROMPT {}{}", body.len(), plain_key(plain)), Some(body.clone()))
            }
            Command::PromptI { ids, img } => (
                format!(
                    "PROMPTI{} {}",
                    if *img { " img" } else { "" },
                    ids.iter().map(i64::to_string).collect::<Vec<_>>().join(",")
                ),
                None,
            ),
            Command::PMatch { handle } => (format!("PMATCH {handle}"), None),
            Command::PFree { handle } => (format!("PFREE {handle}"), None),
            Command::SGen {
                slot,
                max_new,
                keys,
                ids,
            } => (format!("SGEN {} {}{} {}", slot, max_new, keys, ids.write()), None),
            Command::SGenI {
                slot,
                max_new,
                keys,
                embeddings,
                ids,
            } => (
                format!("SGENI {} {}{} {} {}", slot, max_new, keys, embeddings, ids.write()),
                None,
            ),
            Command::BGen {
                slot,
                max_new,
                keys,
                more,
                ids,
            } => (
                format!(
                    "BGEN {} {}{}{} {}",
                    slot,
                    max_new,
                    keys,
                    if *more { " more=1" } else { "" },
                    ids.write()
                ),
                None,
            ),
            Command::BGenI {
                slot,
                max_new,
                keys,
                more,
                embeddings,
                ids,
            } => (bgeni_head(*slot, *max_new, keys, *more, embeddings, &ids.write()), None),
            Command::Stop => ("STOP".to_string(), None),
            Command::BStop { slot } => (format!("BSTOP {slot}"), None),
            Command::BYield { slot } => (format!("BYIELD {slot}"), None),
            Command::Vram(mib) => (
                match mib {
                    None => "VRAM".to_string(),
                    Some(m) => format!("VRAM {m}"),
                },
                None,
            ),
            Command::Sleep => ("SLEEP".to_string(), None),
            Command::Wake => ("WAKE".to_string(), None),
            Command::Trace => ("TRACE".to_string(), None),
            Command::Enc(jobs) => (
                format!(
                    "ENC {}",
                    jobs.iter()
                        .map(|(img, out)| format!("{img} {out}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
                None,
            ),
            Command::EncV { video, out, words } => (format!("ENCV {video} {out} {words}").trim_end().to_string(), None),
            Command::Stats => ("STATS".to_string(), None),
            Command::Quit => ("QUIT".to_string(), None),
        }
    }
}

/// `GENT <max_new><keys>[ clip=1] <nbytes>[ plain=a:b,...]`, the header of [`Command::GenT`]
/// (process.py:2026-2027).
fn gent_head(max_new: i64, keys: &str, clip: bool, plain: &[(i64, i64)], nbytes: usize) -> String {
    format!(
        "GENT {}{}{} {}{}",
        max_new,
        keys,
        if clip { " clip=1" } else { "" },
        nbytes,
        plain_key(plain)
    )
}

/// `BGENI <slot> <max_new><keys>[ more=1] <embeddings> <ref>`, the header of [`Command::BGenI`] (process.py:1660).
fn bgeni_head(slot: i64, max_new: i64, keys: &str, more: bool, embeddings: &str, ids: &str) -> String {
    format!(
        "BGENI {} {}{}{} {} {}",
        slot,
        max_new,
        keys,
        if more { " more=1" } else { "" },
        embeddings,
        ids
    )
}

/// ` plain=a:b,...` of a text prompt's literal spans (process.py:1876, 2025), or nothing.
fn plain_key(plain: &[(i64, i64)]) -> String {
    if plain.is_empty() {
        return String::new();
    }
    format!(
        " plain={}",
        plain
            .iter()
            .map(|(a, b)| format!("{a}:{b}"))
            .collect::<Vec<_>>()
            .join(",")
    )
}
