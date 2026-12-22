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

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheValue {
    /// Python's `int`. The engine prints these with `%zu`/`%llu`, so `u64` holds every value it can
    /// send. An all-digit value past `u64::MAX` (which the engine cannot print) is a refusal here,
    /// where Python returns a bigger int: `rust_differs`.
    Int(u64),
    /// A value Python leaves as a string.
    Text(String),
}

/// Why a `CACHE CLEAR` answer is not figures: the engine's refusal or Python's `int()` error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheRefusal {
    /// The engine's `CACHE ERR` refusal.
    Refused(String),
    /// Python's `int()` `ValueError` message.
    BadNumber(String),
}

impl std::fmt::Display for CacheRefusal {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(text) | Self::BadNumber(text) => out.write_str(text),
        }
    }
}

impl std::error::Error for CacheRefusal {}

/// Generated from Python's `unicodedata` (see the golden's `python_version`); the `cache_clear` golden
/// test fails if they drift.
const PY_DECIMAL_DIGIT_RANGES: &[(u32, u32)] = &[
    (48, 57),
    (1632, 1641),
    (1776, 1785),
    (1984, 1993),
    (2406, 2415),
    (2534, 2543),
    (2662, 2671),
    (2790, 2799),
    (2918, 2927),
    (3046, 3055),
    (3174, 3183),
    (3302, 3311),
    (3430, 3439),
    (3558, 3567),
    (3664, 3673),
    (3792, 3801),
    (3872, 3881),
    (4160, 4169),
    (4240, 4249),
    (6112, 6121),
    (6160, 6169),
    (6470, 6479),
    (6608, 6617),
    (6784, 6793),
    (6800, 6809),
    (6992, 7001),
    (7088, 7097),
    (7232, 7241),
    (7248, 7257),
    (42528, 42537),
    (43216, 43225),
    (43264, 43273),
    (43472, 43481),
    (43504, 43513),
    (43600, 43609),
    (44016, 44025),
    (65296, 65305),
    (66720, 66729),
    (68912, 68921),
    (69734, 69743),
    (69872, 69881),
    (69942, 69951),
    (70096, 70105),
    (70384, 70393),
    (70736, 70745),
    (70864, 70873),
    (71248, 71257),
    (71360, 71369),
    (71472, 71481),
    (71904, 71913),
    (72016, 72025),
    (72784, 72793),
    (73040, 73049),
    (73120, 73129),
    (73552, 73561),
    (92768, 92777),
    (92864, 92873),
    (93008, 93017),
    (120_782, 120_831),
    (123_200, 123_209),
    (123_632, 123_641),
    (124_144, 124_153),
    (125_264, 125_273),
    (130_032, 130_041),
];

/// Generated from Python's `unicodedata` (see the golden's `python_version`); the `cache_clear` golden
/// test fails if they drift.
const PY_OTHER_DIGIT_RANGES: &[(u32, u32)] = &[
    (178, 179),
    (185, 185),
    (4969, 4977),
    (6618, 6618),
    (8304, 8304),
    (8308, 8313),
    (8320, 8329),
    (9312, 9320),
    (9332, 9340),
    (9352, 9360),
    (9450, 9450),
    (9461, 9469),
    (9471, 9471),
    (10102, 10110),
    (10112, 10120),
    (10122, 10130),
    (68160, 68163),
    (69216, 69224),
    (69714, 69722),
    (127_232, 127_242),
];

#[doc(hidden)]
#[must_use]
pub fn py_decimal_digit_ranges() -> &'static [(u32, u32)] {
    PY_DECIMAL_DIGIT_RANGES
}

#[doc(hidden)]
#[must_use]
pub fn py_other_digit_ranges() -> &'static [(u32, u32)] {
    PY_OTHER_DIGIT_RANGES
}

fn py_decimal_digit(c: char) -> Option<u32> {
    let cp = c as u32;
    PY_DECIMAL_DIGIT_RANGES.iter().find_map(|&(start, end)| {
        if (start..=end).contains(&cp) {
            Some((cp - start) % 10)
        } else {
            None
        }
    })
}

fn py_isdigit(c: char) -> bool {
    let cp = c as u32;
    py_decimal_digit(c).is_some()
        || PY_OTHER_DIGIT_RANGES
            .iter()
            .any(|&(start, end)| (start..=end).contains(&cp))
}

fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn bad_number(text: &str) -> CacheRefusal {
    CacheRefusal::BadNumber(format!(
        "invalid literal for int() with base 10: {}",
        flowtilla_models::pyfmt::py_repr_str(text)
    ))
}

fn cache_value(text: &str) -> Result<CacheValue, CacheRefusal> {
    if text.is_empty() || !text.chars().all(py_isdigit) {
        return Ok(CacheValue::Text(text.to_string()));
    }
    let mut value = 0_u64;
    for c in text.chars() {
        let Some(digit) = py_decimal_digit(c) else {
            return Err(bad_number(text));
        };
        value = value
            .checked_mul(10)
            .and_then(|n| n.checked_add(u64::from(digit)))
            .ok_or_else(|| bad_number(text))?;
    }
    Ok(CacheValue::Int(value))
}

/// Parse a `CACHE CLEAR` answer as `serve/engine/process_control.py::ProcessEngine.clear_cache` does.
///
/// # Errors
/// Returns the engine's refusal or Python's `int()` conversion error.
pub fn cache_answer(line: &str) -> Result<Vec<(String, CacheValue)>, CacheRefusal> {
    let line = line.trim_matches(py_space);
    if let Some(rest) = line.strip_prefix("CACHE ERR") {
        let rest = rest.trim_matches(py_space);
        return Err(CacheRefusal::Refused(if rest.is_empty() {
            "the engine refused to clear the cache".to_string()
        } else {
            rest.to_string()
        }));
    }
    let mut out: Vec<(String, CacheValue)> = Vec::new();
    for token in py_split(line).into_iter().skip(1) {
        let (key, value) = token.split_once('=').unwrap_or((token, ""));
        let value = cache_value(value)?;
        if let Some((_, old)) = out.iter_mut().find(|(candidate, _)| candidate == key) {
            *old = value;
        } else {
            out.push((key.to_string(), value));
        }
    }
    Ok(out)
}

/// `auto flags: ...`, printed once before READY (process.py:117).
pub const AUTO_FLAGS: &str = "auto flags: ";

/// The newest verified engine version: the newest range's start in
/// [`crate::basalt::wire_profile`].
pub use crate::basalt::wire_profile::VERIFIED_ENGINE_VERSION;

/// The version of an engine's `engine=` word: `major.minor.patch`, an optional `v` in
/// front and an optional suffix after the patch (`0.10.0`, `v0.10.0`, `0.10.0-dev`,
/// `0.10.0+a4cfc94f7`, `v0.11.0rc1` -> `(0, 11, 0)`). `None` where the word is not a
/// version at all (`""`, `abc`, `1.2`, `1.2.x`).
#[must_use]
pub fn engine_version(s: &str) -> Option<(u32, u32, u32)> {
    /// The leading ASCII digits of `s` as a number, with the rest of the string.
    fn digits(s: &str) -> Option<(u32, &str)> {
        let end = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
        let (head, rest) = s.split_at(end);
        if head.is_empty() {
            return None;
        }
        Some((head.parse().ok()?, rest))
    }
    let rest = s.strip_prefix('v').unwrap_or(s);
    let (major, rest) = digits(rest)?;
    let (minor, rest) = digits(rest.strip_prefix('.')?)?;
    let (patch, _suffix) = digits(rest.strip_prefix('.')?)?;
    Some((major, minor, patch))
}

/// The ERR codes with a machine-readable form: `ERR <code> key=N ...: <message>` (errors.py:6).
pub const ERR_CODES: [&str; 3] = ["context_overflow", "context_no_room", "context_kv_room"];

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
    /// `context_overflow`, `context_no_room` or `context_kv_room`; `None` for a plain `ERR <text>`.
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

/// One ` <match>:<held>[:turn]` word of a `PMATCH` line (process_slots.py:326-330): a `:turn`
/// entry is a partial match that keeps the slot's latest turn checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PmatchEntry {
    /// The `match` number: prompt tokens the slot's held conversation covers.
    pub matched: i64,
    /// The `held` number: the engine's count for the slot.
    pub held: i64,
    /// Whether the word ended with `:turn`.
    pub turn: bool,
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
    /// `PMATCH <handle> <match>:<held>[:turn] ...` (process_slots.py:316-338, `_meet`).  Each word
    /// after the handle is parsed on its own into an `Ok` [`PmatchEntry`] (one `:turn` suffix
    /// stripped, as Python's `removesuffix(":turn")` does) or an `Err` carrying the word: the
    /// engine reads them positionally, one per slot, and only the first `batch` entries, so a
    /// malformed word past the batch must not refuse the line here - the board refuses at the
    /// first malformed entry within the batch, and the counter counts any `Err` on the line.
    Pmatch {
        handle: i64,
        entries: Vec<Result<PmatchEntry, String>>,
        /// The line as received (unframed), so a reply whose pairs do not read
        /// can be named whole in the error instead of rebuilt as `PMATCH <handle>`.
        raw: String,
    },
    /// `VRAM k=v ...`: the expert cache's figures after a resize (process.py:844-852).
    Vram(Vec<(String, String)>),
    /// `TRACE path=<file>` (process.py:889-890).
    TraceOk(String),
    /// `TRACE ERR <why>` (process.py:887-888).
    TraceErr(String),
    /// The whole stripped `CACHE ...` answer (`serve/engine/process_control.py::ProcessEngine.clear_cache`).
    Cache(String),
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
    /// The batch slot a slot line names: `BT <slot> ..`, `BP <slot> ..` and `BDONE <slot> ..`
    /// carry one; every other line is `None`. Python's reader routes exactly these three
    /// kinds to the slot's queue (`serve/engine/process_run.py::EngineRun.read_output`).
    #[must_use]
    pub fn batch_slot(&self) -> Option<i64> {
        if let Self::Bt { slot, .. } | Self::Bp { slot, .. } = self {
            return Some(*slot);
        }
        if let Self::Bdone(done) = self {
            return Some(done.slot);
        }
        None
    }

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
            // `_meet` (process_slots.py:326-330): a `:turn` suffix comes off once, and the
            // rest must be exactly `int:int`. Each word reads on its own: a bad word is an
            // `Err` carrying it, never a refusal of the words around it.
            let entries = f[2..]
                .iter()
                .map(|w| {
                    let (rest, turn) = match w.strip_suffix(":turn") {
                        Some(rest) => (rest, true),
                        None => (*w, false),
                    };
                    match rest.split_once(':').and_then(|(a, h)| Some((int(a)?, int(h)?))) {
                        Some((matched, held)) => Ok(PmatchEntry { matched, held, turn }),
                        None => Err(w.to_string()),
                    }
                })
                .collect();
            return Some(EngineLine::Pmatch {
                handle,
                entries,
                raw: s.to_string(),
            });
        }
        return Some(EngineLine::Other(s.to_string()));
    }
    if s.starts_with("CONV ") {
        return Some(EngineLine::Conv(facts(s)));
    }
    if s.starts_with("VRAM ") {
        return Some(EngineLine::Vram(facts(s)));
    }
    if s.starts_with("CACHE ") {
        return Some(EngineLine::Cache(s.trim().to_string()));
    }
    if let Some(rest) = s.strip_prefix("TRACE path=") {
        return Some(EngineLine::TraceOk(rest.trim().to_string()));
    }
    if let Some(rest) = s.strip_prefix("TRACE ERR") {
        return Some(EngineLine::TraceErr(rest.trim().to_string()));
    }
    if s.starts_with("ENC OK ") {
        // process.py:954 keeps `line[4:]` - only the `ENC ` tag (4 chars) comes off, so the
        // payload is `OK <n> <nx> <ny> <ms>`, `OK` and all: the vision cache's `reply_tokens`
        // (vision.py:730, `int(line.split()[1])` of an `OK <n> ...` reply) reads that `OK`.
        // Stripping `ENC OK ` instead would drop the `OK` the cache requires.
        return Some(EngineLine::EncOk(s["ENC ".len()..].trim().to_string()));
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
    // `request_err` (process_lines.py 155-167): a coded `context_kv_room` is
    // always the request's, and a `context_overflow` / `context_no_room`
    // with the fields its arm needs is too; anything else falls through to
    // the `REQUEST_ERRS` check on the stripped message.
    let request = coded_request(code.as_ref(), &fields) || REQUEST_ERRS.iter().any(|p| message.starts_with(p));
    EngineErr {
        code,
        fields,
        message,
        request,
        fatal,
    }
}

/// Whether a coded ERR is the request's by its code and fields alone
/// (`request_err`'s first three arms): `context_kv_room` with any fields,
/// `context_overflow` with `prompt` + `context` + `max_new`, `context_no_room`
/// with `prompt` + `context`.
#[must_use]
pub(crate) fn coded_request(code: Option<&String>, fields: &[(String, i64)]) -> bool {
    let has = |keys: &[&str]| keys.iter().all(|k| fields.iter().any(|(f, _)| f == k));
    match code.map(String::as_str) {
        Some("context_kv_room") => true,
        Some("context_overflow") => has(&["prompt", "context", "max_new"]),
        Some("context_no_room") => has(&["prompt", "context"]),
        _ => false,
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
    /// `GENT <max_new><keys>[ clip=1] <nbytes>[ plain=a:b,...][ cut=c,...]` then the raw text on the next line
    /// (process.py:2026-2027, prompt.py:91-95).  [`Command::to_parts`] returns the header and the bytes.
    GenT {
        max_new: i64,
        keys: String,
        clip: bool,
        plain: Vec<(i64, i64)>,
        /// The ` cut=c,...` word, written as given: the caller delivers the cuts as ascending, deduplicated byte
        /// offsets (prompt.py:86-89).
        cuts: Vec<i64>,
        body: Vec<u8>,
    },
    /// `PROMPT <nbytes>[ plain=a:b,...][ cut=c,...]` then the raw text (process.py:1877-1878, prompt.py:91-95).
    Prompt {
        plain: Vec<(i64, i64)>,
        /// The ` cut=c,...` word, written as given: the caller delivers the cuts as ascending, deduplicated byte
        /// offsets (prompt.py:86-89).
        cuts: Vec<i64>,
        body: Vec<u8>,
    },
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
    /// `CACHE CLEAR`: empty the conversation cache (`serve/engine/process_control.py::ProcessEngine.clear_cache`).
    CacheClear,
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
                cuts,
                body,
            } => (
                gent_head(*max_new, keys, *clip, plain, cuts, body.len()),
                Some(body.clone()),
            ),
            Command::Prompt { plain, cuts, body } => (
                format!("PROMPT {}{}{}", body.len(), plain_key(plain), cut_key(cuts)),
                Some(body.clone()),
            ),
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
            Command::Vram(mib) => (vram_head(*mib), None),
            Command::Sleep => ("SLEEP".to_string(), None),
            Command::Wake => ("WAKE".to_string(), None),
            Command::Trace => ("TRACE".to_string(), None),
            Command::CacheClear => ("CACHE CLEAR".to_string(), None),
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

/// `VRAM[ <mib>]`, the head of [`Command::Vram`] (process.py:772).
fn vram_head(mib: Option<i64>) -> String {
    match mib {
        None => "VRAM".to_string(),
        Some(m) => format!("VRAM {m}"),
    }
}

/// `GENT <max_new><keys>[ clip=1] <nbytes>[ plain=a:b,...][ cut=c,...]`, the header of [`Command::GenT`]
/// (process.py:2026-2027).
fn gent_head(max_new: i64, keys: &str, clip: bool, plain: &[(i64, i64)], cuts: &[i64], nbytes: usize) -> String {
    format!(
        "GENT {}{}{} {}{}{}",
        max_new,
        keys,
        if clip { " clip=1" } else { "" },
        nbytes,
        plain_key(plain),
        cut_key(cuts)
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

/// ` plain=a:b,...` of a text prompt's literal spans (process.py:1876, 2025), or nothing.  The plain and cut
/// words come in this order, as Python's `PromptText.header_words()` emits them (prompt.py:91-95).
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

/// ` cut=c,...` of a text prompt's cut offsets (prompt.py:91-95), or nothing.  Written as given: the caller
/// delivers them ascending and deduplicated, like Python's `PromptText.byte_cuts()` (prompt.py:86-89).
fn cut_key(cuts: &[i64]) -> String {
    if cuts.is_empty() {
        return String::new();
    }
    format!(" cut={}", cuts.iter().map(i64::to_string).collect::<Vec<_>>().join(","))
}

/// The engine's `self.last` dict, as `_parse_done` writes it and `_bdone_last` updates it
/// (process.py:752-766, 1278-1286): one `Option` per key the Python can hold, `None` being an absent key.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Last {
    /// `generated` (process.py:753, 1285-1286).
    pub generated: Option<i64>,
    /// `prompt_tokens` (process.py:753).
    pub prompt_tokens: Option<i64>,
    /// `drafts_accepted` (process.py:756, 1279-1280).
    pub drafts_accepted: Option<i64>,
    /// `drafts_offered` (process.py:756, 1279-1280).
    pub drafts_offered: Option<i64>,
    /// `reused` (process.py:756).
    pub reused: Option<i64>,
    /// `hits` (process.py:758, 1283-1284).
    pub hits: Option<i64>,
    /// `lookups` (process.py:758, 1283-1284).
    pub lookups: Option<i64>,
    /// `file_reads` (process.py:760).
    pub file_reads: Option<i64>,
    /// `prompt_read` (process.py:762).
    pub prompt_read: Option<i64>,
    /// `offloaded` (process.py:764, 1283-1284).
    pub offloaded: Option<i64>,
    /// `windows` (process.py:766, 1281-1282).
    pub windows: Option<i64>,
    /// `prompt_ms` (process.py:753).
    pub prompt_ms: Option<f64>,
    /// `decode_ms` (process.py:754, 1285).
    pub decode_ms: Option<f64>,
    /// `finish` (process.py:754, 1285).
    pub finish: Option<String>,
}

/// A wire line the Python reference would have raised on: a field out of its range (its `IndexError`) or a number
/// it cannot parse (its `ValueError`).  The error of [`parse_done`] and [`bdone_last`].
#[derive(Clone, Debug, PartialEq)]
pub enum WireError {
    /// `line` is the line as it was asked (a BDONE field list joined back with single spaces), `why` names the
    /// field and what was wrong with it.
    Malformed { line: String, why: String },
}

impl std::fmt::Display for WireError {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WireError::Malformed { line, why } => write!(out, "malformed wire line {line:?}: {why}"),
        }
    }
}

impl std::error::Error for WireError {}

/// Python's `str.split()` with no arguments — what `_parse_done` calls on `line` (process.py:751), and what the
/// reader splits before handing the fields to `_note_bdone` and `_bdone_last` (process.py:1267, 1272).  The fields
/// are the runs of characters `str.isspace` counts, and leading or trailing whitespace gives no empty field.
/// `char::is_whitespace` is the Unicode `White_Space` property, which Python counts too; the difference is the
/// four C0 separators U+001C to U+001F, whitespace to Python and not to Rust, counted here as well.
#[must_use]
pub fn py_split(line: &str) -> Vec<&str> {
    let py_space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    line.split(py_space).filter(|s| !s.is_empty()).collect()
}

/// Whether every `_` in `s` sits between two ASCII digits — the only underscores Python's `int` and `float` take;
/// `_1`, `1_`, `1__2` and anything beside a non-digit raise there.
fn underscores_between_digits(s: &str) -> bool {
    let c: Vec<char> = s.chars().collect();
    c.iter().enumerate().all(|(k, &ch)| {
        ch != '_' || (k > 0 && c[k - 1].is_ascii_digit() && k + 1 < c.len() && c[k + 1].is_ascii_digit())
    })
}

/// `s` with its underscores removed — only ever call it after [`underscores_between_digits`] approved them.
fn without_underscores(s: &str) -> String {
    s.chars().filter(|&c| c != '_').collect()
}

/// Python's `int(s)` for the forms the engine can write: an optional `+` or `-`, then ASCII digits in which single
/// underscores may sit between two digits (`int("1_000")` is 1000).  Anything else is `None`, where Python raises
/// `ValueError`.  Two narrowings, both outside what the engine writes: Python also takes non-ASCII decimal digits
/// (`int("٣")` is 3), never here; and a digit run that overflows `i64` grows Python's int but is `None` here.
fn py_int(s: &str) -> Option<i64> {
    let body = s.strip_prefix('-').or_else(|| s.strip_prefix('+')).unwrap_or(s);
    if body.is_empty() || !body.chars().all(|c| c.is_ascii_digit() || c == '_') {
        return None;
    }
    if !underscores_between_digits(body) {
        return None;
    }
    let plain = without_underscores(body);
    if s.starts_with('-') {
        format!("-{plain}").parse::<i64>().ok()
    } else {
        plain.parse::<i64>().ok()
    }
}

/// Python's `float(s)` for the forms the engine can write: Rust's `str::parse::<f64>` after the underscores
/// between digits are removed (`float("1_0.5")` is 10.5).  Rust's parse takes `inf`, `infinity` and `nan`, signed
/// and case-insensitive, as Python does; an underscore outside digits (`"1__2"`, `"in_f"`) is rejected as Python
/// rejects it.  Python's `float` also takes non-ASCII digits and surrounding whitespace, and forms like `"5."`;
/// Rust's parse takes none of them, and the engine writes only `repr` floats.
fn py_float(s: &str) -> Option<f64> {
    if !underscores_between_digits(s) {
        return None;
    }
    without_underscores(s).parse::<f64>().ok()
}

/// `_parse_done` (process.py:750-768): the whole `self.last` a `DONE` line leaves.  `f[1]` to `f[5]` are required,
/// and every optional group is gated by `len(f)` exactly as the Python's `if`s at process.py:755-766 gate it.
/// `read_ms` (process.py:752) and `_echo_request` (process.py:767-768) touch neither `last` nor the caller, so
/// they are not mirrored here.
///
/// # Errors
///
/// [`WireError::Malformed`] where Python raises: fewer than 6 fields (`IndexError`) or a field `int`/`float`
/// refuses (`ValueError`).  A bad value inside an optional group leaves Python's `self.last` half-updated; there
/// is no half-`Last` here, only the error.
pub fn parse_done(line: &str) -> Result<Last, WireError> {
    let f = py_split(line);
    if f.len() < 6 {
        return Err(WireError::Malformed {
            line: line.to_string(),
            why: format!("{} fields, and Python reads f[5] out of that", f.len()),
        });
    }
    let malformed = |why: String| WireError::Malformed {
        line: line.to_string(),
        why,
    };
    let want_int = |n: usize| -> Result<i64, WireError> {
        py_int(f[n]).ok_or_else(|| malformed(format!("int(f[{n}]) = {:?} is not an int", f[n])))
    };
    let want_float = |n: usize| -> Result<f64, WireError> {
        py_float(f[n]).ok_or_else(|| malformed(format!("float(f[{n}]) = {:?} is not a float", f[n])))
    };
    let mut last = Last {
        generated: Some(want_int(1)?),
        prompt_tokens: Some(want_int(2)?),
        drafts_accepted: None,
        drafts_offered: None,
        reused: None,
        hits: None,
        lookups: None,
        file_reads: None,
        prompt_read: None,
        offloaded: None,
        windows: None,
        prompt_ms: Some(want_float(3)?),
        decode_ms: Some(want_float(4)?),
        finish: Some(f[5].to_string()),
    };
    if f.len() >= 9 {
        last.drafts_accepted = Some(want_int(6)?);
        last.drafts_offered = Some(want_int(7)?);
        last.reused = Some(want_int(8)?);
    }
    if f.len() >= 11 {
        last.hits = Some(want_int(9)?);
        last.lookups = Some(want_int(10)?);
    }
    if f.len() >= 13 {
        last.file_reads = Some(want_int(12)?);
    }
    if f.len() >= 15 {
        last.prompt_read = Some(want_int(14)?);
    }
    if f.len() >= 16 {
        last.offloaded = Some(want_int(15)?);
    }
    if f.len() >= 17 {
        last.windows = Some(want_int(16)?);
    }
    Ok(last)
}

/// `_note_bdone` (process.py:1267-1270): the slot's `(accepted, offered)` from a BDONE's fields, `(None, None)`
/// when unknown; the wall-clock stamp Python stores beside them is not the wire's, so it is not here.  `known` is
/// Python's: `len(f) >= 7` with both fields `isdigit` — here, as elsewhere in this crate, "non-empty and all ASCII
/// digits".  Python's `isdigit` is also true for other Unicode digits (`٣`, and even a superscript `²` whose
/// `int` would then raise); such a field is known to Python and unknown to us.
#[must_use]
pub fn note_bdone(f: &[&str]) -> (Option<i64>, Option<i64>) {
    let known = f.len() >= 7 && digits(f[5]) && digits(f[6]);
    if known {
        (py_int(f[5]), py_int(f[6]))
    } else {
        (None, None)
    }
}

/// `_bdone_last` (process.py:1272-1286): the thread's `last` after a BDONE.  Fewer than five fields and the Python
/// returns without touching `self.last`, so `prior` comes back unchanged.  Otherwise `drafts_accepted`,
/// `drafts_offered`, `windows`, `hits`, `lookups` and `offloaded` are dropped (process.py:1278 — never an earlier
/// run's) and put back only behind their own gates: `>= 7` with both `f[5]` and `f[6]` `isdigit`, `>= 8` with
/// `f[7]`, `>= 11` with all of `f[8..11]`; then `finish` and `decode_ms` come from `f[3]` and `f[4]`, and
/// `generated` from `f[2]` when it is `isdigit` (Python's unbounded `int` becoming `None` if the digits overflow
/// `i64`) or stays `prior`'s.  Python's `isinstance(self.last, dict)` guard is this type's own.
///
/// # Errors
///
/// [`WireError::Malformed`] when `float(f[4])` is not a number — Python's `ValueError` at process.py:1285.
pub fn bdone_last(prior: &Last, f: &[&str]) -> Result<Last, WireError> {
    if f.len() < 5 {
        return Ok(prior.clone());
    }
    let mut last = prior.clone();
    last.drafts_accepted = None;
    last.drafts_offered = None;
    last.windows = None;
    last.hits = None;
    last.lookups = None;
    last.offloaded = None;
    if f.len() >= 7 && digits(f[5]) && digits(f[6]) {
        last.drafts_accepted = py_int(f[5]);
        last.drafts_offered = py_int(f[6]);
    }
    if f.len() >= 8 && digits(f[7]) {
        last.windows = py_int(f[7]);
    }
    if f.len() >= 11 && f[8..11].iter().all(|&x| digits(x)) {
        last.hits = py_int(f[8]);
        last.lookups = py_int(f[9]);
        last.offloaded = py_int(f[10]);
    }
    last.finish = Some(f[3].to_string());
    last.decode_ms = Some(py_float(f[4]).ok_or_else(|| WireError::Malformed {
        line: f.join(" "),
        why: format!("float(f[4]) = {:?} is not a float", f[4]),
    })?);
    last.generated = if digits(f[2]) { py_int(f[2]) } else { prior.generated };
    Ok(last)
}

#[cfg(test)]
mod tests {
    use super::{engine_version, VERIFIED_ENGINE_VERSION};

    /// Every shape the `engine=` word carries in the wild: the bare version, the `v`
    /// form, and a suffix after the patch.
    #[test]
    fn engine_version_reads_the_shapes_engines_print() {
        assert_eq!(engine_version("0.10.0"), Some((0, 10, 0)));
        assert_eq!(engine_version("v0.10.0"), Some((0, 10, 0)));
        assert_eq!(engine_version("0.10.0-dev"), Some((0, 10, 0)));
        assert_eq!(engine_version("0.10.0+a4cfc94f7"), Some((0, 10, 0)));
        assert_eq!(engine_version("v0.11.0rc1"), Some((0, 11, 0)));
    }

    /// The words that are no version at all: the gate reads them as unknown, never as
    /// a number.
    #[test]
    fn engine_version_refuses_what_is_not_a_version() {
        assert_eq!(engine_version(""), None);
        assert_eq!(engine_version("abc"), None);
        assert_eq!(engine_version("1.2"), None);
        assert_eq!(engine_version("1.2.x"), None);
    }

    /// The verified ranges are half-open: a version in `[0.10.0, 0.11.0)` is v010
    /// (any 0.10.x patch, including 0.10.1), and 0.11.0 itself is past every
    /// range. `VERIFIED_ENGINE_VERSION` is the v010 range's start, not a
    /// newest-version cutoff.
    #[test]
    fn engine_version_range_boundaries_are_half_open() {
        let start = VERIFIED_ENGINE_VERSION;
        let end = (0, 11, 0);
        for in_range in [(0, 10, 0), (0, 10, 1), (0, 10, 99)] {
            assert!(in_range >= start && in_range < end, "{in_range:?} is in the v010 range");
        }
        for past in [(0, 11, 0), (0, 12, 0), (1, 0, 0)] {
            assert!(!(past >= start && past < end), "{past:?} is past every verified range");
        }
        assert!((0, 7, 2) < start, "0.7.2 is in the v07 range, below the v010 start");
    }
}
