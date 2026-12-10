//! LC5 run 8 — the `keep_firsts_only` property test: it ends the
//! one-case-at-a-time loop of `openai_child_lc5_firsts.rs` over generated
//! fragment sequences.
//!
//! A seeded xorshift generator builds 1-4 true tool calls (ids `c<n>`, names
//! from {f, g, h}, 1-4 argument pieces) and serialises them into an upstream
//! fragment stream in one of eight dialects:
//!
//! - `a`: each call at its own index, `id` + `name` on the call's first
//!   fragment only, argument pieces on their own fragments;
//! - `b`: like `a`, with the `name` repeated on every fragment of the call;
//! - `c`: like `a`, with the `id` repeated on every fragment of the call;
//! - `d`: every call at index-less fragments (they all land on index 0,
//!   `as_u32`'s default), the `id` (+ `name`) on the first fragment of each
//!   call;
//! - `e`: like `a`, but some continuation fragments carry `"id": ""` and/or
//!   `"function": {"name": ""}`;
//! - `f`: like `a`, but the `id` arrives late: the call's first fragment has
//!   the `name` only, the second carries the `id` (with the name repeated or
//!   absent) - argument text after it keeps flowing with neither field;
//! - `g`: like `a`, but the `name` arrives late: the call's first fragment
//!   has the `id` only, the second carries the `name` (with the id repeated
//!   or absent) - argument text after it keeps flowing with neither field,
//!   except when the late name came without the id: then every later
//!   fragment repeats the id (a `c`-style upstream whose name arrives late);
//! - `h`: like `d`, and its first call opens like `d`, but every later call
//!   opens at the index the earlier calls already used with the `name` only
//!   (no id), its `id` arriving on the next fragment (late id, with the name
//!   repeated or absent). Its name always differs from the call before it.
//!
//! Excluded by design: dialect `d` **without** ids - two same-name calls
//! piled on index 0 cannot be told apart by any consumer (the integrator's
//! known LOW), so the generator never produces that shape: every `d` call
//! names itself with its id. `h` keeps the ids too (late is still present),
//! but a name-only `h` opener that repeats the open call's name is the same
//! indistinguishable shape arriving one fragment before the id that could
//! tell it apart, so consecutive `h` names differ.
//!
//! Property 1 (ground truth): the fragments run through `parse_chunk` and
//! `keep_firsts_only` exactly as the forward loop does (`stream.rs`
//! L1142-1147), and a contract consumer that opens a call at an `id` or
//! `name` fragment and appends argument text to the open call of that index
//! assembles exactly the true calls - ids, names, arguments, in order, each
//! id and each name passed exactly once. A fragment that carries only an id
//! while the open call has none is that call's late id (the id the name-only
//! first fragment left out), not a new call: `keep_firsts_only`'s late-id
//! rule and Python's `_call` overwrite (below) both fold it into the open
//! call, and dialect `f` would be unrepresentable without this merge. The
//! mirror holds: a fragment that carries a name while the open call has an
//! id but no name is that call's late name (what `keep_firsts_only`'s
//! late-name rule passes through with the repeated id cleared), and without
//! that merge dialect `g` would be unrepresentable.
//!
//! Property 2 (differential): Python's only fragment merge is basalt
//! @ 0db0a4faa `serve/monitor.py` `_call` lines 165-182, fed by `_eat`
//! L194-197 for the `openai` api: per slot the first fragment opens the
//! call, a non-empty `id` or `name` overwrites, arguments concatenate. For
//! the dialects where every call has its own index (`a`, `b`, `c`, `e`, `f`,
//! `g`) the assembled result must equal what `_call` gives; `d` and `h` are
//! where Python merges every call into slot 0 - their side of the same known
//! LOW - and are exempt. `py_call_ref` is `_call` ported line by line, cited
//! line by line; Python is never invoked at test time.
//!
//! The corpus **is** the seeded generator: the seed constant fixes every
//! case, and a failing run prints the seed and the case number, enough to
//! regenerate the case.

use std::collections::BTreeMap;

use flowtilla_engine::generate::ToolCallDelta;
use flowtilla_engine::openai_child::stream::{keep_firsts_only, parse_chunk};
use serde_json::{json, Map, Value};

const SEED: usize = 0x4C63_352D_5072_6F70; // "Lc5-Prop" in ASCII
const CASES: usize = 5000;

fn seed_text() -> String {
    format!("seed 0x{SEED:016X} ({SEED})")
}

// ------------------------------------------------------------------ generator

struct Rng(usize);

impl Rng {
    fn next_u(&mut self) -> usize {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        self.next_u() % n
    }
}

/// One argument-piece text; index 0 is the empty string, the piece a late-id
/// fragment brings when the call has no more argument text.
const POOL: [&str; 9] = ["", "{", "\"a\":", "1", "}", "x", "[]", ",", " \"q\":"];
const NAMES: [&str; 3] = ["f", "g", "h"];

#[derive(Clone, Debug, PartialEq)]
struct TrueCall {
    id: String,
    name: String,
    args: String,
}

/// One upstream fragment as the SSE `delta.tool_calls` item: the keys the
/// dialect leaves out are absent, `"id": ""` is `Some(String::new())`.
#[derive(Clone, Debug, PartialEq)]
struct Frag {
    index: Option<u32>,
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    args_piece: usize,
}

#[derive(Clone, Debug)]
struct Case {
    no: usize,
    dialect: char,
    names: Vec<usize>,
    pieces: Vec<Vec<usize>>,
    coins: Vec<Vec<usize>>,
    calls: Vec<TrueCall>,
    fragments: Vec<Frag>,
}

/// One fragment of a dialect's call: `(index, id, name, piece)`, ids and
/// names borrowed from the call.
type FragSpec<'a> = (Option<u32>, Option<&'a str>, Option<&'a str>, usize);

/// The fragments of one call of a dialect.
fn call_frags<'a>(
    dialect: char,
    k: usize,
    index: Option<u32>,
    id: &'a str,
    name: &'a str,
    ps: &'a [usize],
    cs: &'a [usize],
) -> Vec<FragSpec<'a>> {
    let opener = |id: Option<&'a str>, name: Option<&'a str>| (index, id, name, ps[0]);
    let tail = |id: Option<&'a str>, name: Option<&'a str>, from: usize| {
        ps.iter().skip(from).map(|p| (index, id, name, *p)).collect::<Vec<_>>()
    };
    let late = |id: Option<&'a str>, name: Option<&'a str>| (index, id, name, ps.get(1).copied().unwrap_or(0));
    let coin = cs.first().copied().unwrap_or(0);
    match dialect {
        'a' | 'd' => {
            let mut v = vec![opener(Some(id), Some(name))];
            v.extend(tail(None, None, 1));
            v
        }
        'b' => {
            let mut v = vec![opener(Some(id), Some(name))];
            v.extend(tail(None, Some(name), 1));
            v
        }
        'c' => {
            let mut v = vec![opener(Some(id), Some(name))];
            v.extend(tail(Some(id), None, 1));
            v
        }
        'e' => {
            let mut v = vec![opener(Some(id), Some(name))];
            for (j, p) in ps.iter().enumerate().skip(1) {
                let c = cs.get(j - 1).copied().unwrap_or(0);
                let empty = Some("");
                v.push((
                    index,
                    if c & 1 == 1 { empty } else { None },
                    if c & 2 == 2 { empty } else { None },
                    *p,
                ));
            }
            v
        }
        'f' => {
            let mut v = vec![
                opener(None, Some(name)),
                late(Some(id), if coin == 1 { Some(name) } else { None }),
            ];
            v.extend(tail(None, None, 2));
            v
        }
        'g' => {
            let mut v = vec![
                opener(Some(id), None),
                late(if coin == 1 { None } else { Some(id) }, Some(name)),
            ];
            v.extend(tail(if coin == 1 { Some(id) } else { None }, None, 2));
            v
        }
        'h' => {
            if k == 0 {
                let mut v = vec![opener(Some(id), Some(name))];
                v.extend(tail(None, None, 1));
                v
            } else {
                let mut v = vec![
                    opener(None, Some(name)),
                    late(Some(id), if coin == 1 { Some(name) } else { None }),
                ];
                v.extend(tail(None, None, 2));
                v
            }
        }
        other => panic!("no dialect {other}"),
    }
}

fn render(no: usize, dialect: char, names: &[usize], pieces: &[Vec<usize>], coins: &[Vec<usize>]) -> Case {
    let mut calls = Vec::new();
    let mut fragments: Vec<Frag> = Vec::new();
    for (k, name_idx) in names.iter().enumerate() {
        let id = format!("c{}", k + 1);
        let name = NAMES[*name_idx].to_string();
        let args: String = pieces[k].iter().map(|p| POOL[*p]).collect();
        calls.push(TrueCall {
            id: id.clone(),
            name: name.clone(),
            args,
        });
        let at = u32::try_from(k).unwrap_or(u32::MAX);
        let index = if dialect == 'd' || dialect == 'h' {
            None
        } else {
            Some(at)
        };
        for (fi, iid, nname, piece) in call_frags(dialect, k, index, &id, &name, &pieces[k], &coins[k]) {
            fragments.push(Frag {
                index: fi,
                id: iid.map(str::to_string),
                name: nname.map(str::to_string),
                arguments: POOL[piece].to_string(),
                args_piece: piece,
            });
        }
    }
    Case {
        no,
        dialect,
        names: names.to_vec(),
        pieces: pieces.to_vec(),
        coins: coins.to_vec(),
        calls,
        fragments,
    }
}

fn gen_case(rng: &mut Rng, no: usize) -> Case {
    let dialect = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'][rng.below(8)];
    let n_calls = 1 + rng.below(4);
    let mut names = Vec::new();
    let mut pieces = Vec::new();
    let mut coins = Vec::new();
    for _ in 0..n_calls {
        let name = match names.last() {
            Some(prev) if dialect == 'h' => (prev + 1 + rng.below(NAMES.len() - 1)) % NAMES.len(),
            _ => rng.below(NAMES.len()),
        };
        names.push(name);
        let n_pieces = 1 + rng.below(4);
        let mut ps = Vec::new();
        for _ in 0..n_pieces {
            ps.push(1 + rng.below(POOL.len() - 1));
        }
        let mut cs = Vec::new();
        match dialect {
            'e' => cs.extend((0..n_pieces.saturating_sub(1)).map(|_| rng.below(4))),
            'f' | 'g' | 'h' => cs.push(rng.below(2)),
            _ => {}
        }
        pieces.push(ps);
        coins.push(cs);
    }
    render(no, dialect, &names, &pieces, &coins)
}

fn generated_corpus() -> Vec<Case> {
    let mut rng = Rng(SEED);
    (0..CASES).map(|i| gen_case(&mut rng, i)).collect()
}

// ------------------------------------------------- the forward path + consumer

fn chunk_json(f: &Frag) -> String {
    let mut tc = Map::new();
    if let Some(i) = f.index {
        tc.insert("index".to_string(), json!(i));
    }
    if let Some(id) = &f.id {
        tc.insert("id".to_string(), json!(id));
    }
    let mut fun = Map::new();
    if let Some(n) = &f.name {
        fun.insert("name".to_string(), json!(n));
    }
    fun.insert("arguments".to_string(), json!(&f.arguments));
    tc.insert("function".to_string(), Value::Object(fun));
    let mut delta = Map::new();
    delta.insert("tool_calls".to_string(), json!([Value::Object(tc)]));
    let mut choice = Map::new();
    choice.insert("index".to_string(), json!(0));
    choice.insert("delta".to_string(), Value::Object(delta));
    let doc = json!({"choices": [Value::Object(choice)]});
    serde_json::to_string(&doc).unwrap_or_else(|e| panic!("the fragment {f:?} does not serialise: {e}"))
}

type AsmCall = (Option<String>, Option<String>, String);

/// A contract consumer: a fragment that opens a call at its index starts a
/// new call there, argument text appends to the open call of that index. A
/// lone `id` on a call opened without one is that call's late id, not a new
/// call, and its mirror - a lone `name` on a call opened with an id but no
/// name - is that call's late name, not a new call (see the module header);
/// an `id` + `name` pair on a call that has both is a new call, because
/// `keep_firsts_only` clears the repeated name of a late id and the repeated
/// id of a late name, so only a new call passes both fields whole.
#[derive(Default)]
struct Consumer {
    open: BTreeMap<u32, usize>,
    calls: Vec<AsmCall>,
    ids: Vec<usize>,
    names: Vec<usize>,
}

impl Consumer {
    fn feed(&mut self, d: &ToolCallDelta) {
        let open = self.open.get(&d.index).copied();
        // The contract, not `keep_firsts_only`'s rules: a call's id and its
        // name are each sent once, so a fragment that carries a field the open
        // call already holds - equal or not - can only be the first fragment
        // of the next call; a field the open call still lacks is its late id
        // or late name.
        let new_call = open.is_none_or(|k| {
            let (id, name, _) = &self.calls[k];
            (d.id.is_some() && id.is_some()) || (d.name.is_some() && name.is_some())
        });
        let k = if new_call {
            let k = self.calls.len();
            self.calls.push((None, None, String::new()));
            self.ids.push(0);
            self.names.push(0);
            self.open.insert(d.index, k);
            k
        } else {
            match open {
                Some(k) => k,
                None => panic!("a fragment continued a call that was never opened"),
            }
        };
        if d.id.is_some() {
            self.ids[k] += 1;
            self.calls[k].0.clone_from(&d.id);
        }
        if d.name.is_some() {
            self.names[k] += 1;
            self.calls[k].1.clone_from(&d.name);
        }
        self.calls[k].2.push_str(&d.arguments);
    }
}

// ------------------------------------------------------- the `_call` port

/// `serve/monitor.py` `_call` (basalt @ 0db0a4faa, L165-182), ported line by
/// line, fed the fragments the way `_eat` feeds it the `openai` deltas
/// (L194-197: slot `part.get("index", 0)`, id, name, arguments, `whole`
/// false). L170-171's `len(calls) >= TOOL_CALLS` cap (`TOOL_CALLS = 64`,
/// L20) can never fire: a case has at most 4 calls. L181-182's `_truncate`
/// (L23-24) cuts at `CHARS = 131072` (L16): the corpus argument text is far
/// shorter, so they are the plain concatenation below.
fn py_call_ref(fragments: &[Frag]) -> Vec<(String, String, String)> {
    let mut calls: Vec<(String, String, String)> = Vec::new(); // L167: calls = record["tool_calls"]
    let mut slots: BTreeMap<u64, usize> = BTreeMap::new(); // L168: call = record["_slots"].get(slot)
    for f in fragments {
        let slot = f.index.map_or(0, u64::from); // L197: part.get("index", 0)
        let k = match slots.get(&slot) {
            None => {
                // L169-174: if call is None: ... call = {"id": "", "name": "", "arguments": ""}
                let k = calls.len();
                calls.push((String::new(), String::new(), String::new())); // L172
                slots.insert(slot, k); // L173-174: calls.append / _slots[slot] = call
                k
            }
            Some(k) => *k,
        };
        if let Some(id) = &f.id {
            if !id.is_empty() {
                calls[k].0.clone_from(id); // L175-176: if call_id: call["id"] = call_id
            }
        }
        if let Some(name) = &f.name {
            if !name.is_empty() {
                calls[k].1.clone_from(name); // L177-178: if name: call["name"] = name
            }
        }
        if !f.arguments.is_empty() {
            calls[k].2.push_str(&f.arguments); // L179-181: call["arguments"] + arguments
        }
    }
    calls
}

// ------------------------------------------------------------- the property

fn run_case(case: &Case) -> (Vec<AsmCall>, Vec<usize>, Vec<usize>) {
    let mut last: BTreeMap<u32, (Option<String>, Option<String>)> = BTreeMap::new();
    let mut got = Consumer::default();
    for f in &case.fragments {
        let data = chunk_json(f);
        let mut chunk = match parse_chunk(&data) {
            Ok(c) => c,
            Err(e) => panic!("a generated chunk does not parse: {e}: {data}"),
        };
        keep_firsts_only(&mut last, &mut chunk.delta.tool_calls);
        for d in &chunk.delta.tool_calls {
            got.feed(d);
        }
    }
    (got.calls, got.ids, got.names)
}

fn truth_view(case: &Case) -> (Vec<AsmCall>, Vec<(String, String, String)>) {
    (
        case.calls
            .iter()
            .map(|c| (Some(c.id.clone()), Some(c.name.clone()), c.args.clone()))
            .collect(),
        case.calls
            .iter()
            .map(|c| (c.id.clone(), c.name.clone(), c.args.clone()))
            .collect(),
    )
}

/// One case under all three assertions; `Err` carries the failing detail.
fn check_case(case: &Case) -> Result<(), String> {
    let (assembled, ids, names) = run_case(case);
    let (truth, truth_plain) = truth_view(case);
    if assembled != truth {
        return Err(format!(
            "the consumer assembled\n  {assembled:?}\nnot the true calls\n  {truth:?}"
        ));
    }
    for (k, c) in case.calls.iter().enumerate() {
        if ids.get(k).copied().unwrap_or(0) != 1 {
            return Err(format!(
                "call {} (id {}) carried its id {} times, not once",
                k, c.id, ids[k]
            ));
        }
        if names.get(k).copied().unwrap_or(0) != 1 {
            return Err(format!(
                "call {} (name {}) carried its name {} times, not once",
                k, c.name, names[k]
            ));
        }
    }
    if case.dialect != 'd' && case.dialect != 'h' {
        let py = py_call_ref(&case.fragments);
        if py != truth_plain {
            return Err(format!(
                "python _call folded the raw fragments to\n  {py:?}\nnot the true calls\n  {truth_plain:?}"
            ));
        }
        let asm_plain: Vec<(String, String, String)> = assembled
            .iter()
            .map(|(i, n, a)| (i.clone().unwrap_or_default(), n.clone().unwrap_or_default(), a.clone()))
            .collect();
        if py != asm_plain {
            return Err(format!(
                "python _call gave\n  {py:?}\nbut the consumer assembled\n  {asm_plain:?}"
            ));
        }
    }
    Ok(())
}

/// Greedy shrink of a failing case: fewer calls, then fewer argument pieces,
/// until nothing smaller fails.
fn shrink(case: &Case) -> Case {
    let mut best = case.clone();
    let mut improved = true;
    while improved {
        improved = false;
        while best.names.len() > 1 {
            let mut t = best.clone();
            let keep = t.names.len() - 1;
            t.names.truncate(keep);
            t.pieces.truncate(keep);
            t.coins.truncate(keep);
            t = render(t.no, t.dialect, &t.names, &t.pieces, &t.coins);
            if check_case(&t).is_err() {
                best = t;
                improved = true;
            } else {
                break;
            }
        }
        let mut k = 0;
        while k < best.pieces.len() {
            while best.pieces[k].len() > 1 {
                let mut t = best.clone();
                t.pieces[k].pop();
                if t.dialect == 'e' && t.coins[k].len() >= t.pieces[k].len() {
                    t.coins[k].pop();
                }
                t = render(t.no, t.dialect, &t.names, &t.pieces, &t.coins);
                if check_case(&t).is_err() {
                    best = t;
                    improved = true;
                } else {
                    break;
                }
            }
            k += 1;
        }
    }
    best
}

fn case_report(case: &Case, detail: &str, orig_no: usize) -> String {
    let (_, truth_plain) = truth_view(case);
    let chunks: Vec<String> = case.fragments.iter().map(chunk_json).collect();
    let py = if case.dialect == 'd' || case.dialect == 'h' {
        "skipped: index-less dialect, Python merges every call into slot 0 (the known LOW)".to_string()
    } else {
        format!("{:?}", py_call_ref(&case.fragments))
    };
    format!(
        "keep_firsts_only property failure: {}, case {orig_no}, printed minimal case below.\n\
         dialect: '{}'\n\
         true calls: {truth_plain:?}\n\
         fragments:\n{}\n\
         python _call: {py}\n\
         detail: {detail}",
        seed_text(),
        case.dialect,
        chunks.iter().map(|c| format!("  {c}")).collect::<Vec<_>>().join("\n"),
    )
}

#[test]
fn keep_firsts_only_property_over_generated_fragments() {
    let mut checked = 0;
    for case in generated_corpus() {
        let detail = match check_case(&case) {
            Ok(()) => {
                checked += 1;
                continue;
            }
            Err(d) => d,
        };
        let minimal = shrink(&case);
        panic!("{}", case_report(&minimal, &detail, case.no));
    }
    assert_eq!(checked, CASES, "every generated case ran the property");
}
