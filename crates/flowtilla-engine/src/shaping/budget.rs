//! The pure half of the answer room and the thinking budget (`serve/service.py`,
//! `BASALT` 0db0a4faa): the reserve a thinking reply keeps for its answer
//! (`answer_reserve`, S380-388), whether the cap also holds the wrap-up
//! (`wrap_up_fits`, S395-398), the thinking limit the two leave
//! (`answer_budget`, S400-423) and the request's thinking-budget fields
//! (`reasoning_budget`, S345-366) - with the constants S65-67 and the `explicit`
//! test of S408-411.
//!
//! The wrap-up's token cost (`wrap_up_cost`, S390-393) needs the tokenizer and
//! arrives with `tok.rs`, so every cost here is a parameter; the `print` of
//! S418-419 is not ported.

use std::cmp::{max, min};

use serde_json::{Map, Value};

use flowtilla_models::pyfmt;

/// S65: automatic answer room - a cap below this is too small to split into
/// thinking plus answer, and is left as it is.
pub const ANSWER_ROOM_MIN_CAP: i64 = 32;

/// S66: the floor of auto's answer reserve (`max(512, cap // 4)`, S385).
pub const ANSWER_RESERVE_MIN: i64 = 512;

/// S67: tokens a budget wrap that stops the engine softly may keep past the
/// budget. Read by the shaper's soft stop, not by these functions.
pub const WRAP_SOFT_MAX: i64 = 32;

/// The `answer_room` setting: Python's `"auto"` or an `int` (0: none).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerRoom {
    /// thinking leaves the answer `max(512, cap // 4)` tokens, at most half the
    /// cap (S382-385)
    Auto,
    /// a fixed reserve: `min(n, cap - 1)` when `n > 0` (S386-387), else none
    /// (S388)
    Fixed(i64),
}

/// A request's thinking-budget fields as `answer_budget` reads them
/// (`serve/service.py` S400-423).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestBudget {
    /// the value of `reasoning_budget` with `use_default = False` (S345-366):
    /// an absent field, JSON null and 0 or less are all none
    pub value: Option<i64>,
    /// S408-411: the request named a budget at all - any of the four fields
    /// present and not null
    pub explicit: bool,
}

impl RequestBudget {
    /// The [`ReasoningSpec`](crate::generate::ReasoningSpec) budget as
    /// `answer_budget` reads it (S400-423): the request budget and the `budget`
    /// argument. The spec's convention (`None` no field and no default,
    /// `Some(0)` the explicit opt-out, `Some(n)` n >= 1 a real budget) maps to
    /// Python's explicit-and-None opt-out of S412-413:
    /// - `None` → not explicit, value None; budget None;
    /// - `Some(0)` → explicit, value None, so `answer_budget` returns the
    ///   budget unchanged; budget None;
    /// - `Some(n)` → explicit, value Some(n); budget Some(n).
    #[must_use]
    pub fn from_spec(budget_tokens: Option<u32>) -> (Self, Option<i64>) {
        match budget_tokens {
            None => (
                Self {
                    value: None,
                    explicit: false,
                },
                None,
            ),
            Some(0) => (
                Self {
                    value: None,
                    explicit: true,
                },
                None,
            ),
            Some(n) => (
                Self {
                    value: Some(i64::from(n)),
                    explicit: true,
                },
                Some(i64::from(n)),
            ),
        }
    }
}

/// S380-388: the tokens of a thinking reply's cap `max_new` kept for its answer
/// (0: none). Python's `//` floors; `div_euclid` follows it where `/` truncates
/// (reachable only for a negative cap, the branch at S383 takes it first).
#[must_use]
pub fn answer_reserve(room: AnswerRoom, max_new: i64) -> i64 {
    match room {
        AnswerRoom::Auto => {
            if max_new < ANSWER_ROOM_MIN_CAP {
                return 0;
            }
            min(max(ANSWER_RESERVE_MIN, max_new.div_euclid(4)), max_new.div_euclid(2))
        }
        AnswerRoom::Fixed(n) if n > 0 => min(n, max_new - 1), // thinking keeps at least one token (S387)
        AnswerRoom::Fixed(_) => 0,
    }
}

/// S395-398: whether a cap `max_new` holds the wrap-up past its answer's
/// reserve; a smaller cap closes the thinking with the bare close. The cost is
/// `wrap_up_cost` (S390-393), a parameter until `tok.rs` can compute it.
#[must_use]
pub fn wrap_up_fits(room: AnswerRoom, max_new: i64, wrap_up_cost: i64) -> bool {
    max_new - answer_reserve(room, max_new) - wrap_up_cost >= 1
}

/// S400-423: the thinking limit that leaves the answer its room; an explicit
/// non-positive request budget opts out (S412-413). The wrap-up written at the
/// limit is the thinking's: it comes out of the thinking's share (S415-416),
/// so the answer keeps its whole reserve. `budget` is the caller's thinking
/// limit, None for no limit (S417-421).
#[must_use]
pub fn answer_budget(
    room: AnswerRoom,
    max_new: i64,
    wrap_up_cost: i64,
    req: &RequestBudget,
    budget: Option<i64>,
) -> Option<i64> {
    let reserve = answer_reserve(room, max_new);
    if reserve == 0 {
        return budget;
    }
    if req.explicit && req.value.is_none() {
        return budget;
    }
    let mut space = max_new - reserve;
    if wrap_up_fits(room, max_new, wrap_up_cost) {
        space -= wrap_up_cost;
    }
    Some(budget.map_or(space, |b| min(b, space)))
}

/// S345-373 with `use_default = False`: the request's first budget field, plus
/// the `explicit` test of S408-411.
///
/// # Errors
/// Names the Python `ValueError` of S364-365 when a found field is not a whole
/// number: a bool, a float with a fraction, or a non-number.
pub fn request_budget(req: &Map<String, Value>) -> Result<RequestBudget, String> {
    let value = match budget_field(req) {
        Some(found) => whole_number(found)?,
        None => None,
    };
    Ok(RequestBudget {
        value,
        explicit: is_explicit(req),
    })
}

/// S345-373 with `use_default = True`: the same, and the server's default
/// (S358-359) when the request names no field. A default of 0 or less is none.
///
/// # Errors
/// As [`request_budget`].
pub fn reasoning_budget(req: &Map<String, Value>, default: Option<i64>) -> Result<Option<i64>, String> {
    match budget_field(req) {
        Some(found) => whole_number(found),
        None => Ok(default.filter(|d| *d > 0)),
    }
}

/// A JSON null is Python's `None` (S350-357): absent.
fn present(value: Option<&Value>) -> Option<&Value> {
    value.filter(|v| !v.is_null())
}

/// S350-357: the request's first budget field, in Python's order -
/// `reasoning_budget_tokens`, then `thinking_budget_tokens`, then llama.cpp's
/// `reasoning_budget`, then Anthropic's `thinking.budget_tokens` when `thinking`
/// is an object.
fn budget_field(req: &Map<String, Value>) -> Option<&Value> {
    present(req.get("reasoning_budget_tokens"))
        .or_else(|| present(req.get("thinking_budget_tokens")))
        .or_else(|| present(req.get("reasoning_budget")))
        .or_else(|| {
            req.get("thinking")
                .and_then(|thinking| thinking.as_object())
                .and_then(|thinking| present(thinking.get("budget_tokens")))
        })
}

/// S408-411: whether the request named a budget at all: any of the four fields
/// present and not null. A field of a bad type counts as named - the Python
/// refuses it in the field parse before reaching here.
fn is_explicit(req: &Map<String, Value>) -> bool {
    ["reasoning_budget_tokens", "thinking_budget_tokens", "reasoning_budget"]
        .iter()
        .any(|key| present(req.get(*key)).is_some())
        || req
            .get("thinking")
            .and_then(|thinking| thinking.as_object())
            .is_some_and(|thinking| present(thinking.get("budget_tokens")).is_some())
}

/// S362-366 for one found field: a float with an integer value becomes an int,
/// and 0 or less is none.
///
/// # Errors
/// The message of S364-365 for a bool, a float with a fraction, or a
/// non-number.
fn whole_number(value: &Value) -> Result<Option<i64>, String> {
    let whole = match value {
        Value::Number(number) => {
            if let Some(int) = number.as_i64() {
                int
            } else {
                let Some(float) = number.as_f64() else {
                    return Err(expected_whole(&py_repr(value)));
                };
                if !float.is_finite() || float.fract() != 0.0 {
                    return Err(expected_whole(&py_repr(value)));
                }
                // Python's int(float) is unbounded; the digits of a whole that
                // no i64 holds saturate instead - a known difference no answer
                // room can tell apart, both are above any cap.
                format!("{:.0}", float.trunc())
                    .parse()
                    .unwrap_or(if float > 0.0 { i64::MAX } else { i64::MIN })
            }
        }
        Value::Null | Value::Bool(_) | Value::String(_) | Value::Array(_) | Value::Object(_) => {
            return Err(expected_whole(&py_repr(value)));
        }
    };
    Ok(if whole > 0 { Some(whole) } else { None })
}

/// The text of Python's `raise ValueError` at S364-365.
fn expected_whole(repr: &str) -> String {
    format!("reasoning_budget_tokens: expected a whole number (0 = none), not {repr}")
}

/// Python's `repr` of a decoded JSON value, for the message of S364-365:
/// `True`/`False` and `None`, floats through [`pyfmt::repr`], strings through
/// [`pyfmt::py_repr_str`], lists and objects the closest Python spelling
/// (`[1, 'x']`, `{'a': 1}`). Known differences from Python: an object prints
/// `serde_json`'s key order (its map is sorted, a Python dict keeps insertion),
/// and a `u64` past `i64::MAX` prints its digits where Python would print the
/// same int the JSON carried.
fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(flag) => if *flag { "True" } else { "False" }.to_string(),
        Value::Number(number) => {
            if number.is_f64() {
                pyfmt::repr(number.as_f64().unwrap_or(f64::NAN))
            } else {
                number.to_string()
            }
        }
        Value::String(text) => pyfmt::py_repr_str(text),
        Value::Array(items) => {
            let parts: Vec<String> = items.iter().map(py_repr).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(map) => {
            let parts: Vec<String> = map
                .iter()
                .map(|(key, value)| format!("{}: {}", pyfmt::py_repr_str(key), py_repr(value)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// `svc.wrap_up_cost()` of the qwen service on the byte tokenizer
    /// (S390-393), taken from the Python reference: the cost the ported
    /// `test_reasoning_effort.py` tables were built with.
    const W: i64 = 75;

    fn map(req: &Value) -> &Map<String, Value> {
        let Value::Object(map) = req else {
            panic!("a request is a JSON object");
        };
        map
    }

    fn parsed(req: &Value) -> RequestBudget {
        match request_budget(map(req)) {
            Ok(budget) => budget,
            Err(message) => panic!("refused: {message}"),
        }
    }

    fn refused(tail: &str) -> String {
        format!("reasoning_budget_tokens: expected a whole number (0 = none), not {tail}")
    }

    /// The expected field parse as `request_budget` returns it.
    type Parsed = Result<RequestBudget, String>;

    /// An expected answer-budget grid: blocks are the (cap, cost), rows the
    /// request (absent, explicit 0, explicit 300), columns the budget
    /// (None, 10, 100000).
    type Grid = [((i64, i64), [[Option<i64>; 3]; 3])];

    // The expected values below come from the Python reference run of this
    // brief: a real `Service` (the qwen_service() of
    // BASALT/serve/tests/test_reasoning_effort.py), its reasoning_budget with
    // and without use_default (S345-366) and its explicit expression
    // (S408-411). The reference server default was 100.

    #[test]
    fn request_budget_fields() {
        // each field alone, two fields at once (the order wins), the refused
        // types with Python's exact messages, null and a non-object thinking
        let ok = |value: Option<i64>, explicit: bool| Ok(RequestBudget { value, explicit });
        let cases: &[(&str, Value, Parsed)] = &[
            ("none", json!({}), ok(None, false)),
            ("rbt", json!({"reasoning_budget_tokens": 300}), ok(Some(300), true)),
            ("tbt", json!({"thinking_budget_tokens": 300}), ok(Some(300), true)),
            ("rb", json!({"reasoning_budget": 300}), ok(Some(300), true)),
            ("thinking", json!({"thinking": {"budget_tokens": 7}}), ok(Some(7), true)),
            (
                "rbt beats tbt",
                json!({"reasoning_budget_tokens": 300, "thinking_budget_tokens": 700}),
                ok(Some(300), true),
            ),
            (
                "tbt beats rb",
                json!({"thinking_budget_tokens": 300, "reasoning_budget": 500}),
                ok(Some(300), true),
            ),
            (
                "rb beats thinking",
                json!({"reasoning_budget": 500, "thinking": {"budget_tokens": 900}}),
                ok(Some(500), true),
            ),
            ("zero", json!({"reasoning_budget_tokens": 0}), ok(None, true)),
            ("negative", json!({"reasoning_budget": -1}), ok(None, true)),
            (
                "whole float",
                json!({"reasoning_budget_tokens": 5.0}),
                ok(Some(5), true),
            ),
            (
                "null is absent",
                json!({"reasoning_budget_tokens": null}),
                ok(None, false),
            ),
            ("thinking a string", json!({"thinking": "x"}), ok(None, false)),
            (
                "half float",
                json!({"reasoning_budget_tokens": 5.5}),
                Err(refused("5.5")),
            ),
            ("true", json!({"reasoning_budget_tokens": true}), Err(refused("True"))),
            (
                "false",
                json!({"reasoning_budget_tokens": false}),
                Err(refused("False")),
            ),
            ("string", json!({"reasoning_budget_tokens": "5"}), Err(refused("'5'"))),
            (
                "list",
                json!({"reasoning_budget_tokens": [1, "x"]}),
                Err(refused("[1, 'x']")),
            ),
            (
                "object",
                json!({"reasoning_budget": {"a": 1}}),
                Err(refused("{'a': 1}")),
            ),
            (
                "bad thinking budget",
                json!({"thinking": {"budget_tokens": "x"}}),
                Err(refused("'x'")),
            ),
        ];
        for (name, req, want) in cases {
            assert_eq!(request_budget(map(req)), *want, "{name}: {req}");
        }
    }

    #[test]
    fn reasoning_budget_with_default() {
        // S358-359: the server default reaches only a request that names no
        // field; a named 0 or -1 stays none even with a default (S366)
        for (req, want) in [
            (json!({}), Some(100)),
            (json!({"reasoning_budget_tokens": null}), Some(100)),
            (json!({"thinking": "x"}), Some(100)),
            (json!({"reasoning_budget_tokens": 300}), Some(300)),
            (json!({"reasoning_budget_tokens": 0}), None),
            (json!({"reasoning_budget": -1}), None),
            (json!({"thinking": {"budget_tokens": 7}}), Some(7)),
        ] {
            assert_eq!(reasoning_budget(map(&req), Some(100)), Ok(want), "{req}");
        }
        assert_eq!(reasoning_budget(map(&json!({})), None), Ok(None));
        assert_eq!(reasoning_budget(map(&json!({})), Some(0)), Ok(None));
        let Err(message) = reasoning_budget(map(&json!({"reasoning_budget_tokens": "5"})), Some(100)) else {
            panic!("a string budget is refused with the default set, too");
        };
        assert_eq!(message, refused("'5'"));
    }

    #[test]
    fn from_spec_maps_the_reasoning_spec_budget() {
        // The LA7 spec convention into answer_budget's two arguments: None is
        // the absent field, Some(0) the explicit opt-out (S412-413: explicit
        // and None returns the budget unchanged), Some(n) a real budget.
        let (req, budget) = RequestBudget::from_spec(None);
        assert_eq!((req.explicit, req.value, budget), (false, None, None));
        assert_eq!(
            answer_budget(AnswerRoom::Auto, 4096, W, &req, budget),
            Some(3072 - W),
            "no field: the auto room applies"
        );
        let (req, budget) = RequestBudget::from_spec(Some(0));
        assert_eq!((req.explicit, req.value, budget), (true, None, None));
        assert_eq!(
            answer_budget(AnswerRoom::Auto, 4096, W, &req, budget),
            None,
            "the opt-out leaves the budget unchanged"
        );
        assert_eq!(
            answer_budget(AnswerRoom::Auto, 4096, W, &req, Some(8192)),
            Some(8192),
            "the opt-out leaves any budget unchanged"
        );
        let (req, budget) = RequestBudget::from_spec(Some(10));
        assert_eq!((req.explicit, req.value, budget), (true, Some(10), Some(10)));
        assert_eq!(answer_budget(AnswerRoom::Auto, 4096, W, &req, budget), Some(10));
    }

    #[test]
    fn answer_reserve_auto() {
        // svc.answer_reserve(cap) with answer_room == "auto" (S380-385)
        for (cap, want) in [
            (0, 0),
            (1, 0),
            (31, 0),
            (32, 16),
            (33, 16),
            (64, 32),
            (100, 50),
            (1000, 500),
            (2047, 512),
            (2048, 512),
            (4096, 1024),
            (10000, 2500),
        ] {
            assert_eq!(answer_reserve(AnswerRoom::Auto, cap), want, "cap {cap}");
        }
    }

    #[test]
    fn answer_reserve_fixed() {
        // svc.answer_reserve(cap) with answer_room = n (S386-388)
        for (n, cap, want) in [
            (0, 1, 0),
            (0, 2, 0),
            (0, 10, 0),
            (0, 600, 0),
            (0, 601, 0),
            (0, 5000, 0),
            (1, 1, 0),
            (1, 2, 1),
            (1, 10, 1),
            (1, 600, 1),
            (1, 601, 1),
            (1, 5000, 1),
            (5, 1, 0),
            (5, 2, 1),
            (5, 10, 5),
            (5, 600, 5),
            (5, 601, 5),
            (5, 5000, 5),
            (600, 1, 0),
            (600, 2, 1),
            (600, 10, 9),
            (600, 600, 599),
            (600, 601, 600),
            (600, 5000, 600),
        ] {
            assert_eq!(answer_reserve(AnswerRoom::Fixed(n), cap), want, "room {n} cap {cap}");
        }
    }

    fn check_grid(room: AnswerRoom, reqs: &[RequestBudget; 3], grid: &Grid) {
        for ((cap, cost), rows) in grid {
            for (req, want) in reqs.iter().zip(rows) {
                for (budget, want) in [None, Some(10), Some(100_000)].into_iter().zip(want) {
                    assert_eq!(
                        answer_budget(room, *cap, *cost, req, budget),
                        *want,
                        "cap {cap} cost {cost} req {req:?} budget {budget:?}"
                    );
                }
            }
        }
    }

    fn grid_requests() -> [RequestBudget; 3] {
        [
            parsed(&json!({})),
            parsed(&json!({"reasoning_budget_tokens": 0})),
            parsed(&json!({"reasoning_budget_tokens": 300})),
        ]
    }

    #[test]
    fn answer_budget_auto() {
        // svc.answer_budget(req, cap, budget) with answer_room = "auto" and a
        // monkeypatched svc.wrap_up_cost (S400-423): blocks are (cap, cost),
        // rows the request (absent, explicit 0, explicit 300), columns the
        // budget (None, 10, 100000).
        let (none, ten, big) = (None, Some(10), Some(100_000));
        let grid: &Grid = &[
            ((16, 0), [[none, ten, big], [none, ten, big], [none, ten, big]]),
            (
                (32, 0),
                [[Some(16), ten, Some(16)], [none, ten, big], [Some(16), ten, Some(16)]],
            ),
            (
                (1000, 0),
                [
                    [Some(500), ten, Some(500)],
                    [none, ten, big],
                    [Some(500), ten, Some(500)],
                ],
            ),
            (
                (4096, 0),
                [
                    [Some(3072), ten, Some(3072)],
                    [none, ten, big],
                    [Some(3072), ten, Some(3072)],
                ],
            ),
            ((16, 20), [[none, ten, big], [none, ten, big], [none, ten, big]]),
            (
                (32, 20),
                [[Some(16), ten, Some(16)], [none, ten, big], [Some(16), ten, Some(16)]],
            ),
            (
                (1000, 20),
                [
                    [Some(480), ten, Some(480)],
                    [none, ten, big],
                    [Some(480), ten, Some(480)],
                ],
            ),
            (
                (4096, 20),
                [
                    [Some(3052), ten, Some(3052)],
                    [none, ten, big],
                    [Some(3052), ten, Some(3052)],
                ],
            ),
        ];
        check_grid(AnswerRoom::Auto, &grid_requests(), grid);
    }

    #[test]
    fn answer_budget_fixed() {
        // the same grid with answer_room = 600
        let (none, ten, big) = (None, Some(10), Some(100_000));
        let grid: &Grid = &[
            (
                (16, 0),
                [
                    [Some(1), Some(1), Some(1)],
                    [none, ten, big],
                    [Some(1), Some(1), Some(1)],
                ],
            ),
            (
                (32, 0),
                [
                    [Some(1), Some(1), Some(1)],
                    [none, ten, big],
                    [Some(1), Some(1), Some(1)],
                ],
            ),
            (
                (1000, 0),
                [
                    [Some(400), ten, Some(400)],
                    [none, ten, big],
                    [Some(400), ten, Some(400)],
                ],
            ),
            (
                (4096, 0),
                [
                    [Some(3496), ten, Some(3496)],
                    [none, ten, big],
                    [Some(3496), ten, Some(3496)],
                ],
            ),
            (
                (16, 20),
                [
                    [Some(1), Some(1), Some(1)],
                    [none, ten, big],
                    [Some(1), Some(1), Some(1)],
                ],
            ),
            (
                (32, 20),
                [
                    [Some(1), Some(1), Some(1)],
                    [none, ten, big],
                    [Some(1), Some(1), Some(1)],
                ],
            ),
            (
                (1000, 20),
                [
                    [Some(380), ten, Some(380)],
                    [none, ten, big],
                    [Some(380), ten, Some(380)],
                ],
            ),
            (
                (4096, 20),
                [
                    [Some(3476), ten, Some(3476)],
                    [none, ten, big],
                    [Some(3476), ten, Some(3476)],
                ],
            ),
        ];
        check_grid(AnswerRoom::Fixed(600), &grid_requests(), grid);
    }

    #[test]
    fn ported_answer_room_auto_table() {
        // BASALT/serve/tests/test_reasoning_effort.py:128
        // test_answer_room_auto_table, with the real wrap-up cost W: the
        // formula from 1,024 up as ever, half the cap below it; a cap too
        // small to hold the wrap-up past the reserve keeps the whole rest.
        let absent = parsed(&json!({}));
        for (cap, budget, want) in [
            (700, Some(8192), Some(350 - W)),
            (700, None, Some(350 - W)),
            (400, None, Some(200 - W)),
            (200, None, Some(100 - W)),
            (1023, None, Some(512 - W)),
            (1024, None, Some(512 - W)),
            (1024, Some(8192), Some(512 - W)),
            (4096, None, Some(3072 - W)),
            (16384, None, Some(12_288 - W)),
            (131_072, None, Some(98_304 - W)),
            (700, Some(100), Some(100)),
            (32, None, Some(16)),
            (31, None, None),
            (31, Some(8192), Some(8192)),
            (1, None, None),
        ] {
            assert_eq!(
                answer_budget(AnswerRoom::Auto, cap, W, &absent, budget),
                want,
                "cap {cap} budget {budget:?}"
            );
        }
    }

    #[test]
    fn ported_fixed_reserve() {
        // BASALT/serve/tests/test_reasoning_effort.py:141
        // test_answer_room_fixed_reserve: not clamped to auto's value; 0
        // reserves nothing; N of the cap or more leaves one token.
        let absent = parsed(&json!({}));
        for (room, cap, want) in [
            (1024, 4096, Some(3072 - W)),
            (4096, 131_072, Some(126_976 - W)),
            (100, 131_072, Some(130_972 - W)),
            (8192, 16384, Some(8192 - W)),
            (1024, 700, Some(1)),
            (700, 700, Some(1)),
            (0, 4096, None),
            (0, 700, None),
            (1, 2, Some(1)),
        ] {
            assert_eq!(
                answer_budget(AnswerRoom::Fixed(room), cap, W, &absent, None),
                want,
                "room {room} cap {cap}"
            );
        }
        assert_eq!(
            answer_budget(AnswerRoom::Fixed(1024), 4096, W, &absent, Some(500)),
            Some(500),
            "a smaller budget stays"
        );
        assert_eq!(
            answer_budget(AnswerRoom::Fixed(1024), 4096, W, &absent, Some(9000)),
            Some(3072 - W)
        );
    }

    #[test]
    fn ported_explicit_request_opt_out() {
        // BASALT/serve/tests/test_reasoning_effort.py:155
        // test_answer_room_explicit_request_opt_out
        for req in [
            json!({"reasoning_budget_tokens": 0}),
            json!({"reasoning_budget": -1}),
            json!({"thinking": {"budget_tokens": 0}}),
        ] {
            let req = parsed(&req);
            for room in [AnswerRoom::Auto, AnswerRoom::Fixed(1024)] {
                for cap in [200, 700, 8192] {
                    assert_eq!(
                        answer_budget(room, cap, W, &req, None),
                        None,
                        "room {room:?} cap {cap} req {req:?}"
                    );
                }
            }
        }
    }
}
