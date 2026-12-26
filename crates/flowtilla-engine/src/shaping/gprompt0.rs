//! Ports the first-pass grammar offset of `serve/service.py::Service.run`
//! (Basalt v0.10.0, its `forced_now and has_grammar` block, Python's
//! `gprompt0`): a forced call with thinking off under a grammar tells the
//! engine where the prompt ends before the forced opening it already carries,
//! so the grammar starts after that opening. The golden replay fixtures come
//! from `tools/first_pass_gprompt_fixtures.py`.

use serde_json::Value;

/// Python's `forced_now and has_grammar`: `forced_now` is
/// `bool(force and not thinking)`, `has_grammar` is
/// `isinstance(sampling.get(GRAMMAR_KEY), dict)` over the grammar the
/// thinking-off guard leaves - a JSON object grammar only.
#[must_use]
pub(crate) fn forced_under_grammar(force: Option<&str>, thinking: bool, grammar: Option<&str>) -> bool {
    force.is_some_and(|f| !f.is_empty())
        && !thinking
        && grammar.is_some_and(|g| matches!(serde_json::from_str::<Value>(g), Ok(Value::Object(_))))
}

/// `gprompt0 = len(ids) - tail_n`, kept only when `0 < gprompt0 < len(ids)`.
/// `0` stands for Python's `None`, as in `ShapePrompt::grammar_at0`.
#[must_use]
pub(crate) fn first_pass_grammar_at(prompt_len: usize, tail_n: usize) -> i64 {
    let (Ok(len), Ok(tail)) = (i64::try_from(prompt_len), i64::try_from(tail_n)) else {
        return 0;
    };
    let at = len - tail;
    if 0 < at && at < len {
        at
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::{first_pass_grammar_at, forced_under_grammar};
    use crate::basalt::session::text_prompt::settle;
    use serde_json::Value;

    fn int(row: &Value, name: &str, field: &str) -> i64 {
        let Some(value) = row.get(field).and_then(Value::as_i64) else {
            panic!("row {name} has an integer {field}");
        };
        value
    }

    fn flag(row: &Value, name: &str, field: &str) -> bool {
        let Some(value) = row.get(field).and_then(Value::as_bool) else {
            panic!("row {name} has a boolean {field}");
        };
        value
    }

    fn text<'a>(row: &'a Value, name: &str, field: &str) -> &'a str {
        let Some(value) = row.get(field).and_then(Value::as_str) else {
            panic!("row {name} has a string {field}");
        };
        value
    }

    fn gprompt(row: &Value, name: &str) -> i64 {
        match row.get("gprompt") {
            Some(Value::Null) => 0,
            Some(Value::Number(number)) => {
                let Some(value) = number.as_i64() else {
                    panic!("row {name} gprompt is an integer");
                };
                value
            }
            Some(other) => panic!("row {name} gprompt is null or an integer: {other}"),
            None => panic!("row {name} has gprompt"),
        }
    }

    fn replay_text(row: &Value, name: &str, gate: bool, prompt_len: i64, tail_n: i64, expected_gprompt: i64) {
        let Ok(prompt_len_usize) = usize::try_from(prompt_len) else {
            panic!("row {name} prompt_len fits usize");
        };
        let Ok(tail_n_usize) = usize::try_from(tail_n) else {
            panic!("row {name} tail_n fits usize");
        };
        let with_tail = flag(row, name, "with_tail");
        let resolves = gate && with_tail;
        if resolves {
            let max_new = int(row, name, "max_new");
            let ctx = int(row, name, "ctx");
            let clip = flag(row, name, "clip");
            match settle(prompt_len, max_new, ctx, clip) {
                Ok(m) => {
                    let engine_prompt = text(row, name, "engine_prompt");
                    assert_eq!(engine_prompt, "ids", "row {name} resolves to ids");
                    let engine_prompt_len = int(row, name, "engine_prompt_len");
                    assert_eq!(
                        engine_prompt_len, prompt_len,
                        "row {name} expected prompt length {prompt_len}, actual {engine_prompt_len}"
                    );
                    let engine_max_new = int(row, name, "engine_max_new");
                    assert_eq!(
                        engine_max_new, m,
                        "row {name} expected max_new {m}, actual {engine_max_new}"
                    );
                    let actual = first_pass_grammar_at(prompt_len_usize, tail_n_usize);
                    assert_eq!(
                        actual, expected_gprompt,
                        "row {name} expected gprompt {expected_gprompt}, actual {actual}"
                    );
                }
                Err(r) => {
                    let error = text(row, name, "error");
                    assert_eq!(error, r.message, "row {name} refusal matches Python");
                    assert!(
                        matches!(row.get("engine_prompt"), Some(Value::Null)),
                        "row {name} keeps engine_prompt null on refusal"
                    );
                }
            }
        } else {
            let engine_prompt = text(row, name, "engine_prompt");
            assert_eq!(engine_prompt, "text", "row {name} stays text");
            assert!(
                matches!(row.get("gprompt"), Some(Value::Null)),
                "row {name} has a null gprompt"
            );
        }
    }

    /// Each golden row whose name matches `pick`, replayed through the pure
    /// port and `settle`; returns how many rows it replayed.
    fn replay(pick: impl Fn(&str) -> bool) -> usize {
        let Ok(doc) = serde_json::from_str::<Value>(include_str!("../../tests/data/first_pass_gprompt/gprompt0.json"))
        else {
            panic!("the first_pass_gprompt golden parses");
        };
        let Some(opening) = doc
            .get("header")
            .and_then(|header| header.get("opening"))
            .and_then(Value::as_str)
        else {
            panic!("the first_pass_gprompt golden has a string header opening");
        };
        let Some(rows) = doc.get("rows").and_then(Value::as_array) else {
            panic!("the first_pass_gprompt golden has a rows array");
        };
        let mut count = 0;
        for row in rows {
            let Some(name) = row.get("name").and_then(Value::as_str) else {
                panic!("row has a string name: {row}");
            };
            if !pick(name) {
                continue;
            }
            let kind = text(row, name, "kind");
            let thinking = flag(row, name, "thinking");
            let forced = flag(row, name, "forced");
            let force = if forced { Some(opening) } else { None };
            let grammar = match row.get("grammar").and_then(Value::as_str) {
                Some("dict") => Some(r#"{"kind":"json_object"}"#),
                Some("string") => Some("root ::= x"),
                Some("none") => None,
                Some(other) => panic!("row {name} has an unknown grammar kind: {other}"),
                None => panic!("row {name} has a string grammar"),
            };
            let gate = forced_under_grammar(force, thinking, grammar);
            let prompt_len = int(row, name, "prompt_len");
            let tail_n = int(row, name, "tail_n");
            let expected_gprompt = gprompt(row, name);
            match kind {
                "ids" => {
                    let Ok(prompt_len_usize) = usize::try_from(prompt_len) else {
                        panic!("row {name} prompt_len fits usize");
                    };
                    let Ok(tail_n_usize) = usize::try_from(tail_n) else {
                        panic!("row {name} tail_n fits usize");
                    };
                    let engine_prompt = text(row, name, "engine_prompt");
                    assert_eq!(engine_prompt, "ids", "row {name} keeps an ids prompt");
                    let actual = if gate {
                        first_pass_grammar_at(prompt_len_usize, tail_n_usize)
                    } else {
                        0
                    };
                    assert_eq!(
                        actual, expected_gprompt,
                        "row {name} expected gprompt {expected_gprompt}, actual {actual}"
                    );
                }
                "text" => replay_text(row, name, gate, prompt_len, tail_n, expected_gprompt),
                other => panic!("row {name} has an unknown kind: {other}"),
            }
            count += 1;
        }
        count
    }

    #[test]
    fn every_golden_row_replays() {
        assert_eq!(replay(|_| true), 14);
    }

    #[test]
    fn an_offset_inside_the_prompt_is_sent() {
        assert_eq!(
            replay(|name| matches!(name, "ids_in_range" | "text_tail_in_range" | "text_tail_clip")),
            3
        );
    }

    #[test]
    fn an_offset_outside_the_prompt_is_dropped() {
        assert_eq!(
            replay(|name| matches!(
                name,
                "ids_only_opening" | "ids_shorter_than_opening" | "text_tail_only_opening"
            )),
            3
        );
    }

    #[test]
    fn no_object_grammar_sends_no_offset() {
        assert_eq!(
            replay(|name| matches!(name, "ids_no_grammar" | "ids_grammar_string" | "text_tail_no_grammar")),
            3
        );
    }

    #[test]
    fn no_forced_call_now_sends_no_offset() {
        assert_eq!(replay(|name| matches!(name, "ids_not_forced" | "ids_thinking_on")), 2);
    }

    #[test]
    fn a_text_prompt_without_the_opening_stays_text() {
        assert_eq!(replay(|name| name == "text_no_tail"), 1);
    }

    #[test]
    fn a_resolved_prompt_that_does_not_fit_is_refused_as_python() {
        assert_eq!(
            replay(|name| matches!(name, "text_tail_overflow" | "text_tail_room_error")),
            2
        );
    }
}
