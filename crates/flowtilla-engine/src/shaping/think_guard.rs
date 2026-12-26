//! Ports the thinking-off grammar guard of `serve/service.py::Service.run`
//! (Basalt v0.10.0, lines 57-64): a reply may think only when the request does.
//! The golden replay fixtures come from `tools/think_off_guard_fixtures.py`.
//! `shaping::sink::config::request_shape` runs it for every shaped request.

use serde_json::{Map, Value};

/// The three facts the guard reads besides the request: Python's
/// `self.grammar_engine` and the dialect's `thinks_in_blocks` and
/// `grammar_bans_thinking`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkGuard {
    /// `Service.grammar_engine`: the engine takes the request's grammar key.
    pub grammar_engine: bool,
    /// `Dialect.thinks_in_blocks`: thinking is a block of the reply.
    pub thinks_in_blocks: bool,
    /// `Dialect.grammar_bans_thinking`: a request's own grammar is told when thinking is off.
    pub grammar_bans_thinking: bool,
}

/// The grammar the engine must get (`serve/service.py::Service.run` 57-64).
/// The input is unchanged when the guard does not fire; otherwise the spec gets
/// `think: false` (a JSON object spec), or the text spec
/// `{"kind":"text","calls":<has_tools>,"think":false}` when there is no spec or
/// one that is not an object. `has_tools` is Python's `bool(tools)`.
#[must_use]
pub fn think_off_grammar(grammar: Option<&str>, thinking: bool, has_tools: bool, guard: ThinkGuard) -> Option<String> {
    let spec: Option<Map<String, Value>> = grammar.and_then(|text| match serde_json::from_str::<Value>(text) {
        Ok(Value::Object(map)) => Some(map),
        _ => None,
    });
    let fires = !thinking
        && guard.grammar_engine
        && (guard.thinks_in_blocks || (guard.grammar_bans_thinking && spec.is_some()));
    if !fires {
        return grammar.map(str::to_string);
    }
    let mut map = spec.unwrap_or_else(|| {
        let mut text = Map::new();
        text.insert("kind".to_string(), Value::from("text"));
        text.insert("calls".to_string(), Value::Bool(has_tools));
        text
    });
    map.insert("think".to_string(), Value::Bool(false));
    Some(Value::Object(map).to_string())
}

#[cfg(test)]
mod tests {
    use super::{think_off_grammar, ThinkGuard};
    use serde_json::Value;

    /// Each golden row whose flags match `pick`, replayed: `think_off_grammar(grammar_in, ...)`
    /// must give `grammar_out` byte for byte. Returns how many rows it replayed.
    fn replay(pick: impl Fn(&Value) -> bool) -> usize {
        let Ok(doc) = serde_json::from_str::<Value>(include_str!("../../tests/data/think_off_guard/guard.json")) else {
            panic!("the think_off_guard golden parses");
        };
        let Some(rows) = doc.get("rows").and_then(Value::as_array) else {
            panic!("the think_off_guard golden has a rows array");
        };
        let mut count = 0;
        for row in rows {
            if !pick(row) {
                continue;
            }
            let Some(thinking) = row.get("thinking").and_then(Value::as_bool) else {
                panic!("row has a boolean thinking: {row}");
            };
            let Some(grammar_engine) = row.get("grammar_engine").and_then(Value::as_bool) else {
                panic!("row has a boolean grammar_engine: {row}");
            };
            let Some(thinks_in_blocks) = row.get("thinks_in_blocks").and_then(Value::as_bool) else {
                panic!("row has a boolean thinks_in_blocks: {row}");
            };
            let Some(grammar_bans_thinking) = row.get("grammar_bans_thinking").and_then(Value::as_bool) else {
                panic!("row has a boolean grammar_bans_thinking: {row}");
            };
            let Some(has_tools) = row.get("has_tools").and_then(Value::as_bool) else {
                panic!("row has a boolean has_tools: {row}");
            };
            let grammar_in = match row.get("grammar_in") {
                Some(Value::String(text)) => Some(text.as_str()),
                Some(Value::Null) => None,
                Some(other) => panic!("row grammar_in is null or a string: {other}"),
                None => panic!("row has grammar_in: {row}"),
            };
            let expected = match row.get("grammar_out") {
                Some(Value::String(text)) => Some(text.as_str()),
                Some(Value::Null) => None,
                Some(other) => panic!("row grammar_out is null or a string: {other}"),
                None => panic!("row has grammar_out: {row}"),
            };
            let actual = think_off_grammar(
                grammar_in,
                thinking,
                has_tools,
                ThinkGuard {
                    grammar_engine,
                    thinks_in_blocks,
                    grammar_bans_thinking,
                },
            );
            assert!(
                actual.as_deref() == expected,
                "golden row mismatch: {row}; expected {expected:?}, actual {actual:?}"
            );
            count += 1;
        }
        count
    }

    #[test]
    fn every_golden_row_replays() {
        assert_eq!(replay(|_| true), 480);
    }

    #[test]
    fn thinking_on_changes_nothing() {
        let count = replay(|row| {
            let selected = row["thinking"].as_bool() == Some(true);
            if selected {
                assert_eq!(row["grammar_out"], row["grammar_in"], "row: {row}");
            }
            selected
        });
        assert_eq!(count, 240);
    }

    #[test]
    fn no_grammar_engine_changes_nothing() {
        let count = replay(|row| {
            let selected = row["thinking"].as_bool() == Some(false) && row["grammar_engine"].as_bool() == Some(false);
            if selected {
                assert_eq!(row["grammar_out"], row["grammar_in"], "row: {row}");
            }
            selected
        });
        assert_eq!(count, 120);
    }

    #[test]
    fn thinks_in_blocks_without_a_dict_spec_gets_the_text_spec() {
        let count = replay(|row| {
            let selected = row["thinking"].as_bool() == Some(false)
                && row["grammar_engine"].as_bool() == Some(true)
                && row["thinks_in_blocks"].as_bool() == Some(true)
                && matches!(
                    row["sampling"].as_str(),
                    Some("sampling_none" | "no_grammar" | "grammar_null" | "string" | "list")
                );
            if selected {
                let expected = if row["has_tools"].as_bool() == Some(true) {
                    r#"{"kind":"text","calls":true,"think":false}"#
                } else {
                    r#"{"kind":"text","calls":false,"think":false}"#
                };
                assert_eq!(row["grammar_out"].as_str(), Some(expected), "row: {row}");
            }
            selected
        });
        assert_eq!(count, 30);
    }

    #[test]
    fn thinks_in_blocks_with_a_dict_spec_adds_think_false() {
        let count = replay(|row| {
            let selected = row["thinking"].as_bool() == Some(false)
                && row["grammar_engine"].as_bool() == Some(true)
                && row["thinks_in_blocks"].as_bool() == Some(true)
                && row["sampling"]
                    .as_str()
                    .is_some_and(|sampling| sampling.starts_with("dict_"));
            if selected {
                let Some(output) = row["grammar_out"].as_str() else {
                    panic!("row grammar_out is a string: {row}");
                };
                // `dict(spec, think=False)`: `think` lands last, or keeps the place an existing `think` key had.
                assert!(output.contains(r#""think":false"#), "row: {row}");
                assert_ne!(row["grammar_out"], row["grammar_in"], "row: {row}");
            }
            selected
        });
        assert_eq!(count, 30);
    }

    #[test]
    fn grammar_bans_thinking_tells_only_a_dict_spec() {
        let count = replay(|row| {
            let selected = row["thinking"].as_bool() == Some(false)
                && row["grammar_engine"].as_bool() == Some(true)
                && row["thinks_in_blocks"].as_bool() == Some(false)
                && row["grammar_bans_thinking"].as_bool() == Some(true);
            if selected {
                if row["sampling"]
                    .as_str()
                    .is_some_and(|sampling| sampling.starts_with("dict_"))
                {
                    assert_ne!(row["grammar_out"], row["grammar_in"], "row: {row}");
                } else {
                    assert_eq!(row["grammar_out"], row["grammar_in"], "row: {row}");
                }
            }
            selected
        });
        assert_eq!(count, 30);
    }

    #[test]
    fn no_dialect_flag_changes_nothing() {
        let count = replay(|row| {
            let selected = row["thinking"].as_bool() == Some(false)
                && row["grammar_engine"].as_bool() == Some(true)
                && row["thinks_in_blocks"].as_bool() == Some(false)
                && row["grammar_bans_thinking"].as_bool() == Some(false);
            if selected {
                assert_eq!(row["grammar_out"], row["grammar_in"], "row: {row}");
            }
            selected
        });
        assert_eq!(count, 30);
    }

    #[test]
    fn an_existing_think_key_keeps_its_place() {
        let count = replay(|row| {
            let selected = row["thinking"].as_bool() == Some(false)
                && row["grammar_engine"].as_bool() == Some(true)
                && row["thinks_in_blocks"].as_bool() == Some(true)
                && row["grammar_bans_thinking"].as_bool() == Some(false)
                && row["tools"].as_str() == Some("none")
                && row["sampling"].as_str() == Some("dict_think_true");
            if selected {
                assert_eq!(
                    row["grammar_out"].as_str(),
                    Some(r#"{"kind":"json_object","think":false,"x":1}"#),
                    "row: {row}"
                );
            }
            selected
        });
        assert_eq!(count, 1);
    }
}
