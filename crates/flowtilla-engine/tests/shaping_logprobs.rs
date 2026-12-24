use flowtilla_engine::generate::{ChannelEntry, LogprobAlt, LogprobEntry, LpChannel};
use flowtilla_engine::shaping::{logprob_entry, LogprobChannels, PState, ShapeTok};
use flowtilla_models::parse::{Event, EventKind};
use serde_json::Value;

struct Vocab {
    with_bytes: bool,
}

fn vocab_bytes(id: u32) -> &'static [u8] {
    match id {
        1 => b"Hi",
        2 => b" there",
        3 => b"\n\n",
        4 => "é".as_bytes(),
        5 => &[0xe2, 0x82],
        6 => &[0xac],
        7 => b"<think>",
        8 => b"</think>",
        9 => &[0xff],
        10 => "日本".as_bytes(),
        11 => b"",
        12 => b"\"q\"\\",
        _ => "\u{fffd}".as_bytes(),
    }
}

impl ShapeTok for Vocab {
    fn token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if self.with_bytes {
            Some(vocab_bytes(id).to_vec())
        } else {
            None
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(vocab_bytes(id));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn required<T>(value: Option<T>) -> T {
    match value {
        Some(value) => value,
        None => panic!("missing golden value"),
    }
}

fn ok<T, E: std::fmt::Debug>(value: Result<T, E>) -> T {
    match value {
        Ok(value) => value,
        Err(error) => panic!("golden error: {error:?}"),
    }
}

fn golden() -> Value {
    ok(serde_json::from_str(include_str!("data/logprobs/channels.json")))
}

fn expected_bytes(value: &Value) -> Vec<u8> {
    required(value.as_array())
        .iter()
        .map(|byte| ok(u8::try_from(required(byte.as_u64()))))
        .collect()
}

fn check_parts(expected: &Value, token: &str, logprob: f64, bytes: &[u8], context: &str) {
    assert_eq!(token, required(expected["token"].as_str()), "{context}");
    assert_eq!(
        logprob.to_bits(),
        required(expected["logprob"].as_f64()).to_bits(),
        "{context}"
    );
    assert_eq!(bytes, expected_bytes(&expected["bytes"]), "{context}");
}

fn check_alt(expected: &Value, actual: &LogprobAlt, context: &str) {
    check_parts(expected, &actual.token, actual.logprob, &actual.bytes, context);
}

fn check_entry(expected: &Value, actual: &LogprobEntry, context: &str) {
    check_parts(expected, &actual.token, actual.logprob, &actual.bytes, context);
    let expected_alts = required(expected["top_logprobs"].as_array());
    assert_eq!(actual.top_logprobs.len(), expected_alts.len(), "{context}");
    for (index, (expected, actual)) in expected_alts.iter().zip(actual.top_logprobs.iter()).enumerate() {
        check_alt(expected, actual, &format!("{context} top_logprobs[{index}]"));
    }
}

fn state0(state: &str) -> PState {
    match state {
        "reasoning" => PState::Reasoning,
        "content" => PState::Content,
        "literal_call" => PState::LiteralCall,
        "call" => PState::Call,
        "between" => PState::Between,
        "header" => PState::Header,
        _ => panic!("unknown state0 {state}"),
    }
}

fn state1(state: &str) -> PState {
    match state {
        "reasoning" => PState::Reasoning,
        "content" => PState::Content,
        "call" => PState::Call,
        "literal_call" => PState::LiteralCall,
        "between" => PState::Between,
        "header" => PState::Header,
        _ => panic!("unknown state1 {state}"),
    }
}

fn events(value: &Value) -> Vec<Event> {
    required(value.as_array())
        .iter()
        .map(|event| {
            let event = required(event.as_array());
            let kind = match required(event[0].as_str()) {
                "reasoning" => EventKind::Reasoning,
                "content" => EventKind::Content,
                "tool_start" => EventKind::ToolStart,
                "tool_call" => EventKind::ToolCall,
                "tool_args" => EventKind::ToolArgs,
                kind => panic!("unknown event kind {kind}"),
            };
            Event {
                kind,
                text: required(event[1].as_str()).to_owned(),
                call: None,
            }
        })
        .collect()
}

fn entry(text: &str) -> LogprobEntry {
    LogprobEntry {
        token: text.to_owned(),
        logprob: -0.5,
        bytes: text.as_bytes().to_vec(),
        top_logprobs: Vec::new(),
    }
}

fn expected_out(value: &Value) -> Vec<(String, String, Option<u32>)> {
    required(value.as_array())
        .iter()
        .map(|item| {
            let item = required(item.as_array());
            let index = if item[2].is_null() {
                None
            } else {
                Some(ok(u32::try_from(required(item[2].as_u64()))))
            };
            (
                required(item[0].as_str()).to_owned(),
                required(item[1].as_str()).to_owned(),
                index,
            )
        })
        .collect()
}

fn actual_out(out: &[ChannelEntry]) -> Vec<(String, String, Option<u32>)> {
    out.iter()
        .map(|item| {
            let (channel, index) = match item.channel {
                LpChannel::Reasoning => ("reasoning", None),
                LpChannel::Content => ("content", None),
                LpChannel::Tool(index) => ("tool", Some(index)),
            };
            (channel.to_owned(), item.entry.token.clone(), index)
        })
        .collect()
}

fn assert_out(actual: &[ChannelEntry], expected: &Value, trace: &str, step: usize) {
    assert_eq!(actual_out(actual), expected_out(expected), "trace {trace} step {step}");
}

#[test]
fn entries_match_python() {
    let golden = golden();
    let cases = required(golden["entries"].as_array());
    assert_eq!(cases.len(), 20);
    for (case_index, case) in cases.iter().enumerate() {
        let with_bytes = required(case["with_bytes"].as_bool());
        let id = ok(u32::try_from(required(case["id"].as_u64())));
        let lp = required(case["lp"].as_f64());
        let alts = required(case["alts"].as_array())
            .iter()
            .map(|alt| {
                let alt = required(alt.as_array());
                (required(alt[0].as_i64()), required(alt[1].as_f64()))
            })
            .collect::<Vec<_>>();
        let expected: Value = ok(serde_json::from_str(required(case["expected"].as_str())));
        let actual = logprob_entry(&Vocab { with_bytes }, id, lp, &alts);
        check_entry(&expected, &actual, &format!("entry case {case_index}"));
    }
}

#[test]
fn channels_match_python_traces() {
    let golden = golden();
    let traces = required(golden["traces"].as_array());
    assert_eq!(traces.len(), 173);
    for trace in traces {
        let name = required(trace["name"].as_str());
        let mut channels = LogprobChannels::new(required(trace["thinking"].as_bool()));
        let steps = required(trace["steps"].as_array());
        for (step_index, step) in steps.iter().enumerate() {
            let step_entry = step["entry"].as_str().map(entry);
            let step_events = events(&step["events"]);
            let actual = channels.token(
                step_entry,
                state0(required(step["state0"].as_str())),
                state1(required(step["state1"].as_str())),
                &step_events,
            );
            assert_out(&actual, &step["out"], name, step_index);
        }
        if required(trace["stop_hit"].as_bool()) {
            channels.clear_pending();
        }
        let finish_events = events(&trace["finish_events"]);
        let actual = channels.finish(&finish_events);
        assert_out(&actual, &trace["finish_out"], name, steps.len());
    }
}
