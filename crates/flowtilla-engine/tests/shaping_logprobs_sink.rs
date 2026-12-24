#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/dialects.rs"]
mod dialects;
#[path = "data/shaping_la7/shaper_dialect.rs"]
mod shaper_dialect;
#[path = "data/shaping_le1/sink_units.rs"]
mod sink_units;

use flowtilla_engine::basalt::wire::Logprobs;
use flowtilla_engine::generate::{ChannelEntry, Delta, FinishReason, LpChannel};
use serde_json::Value;

use sink_units::{
    base_req, budgetless_think_req, drive, end_tok, facts, ids, leaked_tok, model, sink_for, texts, thinking_req, tools,
};

fn check_entry(actual: &ChannelEntry, expected: &Value, case: &str, item: usize) {
    let expected_json: Value = serde_json::from_str(expected["entry"].as_str().unwrap()).unwrap();
    let actual_token = serde_json::to_value(&actual.entry.token).unwrap();
    let actual_bytes = serde_json::to_value(&actual.entry.bytes).unwrap();
    for (field, actual) in [("token", actual_token), ("bytes", actual_bytes)] {
        assert_eq!(
            actual, expected_json[field],
            "case {case} item {item}: {field} mismatch"
        );
    }
    let actual_lp = actual.entry.logprob.to_bits();
    let expected_lp = expected_json["logprob"].as_f64().unwrap().to_bits();
    assert_eq!(actual_lp, expected_lp, "case {case} item {item}: logprob mismatch");
    let actual_top = &actual.entry.top_logprobs;
    let expected_top = expected_json["top_logprobs"].as_array().unwrap();
    assert_eq!(
        actual_top.len(),
        expected_top.len(),
        "case {case} item {item}: top_logprobs length mismatch"
    );
    for (top_index, (actual, expected)) in actual_top.iter().zip(expected_top).enumerate() {
        let actual_token = serde_json::to_value(&actual.token).unwrap();
        let actual_bytes = serde_json::to_value(&actual.bytes).unwrap();
        for (field, actual) in [("token", actual_token), ("bytes", actual_bytes)] {
            assert_eq!(
                actual, expected[field],
                "case {case} item {item} top_logprobs[{top_index}]: {field} mismatch"
            );
        }
        let actual_lp = actual.logprob.to_bits();
        let expected_lp = expected["logprob"].as_f64().unwrap().to_bits();
        assert_eq!(
            actual_lp, expected_lp,
            "case {case} item {item} top_logprobs[{top_index}]: logprob mismatch"
        );
    }
}

fn check_lp_item(actual: &ChannelEntry, expected: &Value, case: &str, item: usize) {
    let (channel, index) = match actual.channel {
        LpChannel::Reasoning => ("reasoning", None),
        LpChannel::Content => ("content", None),
        LpChannel::Tool(tool) => ("tool", Some(tool)),
    };
    let expected_channel = expected["channel"].as_str().unwrap();
    assert_eq!(channel, expected_channel, "case {case} item {item}: channel mismatch");
    let expected_index = expected["index"].as_u64().map(|index| u32::try_from(index).unwrap());
    assert_eq!(index, expected_index, "case {case} item {item}: tool index mismatch");
    check_entry(actual, expected, case, item);
}

fn check_pushed_tokens(delta: &Delta) {
    for entry in &delta.lp {
        let token = entry.entry.token.as_str();
        assert!(
            ["<", "t", "h", "i", "n"].contains(&token),
            "unexpected entry token {token:?}"
        );
    }
}

#[test]
fn sink_entries_match_python_service() {
    let golden: Value = serde_json::from_str(include_str!("data/logprobs/service.json")).unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 9);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let mut req = if case["thinking"].as_bool().unwrap() {
            thinking_req()
        } else {
            base_req()
        };
        req.max_new = u32::try_from(case["max_new"].as_u64().unwrap()).unwrap();
        req.stop = case["sampling"]["stop"]
            .as_array()
            .map(|stops| stops.iter().map(|stop| stop.as_str().unwrap().to_string()).collect())
            .unwrap_or_default();
        let top = case["top"].as_u64().map(|top| u32::try_from(top).unwrap());
        req.logprobs = top.map(|top| u8::try_from(top).unwrap());
        req.stream_tools = case["stream_tools"].as_bool().unwrap();
        if case["tools"].as_bool().unwrap() {
            req.tools = tools();
        }
        let tok = leaked_tok();
        let model = model(tok);
        let mut sink = sink_for(&model, &req, facts());
        let plain = case["plain"].as_array().unwrap();
        let mut deltas = Vec::new();
        for (k, id) in case["ids"]
            .as_array()
            .unwrap()
            .iter()
            .take(usize::try_from(req.max_new).unwrap())
            .enumerate()
        {
            let id = u32::try_from(id.as_u64().unwrap()).unwrap();
            let plain_index = u64::try_from(k).unwrap();
            let is_plain = plain.iter().any(|plain| plain.as_u64() == Some(plain_index));
            let line_id = if is_plain { id + 1 } else { id };
            let line = top.map(|top| Logprobs {
                id: i64::from(line_id),
                lp: -0.25,
                alts: (0..top)
                    .map(|j| (i64::from((id + j) % 256), -0.25 - 2.0 * f64::from(j)))
                    .collect(),
            });
            deltas.push(sink.push(id, line));
            if sink.wants_stop() {
                break;
            }
        }
        let finish = if case["done"]["finish"].as_str().unwrap() == "length" {
            FinishReason::Length
        } else {
            FinishReason::Stop
        };
        deltas.push(sink.finish(finish).delta);

        let golden_items = case["items"].as_array().unwrap();
        let expected_lp: Vec<(usize, &Value)> = golden_items
            .iter()
            .enumerate()
            .filter(|(_, item)| item["kind"].as_str() == Some("logprobs"))
            .collect();
        let actual_lp: Vec<&ChannelEntry> = deltas.iter().flat_map(|delta| delta.lp.iter()).collect();
        assert_eq!(
            actual_lp.len(),
            expected_lp.len(),
            "case {name} item {}: logprobs count mismatch: actual {} expected {}",
            actual_lp.len().min(expected_lp.len()),
            actual_lp.len(),
            expected_lp.len()
        );
        for (lp_index, (item_index, expected)) in expected_lp.iter().enumerate() {
            check_lp_item(actual_lp[lp_index], expected, name, *item_index);
        }

        let (content, reasoning) = texts(&deltas);
        let mut golden_content = String::new();
        let mut golden_reasoning = String::new();
        for item in golden_items {
            if item["kind"].as_str() != Some("event") {
                continue;
            }
            match item["event"].as_str().unwrap() {
                "content" => golden_content.push_str(item["text"].as_str().unwrap()),
                "reasoning" => golden_reasoning.push_str(item["text"].as_str().unwrap()),
                _ => {}
            }
        }
        assert_eq!(content, golden_content, "case {name}: content mismatch");
        assert_eq!(reasoning, golden_reasoning, "case {name}: reasoning mismatch");
    }
}

#[test]
fn no_entries_when_not_asked() {
    let tok = leaked_tok();
    let model = model(tok);
    let mut req = base_req();
    req.logprobs = None;
    let mut sink = sink_for(&model, &req, facts());
    let mut control = sink_for(&model, &req, facts());
    for delta in drive(control.as_mut(), tok, "ok, done.") {
        assert_eq!(delta.lp.len(), 0);
    }
    let mut pushed = ids(tok, "ok, done.");
    pushed.push(end_tok(tok));
    for id in pushed {
        let line = Logprobs {
            id: i64::from(id),
            lp: -0.25,
            alts: Vec::new(),
        };
        assert_eq!(sink.push(id, Some(line)).lp.len(), 0);
    }
    assert_eq!(sink.finish(FinishReason::Stop).delta.lp.len(), 0);
}

#[test]
fn server_written_close_has_no_entries() {
    let tok = leaked_tok();
    let model = model(tok);
    let mut req = budgetless_think_req();
    req.reasoning.budget_tokens = Some(4);
    req.logprobs = Some(0);
    let mut sink = sink_for(&model, &req, facts());
    for id in ids(tok, "<thin") {
        let line = Logprobs {
            id: i64::from(id),
            lp: -0.25,
            alts: Vec::new(),
        };
        let delta = sink.push(id, Some(line));
        check_pushed_tokens(&delta);
    }
    let end = sink.finish(FinishReason::Length);
    assert!(end.delta.reasoning.contains("I have thought about this long enough"));
    check_pushed_tokens(&end.delta);
}
