//! Helpers shared by the dialect output parsers: the streaming `feed` loop,
//! `hold_back` and the held-text / finished-call / reasoning-tail flushes.

use serde_json::{Map, Value};

use crate::parse::{Event, EventKind, ParserState, ToolCall};

/// The length of the longest suffix of `text` that is a proper prefix of one
/// of `tags` (basalt @ 0db0a4faa serve/frontend.py 1186-1199, `hold_back`):
/// what a streaming parser holds back until it knows whether a tag follows.
#[must_use]
pub(crate) fn hold_back(text: &str, tags: &[&str]) -> usize {
    if text.is_empty() || tags.is_empty() {
        return 0;
    }
    let mut best: Option<&str> = None;
    for tag in tags {
        for end in 1..tag.chars().count() {
            let Some((cut, _)) = tag.char_indices().nth(end) else {
                break;
            };
            let prefix = &tag[..cut];
            if text.ends_with(prefix) {
                let longer = best.is_none() || prefix.len() > best.map_or(0, str::len);
                if longer {
                    best = Some(prefix);
                }
            }
        }
    }
    best.map_or(0, str::len)
}

/// The `feed` loop (basalt @ 0db0a4faa serve/models/deepseek41.py 202-213;
/// museglimmer.py 155-166): run the state dispatch until it reports no state
/// changed. The caller appends the delta to its buffer first.
pub(crate) fn feed_loop<F>(mut dispatch: F) -> Vec<Event>
where
    F: FnMut(&mut Vec<Event>) -> bool,
{
    let mut out: Vec<Event> = Vec::new();
    loop {
        if !dispatch(&mut out) {
            return out;
        }
    }
}

/// The held text flushed at end of generation (basalt @ 0db0a4faa
/// serve/models/deepseek41.py 398-411; gemma4.py 590-603): reasoning while
/// reasoning, content otherwise, taken out of `buf`.
pub(crate) fn finish_held_text(buf: &mut String, state: ParserState, out: &mut Vec<Event>) {
    if buf.is_empty() {
        return;
    }
    let kind = if state == ParserState::Reasoning {
        EventKind::Reasoning
    } else {
        EventKind::Content
    };
    out.push(Event {
        kind,
        text: std::mem::take(buf),
        call: None,
    });
}

/// A cut-off call block's opener as content (basalt @ 0db0a4faa
/// serve/models/deepseek41.py 390-396; gemma4.py 582-588): the opener plus
/// the held buffer, as one content event.
#[must_use]
pub(crate) fn opener_text_event(opener: &str, buf: &str) -> Event {
    Event {
        kind: EventKind::Content,
        text: format!("{opener}{buf}"),
        call: None,
    }
}

/// Announce a finished call (basalt @ 0db0a4faa serve/models/deepseek41.py
/// 91-94; gemma4.py 211-214): take the pending call and push its `ToolCall`
/// event over the collected arguments. Returns whether a call was announced.
pub(crate) fn end_call_event(call: &mut Option<ToolCall>, args: &Map<String, Value>, out: &mut Vec<Event>) -> bool {
    let Some(call) = call.take() else {
        return false;
    };
    out.push(Event {
        kind: EventKind::ToolCall,
        text: String::new(),
        call: Some(ToolCall {
            name: call.name,
            arguments: Value::Object(args.clone()),
            id: call.id,
        }),
    });
    true
}

/// Flush the reasoning held back at a tag boundary (basalt @ 0db0a4faa
/// serve/models/deepseek41.py 513-524; gemma4.py 734-744): emit everything
/// but the longest suffix that may still start one of `tags`. Never changes
/// state, so always `false`.
pub(crate) fn emit_reasoning_tail(buf: &mut String, out: &mut Vec<Event>, tags: &[&str]) -> bool {
    let keep = hold_back(buf, tags);
    if buf.len() > keep {
        let cut = buf.len() - keep;
        out.push(Event {
            kind: EventKind::Reasoning,
            text: buf[..cut].to_string(),
            call: None,
        });
        *buf = buf[cut..].to_string();
    }
    false
}
