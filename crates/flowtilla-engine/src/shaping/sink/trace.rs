use std::collections::VecDeque;

use crate::generate::Delta;
use crate::shaping::close::ShapeEncode;
use crate::shaping::detok::ShapeTok;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Delivered {
    pub(crate) reasoning_chars: usize,
    pub(crate) content_chars: usize,
    pub(crate) tool_events: usize,
}

impl Delivered {
    pub(crate) fn add(&mut self, delta: &Delta) {
        self.reasoning_chars += delta.reasoning.chars().count();
        self.content_chars += delta.content.chars().count();
        self.tool_events += delta.tool_calls.len();
    }
}

#[derive(Debug)]
pub(crate) struct TraceFacts {
    pub(crate) n: i64,
    pub(crate) thinking_n: i64,
    pub(crate) delivered: Delivered,
    pub(crate) passes: u32,
    pub(crate) closed_early: bool,
    pub(crate) parser_state: String,
    pub(crate) parser_buf_chars: usize,
    pub(crate) detok_pending: bool,
}

#[derive(Debug)]
pub(crate) struct EmptyReplyTrace {
    pub(crate) facts: TraceFacts,
    pub(crate) controls: Vec<(usize, String)>,
}

impl EmptyReplyTrace {
    pub(crate) fn log(self) {
        let Self { facts, controls } = self;
        let controls = controls
            .iter()
            .map(|(offset, text)| format!("({offset},{text:?})"))
            .collect::<Vec<_>>()
            .join(",");
        let controls = format!("[{controls}]");
        tracing::info!(
            target: "flowtilla::empty_reply",
            n = facts.n,
            thinking_n = facts.thinking_n,
            reasoning_chars = facts.delivered.reasoning_chars,
            content_chars = facts.delivered.content_chars,
            tool_events = facts.delivered.tool_events,
            passes = facts.passes,
            closed_early = facts.closed_early,
            parser_state = %facts.parser_state,
            parser_buf_chars = facts.parser_buf_chars,
            detok_pending = facts.detok_pending,
            controls = %controls,
            "shaped reply ended with no content and no tool call"
        );
    }
}

pub(crate) fn remember_push(recent: &mut VecDeque<u32>, id: u32) {
    if recent.len() == 64 {
        recent.pop_front();
    }
    recent.push_back(id);
}

pub(crate) fn empty_reply_trace<T: ShapeTok + ShapeEncode>(
    tok: &T,
    recent: &[u32],
    facts: TraceFacts,
) -> Option<EmptyReplyTrace> {
    if facts.n <= 0 || facts.delivered.content_chars != 0 || facts.delivered.tool_events != 0 {
        return None;
    }
    let mut controls = Vec::new();
    for (index, id) in recent.iter().enumerate() {
        let text = tok.decode(&[*id]);
        if !text.is_empty() && tok.encode(&text, true) == vec![*id] && tok.encode(&text, false) != vec![*id] {
            controls.push((recent.len() - 1 - index, text));
        }
    }
    Some(EmptyReplyTrace { facts, controls })
}

#[cfg(test)]
mod tests {
    use super::{empty_reply_trace, Delivered, TraceFacts};
    use crate::shaping::close::ShapeEncode;
    use crate::shaping::detok::ShapeTok;

    struct FakeTok;

    impl ShapeTok for FakeTok {
        fn token_bytes(&self, _id: u32) -> Option<Vec<u8>> {
            Some(Vec::new())
        }

        fn decode(&self, ids: &[u32]) -> String {
            match ids {
                [1] => "[/THINK]".to_string(),
                [2] => "</s>".to_string(),
                [id] if (10..=255).contains(id) => char::from_u32(*id).map_or_else(String::new, |c| c.to_string()),
                _ => String::new(),
            }
        }
    }

    impl ShapeEncode for FakeTok {
        fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
            match (text, parse_special) {
                ("[/THINK]", true) => vec![1],
                ("</s>", true) => vec![2],
                _ => text.chars().map(u32::from).collect(),
            }
        }
    }

    fn facts() -> TraceFacts {
        TraceFacts {
            n: 5,
            thinking_n: 2,
            delivered: Delivered {
                reasoning_chars: 4,
                content_chars: 0,
                tool_events: 0,
            },
            passes: 1,
            closed_early: true,
            parser_state: "Reasoning".to_string(),
            parser_buf_chars: 0,
            detok_pending: false,
        }
    }

    #[test]
    fn trace_contains_only_control_ids_and_texts() {
        let Some(trace) = empty_reply_trace(&FakeTok, &[10, 11, 1, 12, 2], facts()) else {
            panic!("an empty non-empty reply has a trace");
        };
        assert_eq!(
            trace.controls,
            vec![(2, "[/THINK]".to_string()), (0, "</s>".to_string()),]
        );
        let debug = format!("{trace:?}");
        for id in [10, 11, 12] {
            let ordinary = FakeTok.decode(&[id]);
            assert!(!debug.contains(&id.to_string()), "ordinary id {id} leaked");
            assert!(!debug.contains(&ordinary), "ordinary text for {id} leaked");
            assert!(
                !debug.contains(&format!("{ordinary:?}")),
                "ordinary text for {id} leaked in escaped form"
            );
        }
    }

    struct Parser;

    impl crate::shaping::parse_seam::ShapeParser for Parser {
        fn feed(&mut self, _delta: &str, _final_: bool) -> Vec<flowtilla_models::parse::Event> {
            Vec::new()
        }

        fn finish(&mut self) -> Vec<flowtilla_models::parse::Event> {
            Vec::new()
        }

        fn state(&self) -> crate::shaping::parse_seam::PState {
            crate::shaping::parse_seam::PState::Reasoning
        }

        fn buf(&mut self) -> &'static str {
            ""
        }

        fn ends_in_a_quote(&self) -> bool {
            false
        }
    }

    static TOK: FakeTok = FakeTok;

    fn test_sink() -> super::super::ShaperSink<FakeTok, Parser> {
        let cfg = crate::shaping::shaper::ShapeConfig {
            thinking: true,
            max_new: 32,
            answer_room: crate::shaping::budget::AnswerRoom::Auto,
            req_budget: crate::shaping::budget::RequestBudget {
                explicit: false,
                value: None,
            },
            budget: None,
            thinking_loop_tokens: 256,
            stops: Vec::new(),
            force: None,
            caps: crate::shaping::shaper::ShapeCaps {
                soft_stops: false,
                ban_allowed: false,
                has_grammar: false,
            },
            prompt: crate::shaping::shaper::ShapePrompt {
                prompt_len: 0,
                max_context: 1024,
                clip_text_prompt: false,
                grammar_at0: 0,
            },
        };
        let dialect = crate::shaping::shaper::ShapeDialect {
            texts: crate::shaping::close::DialectTexts {
                reasoning_close: String::new(),
                reasoning_wrap_up: String::new(),
                answer_lead: String::new(),
                call_newlines: 0,
                thinks_in_blocks: false,
                call_closes_message: false,
            },
            stop_ids: vec![2],
            reasoning_ban: String::new(),
            forced_call_ends_reply: false,
            no_think_lead: String::new(),
            none_effort: false,
        };
        let (mut shaper, opening) =
            crate::shaping::shaper::Shaper::new(cfg, dialect, &TOK, std::collections::HashMap::new(), Parser);
        let plan = shaper.begin_pass();
        let req = crate::generate::GenRequest::text(String::new(), 32);
        super::super::ShaperSink {
            inner: Some(super::super::Inner::Shaped(Box::new(super::super::ShapedSink {
                shaper,
                opening,
                opening_out: false,
                stop_asked: false,
                answer_now: None,
                soft: super::super::SoftPass::default(),
                calls: super::super::CallStream::new(),
                plan,
                own: crate::basalt::backend::session_task::PassWords::of_request(&req),
                prompt_ids: Some(Vec::new()),
                prompt_ids_later: None,
                pass_one: super::super::PassOne::Own,
                waiting: None,
                batched: false,
                pass_ids: Vec::new(),
                running: None,
                ended: None,
                held: Vec::new(),
                recent: std::collections::VecDeque::with_capacity(64),
                passes: 1,
                delivered: Delivered::default(),
            }))),
        }
    }

    struct EmptyReplyCounter(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl tracing::Subscriber for EmptyReplyCounter {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            metadata.target() == "flowtilla::empty_reply"
        }

        fn new_span(&self, _span: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            if event.metadata().target() == "flowtilla::empty_reply" {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    #[test]
    fn shaped_sink_empty_reply_produces_trace() {
        let count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        tracing::subscriber::with_default(EmptyReplyCounter(std::sync::Arc::clone(&count)), || {
            let mut sink = test_sink();
            for id in [10, 11, 1, 12, 2] {
                crate::basalt::backend::session_task::TokenSink::push(&mut sink, id, None);
            }
            let end =
                crate::basalt::backend::session_task::TokenSink::finish(&mut sink, crate::generate::FinishReason::Stop);
            assert_eq!(end.delta.content.chars().count(), 0);
            assert_eq!(end.delta.tool_calls.len(), 0);
        });
        assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 1);
    }

    #[test]
    fn content_tool_events_and_zero_completion_suppress_the_trace() {
        let mut with_content = facts();
        with_content.delivered.content_chars = 3;
        assert!(empty_reply_trace(&FakeTok, &[10], with_content).is_none());

        let mut with_tool = facts();
        with_tool.delivered.tool_events = 1;
        assert!(empty_reply_trace(&FakeTok, &[10], with_tool).is_none());

        let mut without_completion = facts();
        without_completion.n = 0;
        assert!(empty_reply_trace(&FakeTok, &[10], without_completion).is_none());
    }
}
