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
    pub(crate) finish: String,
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
            finish = %facts.finish,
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
    if facts.finish.as_str() != "stop"
        || facts.n <= 0
        || facts.delivered.content_chars != 0
        || facts.delivered.tool_events != 0
    {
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
                [1 | 50] => "[/THINK]".to_string(),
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
            finish: "stop".to_string(),
        }
    }

    #[test]
    fn trace_contains_only_control_ids_and_texts() {
        let Some(trace) = empty_reply_trace(&FakeTok, &[104, 105, 1, 106, 2], facts()) else {
            panic!("an empty non-empty reply has a trace");
        };
        assert_eq!(
            trace.controls,
            vec![(2, "[/THINK]".to_string()), (0, "</s>".to_string()),]
        );
        let capture = EmptyReplyCapture::default();
        tracing::subscriber::with_default(capture.clone(), || trace.log());
        assert_eq!(capture.count(), 1);
        let line = capture.line();
        for id in [104, 105, 106] {
            assert!(!line.contains(&id.to_string()), "ordinary id {id} leaked: {line}");
        }
        for ordinary in ["h", "i", "j"] {
            assert!(
                !line.contains(&format!("\"{ordinary}\"")),
                "ordinary text {ordinary} leaked: {line}"
            );
            assert!(
                !line.contains(&format!("\\\"{ordinary}\\\"")),
                "ordinary text {ordinary} leaked escaped: {line}"
            );
        }
    }

    #[test]
    fn ordinary_text_matching_a_control_is_not_a_control() {
        let Some(trace) = empty_reply_trace(&FakeTok, &[50], facts()) else {
            panic!("an empty non-empty reply has a trace");
        };
        assert_eq!(trace.controls, Vec::new());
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
                lp: None,
                held_lp: Vec::new(),
                shaper,
                opening,
                opening_out: false,
                stop_asked: false,
                answer_now: None,
                soft: super::super::SoftPass::default(),
                calls: super::super::CallStream::new(),
                plan,
                own: crate::basalt::backend::session_task::PassWords::of_request(&req),
                guarded_grammar: None,
                first_prompt: super::super::FirstPrompt::AsIs,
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

    #[derive(Clone, Default)]
    struct EmptyReplyCapture(
        std::sync::Arc<std::sync::OnceLock<String>>,
        std::sync::Arc<std::sync::atomic::AtomicUsize>,
    );

    impl EmptyReplyCapture {
        fn line(&self) -> String {
            self.0.get().cloned().unwrap_or_default()
        }

        fn count(&self) -> usize {
            self.1.load(std::sync::atomic::Ordering::Relaxed)
        }
    }

    #[derive(Default)]
    struct CaptureFields(String);

    impl tracing::field::Visit for CaptureFields {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            use std::fmt::Write as _;

            if !self.0.is_empty() {
                self.0.push(' ');
            }
            let _ = write!(self.0, "{}={:?}", field.name(), value);
        }

        fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
            self.record_debug(field, &value);
        }
    }

    impl tracing::Subscriber for EmptyReplyCapture {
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
                self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let mut fields = CaptureFields::default();
                event.record(&mut fields);
                let _ = self.0.set(fields.0);
            }
        }

        fn enter(&self, _span: &tracing::span::Id) {}

        fn exit(&self, _span: &tracing::span::Id) {}
    }

    fn assert_field(line: &str, name: &str, value: &str) {
        let plain = format!("{name}={value}");
        let quoted = format!("{name}=\"{value}\"");
        assert!(
            line.split_whitespace().any(|field| field == plain || field == quoted),
            "missing {name}={value} in {line}"
        );
    }

    #[test]
    fn shaped_sink_empty_reply_produces_trace() {
        let capture = EmptyReplyCapture::default();
        let mut completion_tokens = None;
        tracing::subscriber::with_default(capture.clone(), || {
            let mut sink = test_sink();
            crate::basalt::backend::session_task::TokenSink::push(&mut sink, 2, None);
            let next = crate::basalt::backend::session_task::TokenSink::next_pass(
                &mut sink,
                crate::generate::FinishReason::Stop,
            );
            assert!(next.is_some());
            crate::basalt::backend::session_task::TokenSink::push(&mut sink, 2, None);
            let next = crate::basalt::backend::session_task::TokenSink::next_pass(
                &mut sink,
                crate::generate::FinishReason::Stop,
            );
            assert!(next.is_none());
            let end =
                crate::basalt::backend::session_task::TokenSink::finish(&mut sink, crate::generate::FinishReason::Stop);
            assert_eq!(end.delta.content.chars().count(), 0);
            assert_eq!(end.delta.tool_calls.len(), 0);
            assert_eq!(end.finish, crate::generate::FinishReason::Stop);
            completion_tokens = end.completion_tokens;
        });
        assert_eq!(capture.count(), 1);
        let line = capture.line();
        let Some(n) = completion_tokens else {
            panic!("the sink did not report completion tokens");
        };
        assert_field(&line, "finish", "stop");
        assert_field(&line, "n", &n.to_string());
        assert_field(&line, "content_chars", "0");
        assert!(
            line.split_whitespace().any(|field| field.starts_with("controls=")),
            "{line}"
        );
        assert!(line.contains("(1,"), "{line}");
        assert!(line.contains("(0,"), "{line}");
        assert!(line.contains("</s>"), "{line}");
    }

    #[test]
    fn shaped_sink_non_stop_empty_reply_suppresses_trace() {
        let capture = EmptyReplyCapture::default();
        tracing::subscriber::with_default(capture.clone(), || {
            let mut sink = test_sink();
            crate::basalt::backend::session_task::TokenSink::push(&mut sink, 10, None);
            let end = crate::basalt::backend::session_task::TokenSink::finish(
                &mut sink,
                crate::generate::FinishReason::Length,
            );
            assert_eq!(end.delta.content.chars().count(), 0);
            assert_eq!(end.delta.tool_calls.len(), 0);
            assert_eq!(end.finish, crate::generate::FinishReason::Length);
        });
        assert_eq!(capture.count(), 0);
        let line = capture.line();
        assert_eq!(line, "");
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
        assert!(empty_reply_trace(&FakeTok, &[104], without_completion).is_none());

        let mut not_stopped = facts();
        not_stopped.finish = "length".to_string();
        assert!(empty_reply_trace(&FakeTok, &[104], not_stopped).is_none());
    }
}
