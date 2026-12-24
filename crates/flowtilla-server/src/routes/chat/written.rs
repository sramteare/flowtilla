//! T4.5 check at the point the chat route writes its reply.
//! Counts only, never reply text.
//! It complements the engine's `flowtilla::empty_reply` trace, which counts
//! what the shaping sink delivered.

use super::super::turn::End;
use flowtilla_engine::generate::FinishReason;

/// Decides whether a written reply is empty, using counts only, never text.
pub(super) fn written_empty(reasoning_chars: usize, content_chars: usize, tool_calls: usize, end: &End) -> bool {
    content_chars == 0
        && tool_calls == 0
        && (end.usage.completion_tokens > 0 || reasoning_chars > 0)
        && matches!(end.finish_reason, FinishReason::Stop | FinishReason::Cancel)
}

/// Logs an empty written reply, using counts only, never text.
pub(super) fn note_written(model: &str, reasoning_chars: usize, content_chars: usize, tool_calls: usize, end: &End) {
    if written_empty(reasoning_chars, content_chars, tool_calls, end) {
        tracing::info!(
            target: "flowtilla::empty_written",
            model = %model,
            engine_finish = end.finish_reason.as_str(),
            reasoning_chars,
            content_chars,
            tool_calls,
            completion_tokens = end.usage.completion_tokens,
            reasoning_tokens = end.usage.reasoning_tokens,
            "chat reply written with no content and no tool call"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::error_map::running;
    use super::super::super::turn::{AnswerWriter, End, Format, Meta};
    use super::super::ChatFormat;
    use super::written_empty;
    use flowtilla_engine::generate::{Delta, FinishReason, Usage};
    use std::sync::mpsc::Sender;
    use std::sync::Arc;

    #[derive(Clone)]
    struct Buf(Arc<Sender<Vec<u8>>>);

    impl std::io::Write for Buf {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            match self.0.send(bytes.to_vec()) {
                Ok(()) => Ok(bytes.len()),
                Err(_) => Err(std::io::Error::new(std::io::ErrorKind::BrokenPipe, "capture closed")),
            }
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn chat() -> ChatFormat {
        ChatFormat {
            include_usage: false,
            want_lp: false,
            stopping: running(),
        }
    }

    fn meta() -> Meta {
        Meta {
            id: "chatcmpl-test".to_string(),
            model: "basalt".to_string(),
            created: 0,
        }
    }

    fn end(finish_reason: FinishReason, completion_tokens: u32) -> End {
        End {
            finish_reason,
            usage: Usage {
                completion_tokens,
                ..Usage::default()
            },
            timings: None,
            stop_sequence: None,
        }
    }

    fn capture(run: impl FnOnce()) -> String {
        let (sender, receiver) = std::sync::mpsc::channel();
        let buf = Buf(Arc::new(sender));
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_target(true)
            .with_writer({
                let buf = buf.clone();
                move || buf.clone()
            })
            .finish();
        let _guard = tracing::subscriber::set_default(subscriber);
        run();
        let mut bytes = Vec::new();
        while let Ok(chunk) = receiver.try_recv() {
            bytes.extend_from_slice(&chunk);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn written_output(deltas: &[Delta]) -> String {
        capture(|| {
            let chat = chat();
            let mut writer: Box<dyn AnswerWriter> = Format::writer(&chat, meta());
            for delta in deltas {
                let _ = writer.delta(delta);
            }
            let _ = writer.finish(&end(FinishReason::Cancel, 12));
        })
    }

    #[test]
    fn stop_with_generated_tokens_and_no_content_is_empty() {
        assert!(written_empty(0, 0, 0, &end(FinishReason::Stop, 12)));
    }

    #[test]
    fn cancel_with_generated_tokens_and_no_content_is_empty() {
        assert!(written_empty(0, 0, 0, &end(FinishReason::Cancel, 12)));
    }

    #[test]
    fn content_prevents_empty_classification() {
        assert!(!written_empty(0, 2, 0, &end(FinishReason::Stop, 12)));
    }

    #[test]
    fn tool_call_prevents_empty_classification() {
        assert!(!written_empty(0, 0, 1, &end(FinishReason::Stop, 12)));
    }

    #[test]
    fn other_finish_reasons_are_not_empty() {
        for finish_reason in [FinishReason::Length, FinishReason::ToolCalls, FinishReason::Error] {
            assert!(!written_empty(0, 0, 0, &end(finish_reason, 12)));
        }
    }

    #[test]
    fn zero_usage_with_reasoning_is_empty() {
        assert!(written_empty(8, 0, 0, &end(FinishReason::Stop, 0)));
    }

    #[test]
    fn zero_usage_without_reasoning_is_not_empty() {
        assert!(!written_empty(0, 0, 0, &end(FinishReason::Cancel, 0)));
    }

    #[test]
    fn writer_logs_empty_cancel_reply() {
        let output = written_output(&[Delta {
            reasoning: "thinking".to_string(),
            ..Delta::default()
        }]);
        let matching: Vec<_> = output
            .lines()
            .filter(|line| line.contains("flowtilla::empty_written"))
            .collect();
        assert_eq!(matching.len(), 1, "{output}");
        let line = matching[0];
        assert!(
            line.contains("engine_finish=\"cancel\"") || line.contains("engine_finish=cancel"),
            "{line}"
        );
        assert!(line.contains("reasoning_chars=8"), "{line}");
        assert!(line.contains("completion_tokens=12"), "{line}");
    }

    #[test]
    fn writer_does_not_log_reply_with_content() {
        let output = written_output(&[
            Delta {
                reasoning: "thinking".to_string(),
                ..Delta::default()
            },
            Delta {
                content: "hi".to_string(),
                ..Delta::default()
            },
        ]);
        assert!(
            !output.lines().any(|line| line.contains("flowtilla::empty_written")),
            "{output}"
        );
    }
}
