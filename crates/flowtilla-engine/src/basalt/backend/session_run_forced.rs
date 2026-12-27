//! The off-loop resolve of a forced call's rendered prompt.
//!
//! basalt v0.10.0 `serve/service.py::Service.run` resolves a `PromptText` that ends with the
//! forced opening to ids (`PromptText.resolve`) for `forced_now and has_grammar`; Python does it
//! on the request's own thread, so here it runs on a blocking thread and the request is PARKED in
//! `Task::media_pending` until `Event::Forced` answers; the answer re-enters admission through
//! `ctl_job` exactly as a resolved media request does (`session_run_media.rs`).

use std::sync::Arc;

use crate::basalt::render::{encode_rendered, RenderModel, RenderedText};
use crate::generate::{FinishReason, GenRequest, Producer, Prompt};
use crate::outcome::EngineError;

use super::session_run::{Event, ForcedOutcome, ParkedMedia, Task};
use super::session_task::{SessionJob, SessionRequest, NOT_SENT};

impl Task {
    /// Park one forced call's rendered prompt while its whole-prompt encode runs off the loop.
    pub(super) fn park_forced(
        &mut self,
        request: GenRequest,
        producer: Producer,
        render: Arc<RenderModel>,
        text: RenderedText,
    ) {
        let Some(wake) = self.wake.clone() else {
            producer.error(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
            producer.end();
            return;
        };
        let seq = self.media_seq;
        self.media_seq += 1;
        self.media_pending.push((seq, ParkedMedia { producer }));
        let ctx = self.facts.max_context;
        tokio::task::spawn_blocking(move || {
            let mut request = request;
            let outcome = match resolve_forced_prompt(&render, &text, request.max_new, ctx) {
                Ok((ids, cap)) => {
                    request.input = Prompt::Tokens(ids);
                    request.max_new = cap;
                    ForcedOutcome::Resolved(Box::new(request))
                }
                Err(error) => ForcedOutcome::Refused {
                    request: Box::new(request),
                    error,
                },
            };
            // The loop is gone: nobody waits for the answer (its producer was ended by the exit).
            let _ = wake.send(Event::Forced(seq, outcome));
        });
    }

    /// The off-loop resolve of one parked forced call answered: resume through admission as an
    /// ids prompt, or end with the resolve's refusal.
    pub(super) async fn forced_done(&mut self, seq: u64, outcome: ForcedOutcome) {
        let Some(position) = self.media_pending.iter().position(|(id, _)| *id == seq) else {
            return;
        };
        let (_, ParkedMedia { producer }) = self.media_pending.remove(position);
        match outcome {
            ForcedOutcome::Refused { request, error } => {
                self.note_not_sent(&request);
                producer.error(error);
                producer.end();
            }
            ForcedOutcome::Resolved(request) => {
                if producer.cancelled() || producer.state().consumer_left() {
                    producer.done_simple(FinishReason::Cancel);
                    producer.end();
                } else {
                    self.ctl_job(SessionJob::Request(Box::new(SessionRequest {
                        request: *request,
                        producer,
                        embeddings: None,
                    })))
                    .await;
                }
            }
        }
    }
}

/// basalt v0.10.0 `serve/service.py::Service.run`: a forced call with thinking off under a
/// grammar resolves a rendered text prompt that ends with the forced opening to ids before
/// the first GEN - `PromptText.resolve`: the body and the tail encoded apart
/// ([`encode_rendered`]), then `settle` at the engine's context - so the sink's first pass
/// carries the grammar offset of an ids prompt. Returns the ids and the settled cap.
///
/// # Errors
///
/// [`encode_rendered`]'s own error, or Python's `ContextOverflow` when the prompt does not fit.
fn resolve_forced_prompt(
    render: &RenderModel,
    text: &RenderedText,
    max_new: u32,
    ctx: i64,
) -> Result<(Vec<u32>, u32), EngineError> {
    let ids = encode_rendered(render, text)?;
    let n = i64::try_from(ids.len()).unwrap_or(i64::MAX);
    let cap =
        crate::basalt::session::text_prompt::settle(n, i64::from(max_new), ctx, text.clip).map_err(|refusal| {
            EngineError::ContextOverflow {
                prompt: refusal.prompt,
                context: refusal.context,
                max_new: refusal.max_new,
                message: refusal.message,
            }
        })?;
    Ok((ids, u32::try_from(cap).unwrap_or(u32::MAX)))
}
