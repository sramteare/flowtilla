//! The session task's media book (`MV1b` slice 6): the parked media request
//! and the pipeline that reads, normalizes, budgets and encodes its sources
//! off the loop, run from the [`session_run`](super::session_run) loop - the
//! run half of the split, as [`session_run_enc`](super::session_run_enc) is
//! the encode jobs' half. Python's counterpart is `Service._prepare`'s media
//! branch (basalt @ 0db0a4faa serve/service.py 1515-1535): the gates, the
//! `_encode_media` read-under-policy / budget / encode, and the prompt path
//! (splice, tokenize, expand, fit) that turns the results into the ids and
//! the embeddings file the request runs with.
//!
//! The read and the encode run OFF the session loop: a slow source must not
//! hold the turn (service.py 1545's comment), and the encode blocks its
//! thread for the engine's replies the way the `PipeEncoder` of slice 5 does,
//! here through the task's OWN request channel ([`TaskEncoder`]), so the
//! job takes the same `enc_q` serialization, bound, retire and EOF as an
//! external one. The loop stays free while it runs; the request is PARKED
//! ([`Task::media_pending`](super::session_run::Task)) until
//! [`Event::Media`](super::session_run::Event::Media) brings the answer.
//!
//! It lives apart from [`session_task`](super::session_task) because the task
//! type is the [`session_run`](super::session_run)'s and a module pair may
//! only depend on each other one way (the cycles test): every method here is
//! an `impl Task` one, and the cross-module calls (the resume's
//! `start_resolved`) go through the task's own methods, never an import.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use crate::basalt::render::{encode_rendered, media_dialect, render_text, RenderedText};
use crate::basalt::session::Prompt as SessionPrompt;
use crate::basalt::vision::cache::{CacheError, MediaJob, MediaResult, VisionCache};
use crate::basalt::vision::prompt::{self, MediaDialect, MediaItem, MediaKind};
use crate::basalt::vision::sources::{self, ImageError};
use crate::basalt::vision::video::VideoOptions;
use crate::basalt::vision::workdir;
use crate::bounds::VISION_ENCODE_S;
use crate::generate::{FinishReason, GenRequest, Producer, Prompt};
use crate::outcome::EngineError;

use super::encode::TaskEncoder;
use super::session_run::{Event, MediaOutcome, ParkedMedia, Task};
use super::session_task::{SessionJob, SessionRequest, NOT_SENT};

// Every method here is an `impl Task` one, like `session_run_enc`: cargo-modules
// attributes impl methods to the type's module, so an `impl` on a
// [`session_task`](super::session_task) type living here would draw the cycle
// edge the cycles test forbids.

impl Task {
    /// One media request (`MV1b` slice 6): the gates Python's `_prepare` runs
    /// before it reads anything (service.py 1519-1522: `_check_images` /
    /// `_check_videos`, and `_encode_media`'s `_video_state_check` at 1543-1544),
    /// then the request PARKS and its pipeline runs off the loop. A gate
    /// refusal ends the request at once - nothing was read, no file exists.
    pub(super) fn park_media(&mut self, request: GenRequest, producer: Producer) {
        let Some(model) = self.render.as_deref() else {
            // Unreachable: the media branch only opens over a render.
            producer.error(EngineError::Unsupported("generate from a message list"));
            producer.end();
            return;
        };
        let dialect = media_dialect(&model.template);
        // Unreachable: `carries_media` only opens over a message list.
        let Prompt::Messages(messages) = &request.input else {
            producer.error(EngineError::Unsupported("generate from a message list"));
            producer.end();
            return;
        };
        let media = prompt::media_of(messages);
        let images: Vec<&MediaItem> = media
            .iter()
            .filter(|item| matches!(item.kind, MediaKind::Image { .. }))
            .collect();
        let videos: Vec<&MediaItem> = media
            .iter()
            .filter(|item| matches!(item.kind, MediaKind::Video { .. }))
            .collect();
        if let Err(error) = prompt::check_images(self.vision_on, messages, &images) {
            producer.error(error);
            producer.end();
            return;
        }
        if let Err(error) = prompt::check_videos(self.vision_on, &dialect, &videos) {
            producer.error(error);
            producer.end();
            return;
        }
        if !videos.is_empty() {
            // service.py 1466-1470: the encoder's own state, read live - the
            // route's check named the same watch, but the state may have
            // changed since (a restart, a late `VIDEO ` line).
            let state = self.video.borrow_and_update().clone();
            if let Err(error) = prompt::check_video_state(state.as_deref()) {
                producer.error(error);
                producer.end();
                return;
            }
        }
        // The pipeline needs the task's own way back in: the job channel for
        // its `ENC`/`ENCV` lines and the loop's event channel for its answer.
        // A task built without either (the unit tests) cannot run a media
        // request: it owes the not-sent death.
        let (Some(job_tx), Some(wake)) = (self.job_tx.clone(), self.wake.clone()) else {
            producer.error(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
            producer.end();
            return;
        };
        let seq = self.media_seq;
        self.media_seq += 1;
        self.media_pending.push((
            seq,
            ParkedMedia {
                request: request.clone(),
                producer,
            },
        ));
        // service.py 1545: "before the fifo: a slow source must not hold the
        // turn" - the read and the encode run on their own thread.
        let cache = Arc::clone(&self.vision);
        let enc_timeout = Duration::from_secs(VISION_ENCODE_S);
        tokio::task::spawn_blocking(move || {
            let outcome = media_pipeline(&request, &media, &dialect, &cache, &job_tx, enc_timeout);
            // The file an orphaned `Prepared` would leak: the loop is gone, so
            // nobody runs the request and nobody unlinks it (Python's `prepare`
            // unlinks on every failure path, service.py 1481-1485).
            let orphan = match &outcome {
                MediaOutcome::Prepared { path, .. } => Some(path.clone()),
                MediaOutcome::Err(_) => None,
            };
            if wake.send(Event::Media(seq, outcome)).is_err() {
                if let Some(path) = orphan {
                    workdir::unlink_quietly(&path);
                }
            }
        });
    }

    /// The media pipeline of one parked request answered
    /// (`MV1b` slice 6): the request it parked resumes with the ids and the
    /// embeddings file, or ends with the pipeline's error. Python's `prepare`
    /// answers `_prepare` with the ids and the file, and `run`'s entry checks
    /// the cancel after it (service.py 1836-1843) - the same order here: the
    /// pipeline's work is done either way, the cancel ends the request at its
    /// turn.
    pub(super) async fn media_done(&mut self, seq: u64, outcome: MediaOutcome) {
        let Some(position) = self.media_pending.iter().position(|(id, _)| *id == seq) else {
            // Already gone: the task's exit drained it (`end_queued`), or a
            // duplicate. Nothing owes anything.
            if let MediaOutcome::Prepared { path, .. } = &outcome {
                workdir::unlink_quietly(path);
            }
            return;
        };
        let (_, parked) = self.media_pending.remove(position);
        let ParkedMedia { request, producer } = parked;
        let (path, results) = match outcome {
            MediaOutcome::Err(error) => {
                producer.error(error);
                producer.end();
                return;
            }
            MediaOutcome::Prepared { path, results } => (path, results),
        };
        // service.py 1836-1843: the request the consumer cancelled or left
        // while its sources were read ends here, its file unlinked.
        if producer.cancelled() || producer.state().consumer_left() {
            workdir::unlink_quietly(&path);
            producer.done_simple(FinishReason::Cancel);
            producer.end();
            return;
        }
        match self.resolve_media_prompt(&request, &results) {
            Err(error) => {
                // service.py 1481-1485: `prepare`'s `except BaseException`
                // unlinks the file a failure leaves behind.
                workdir::unlink_quietly(&path);
                producer.error(error);
                producer.end();
            }
            Ok((request, own, _)) => {
                self.start_resolved(SessionRequest { request, producer }, Some(own), None, Some(path))
                    .await;
            }
        }
    }

    /// The media prompt path after the encode (`MV1b` slice 6): Python's
    /// `_prepare` from service.py 1529-1535 - the videos' marker texts, the
    /// render, the splice, the tokenize, the force tail, the image expansion
    /// and the fit - answered with the request as `Prompt::Tokens` with the
    /// settled cap and the session's own ids prompt. The route's unset-cap
    /// resolution does NOT run for a media request (the ids exist only here),
    /// so the fit is the one clamp (`prompt::fit`).
    fn resolve_media_prompt(
        &self,
        request: &GenRequest,
        results: &[MediaResult],
    ) -> Result<(GenRequest, SessionPrompt, u32), EngineError> {
        let Some(model) = self.render.as_deref() else {
            return Err(EngineError::Unsupported("generate from a message list"));
        };
        let dialect = media_dialect(&model.template);
        let (videos, counts) = prompt::split_results(&dialect, results);
        let ctx = self.facts.max_context;
        // service.py 1368-1381: the render - the tail comes out with it, as
        // [`encode_rendered`] encodes it on its own after the body (Python's
        // media path appends the force tail's ids at service.py 1531-1532).
        let (text, _cap) = render_text(model, request, u32::try_from(ctx).unwrap_or(u32::MAX))?;
        // service.py 1411-1415: the videos' texts replace the template's
        // markers before the prompt is tokenized; no videos, no splice.
        let (body, plain, cuts) = if videos.is_empty() {
            (text.body.clone(), text.plain.clone(), text.cuts.clone())
        } else {
            prompt::splice_videos(&text.body, &text.plain, &text.cuts, &videos, dialect.video_marker)?
        };
        let spliced = RenderedText {
            body,
            plain,
            cuts,
            tail: text.tail,
            clip: text.clip,
        };
        let mut ids = encode_rendered(model, &spliced)?;
        // service.py 1533-1534: each image's pad run expanded to the encoder's
        // rows. Video pads are not expanded here - they arrive pre-expanded in
        // the spliced `video_text`.
        if !counts.is_empty() {
            ids = prompt::expand_images(&ids, &counts, model.tok, &dialect)?;
        }
        // service.py 1609-1628: the fit - the one clamp of a media request.
        let max_new = prompt::fit(ids.len(), request.max_new, ctx, model.fit_max_tokens)?;
        let request = GenRequest {
            input: Prompt::Tokens(ids.clone()),
            max_new,
            ..request.clone()
        };
        let own = SessionPrompt::Ids(ids.into_iter().map(i64::from).collect());
        Ok((request, own, max_new))
    }
}

/// The request's sources as the pipeline spends them: the images' raw bytes
/// per occurrence (the cache's `prepare` normalizes them) and the videos'
/// bytes with their encoder options.
type ReadSources<'a> = (Vec<(&'a str, Vec<u8>)>, Vec<(Vec<u8>, VideoOptions)>);

/// The request's sources read in prompt order (service.py 1546-1556): the
/// images' raw bytes per occurrence - the cache's `prepare` normalizes them -
/// and the videos' bytes with their encoder options. Images are read once per
/// distinct source (the cache dedups the same way, but the READ must not
/// repeat a slow source); videos are read per occurrence and the request's
/// video budget stops the loop the moment it is crossed (service.py 1553-1555;
/// `test_video.py` 196-207).
fn read_sources<'a>(
    runtime: &tokio::runtime::Handle,
    request: &GenRequest,
    media: &'a [MediaItem],
    dialect: &MediaDialect,
) -> Result<ReadSources<'a>, EngineError> {
    let mut img_sources: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut videos: Vec<(Vec<u8>, VideoOptions)> = Vec::new();
    let mut seen: HashMap<String, Arc<[u8]>> = HashMap::new();
    let mut video_bytes = 0u64;
    for item in media {
        match &item.kind {
            MediaKind::Image { source } => {
                let raw = if let Some(raw) = seen.get(source.as_str()) {
                    Arc::clone(raw)
                } else {
                    let bytes = runtime
                        .block_on(sources::load_image(source, &request.image_access, sources::IMAGE))
                        .map_err(|error| source_error(&error))?;
                    let arc: Arc<[u8]> = Arc::from(bytes.into_boxed_slice());
                    seen.insert(source.clone(), Arc::clone(&arc));
                    arc
                };
                img_sources.push((source.as_str(), raw.to_vec()));
            }
            MediaKind::Video {
                source,
                fps,
                max_frames,
            } => {
                let data = runtime
                    .block_on(sources::load_image(source, &request.image_access, sources::VIDEO))
                    .map_err(|error| source_error(&error))?;
                video_bytes += data.len() as u64;
                if video_bytes > sources::VIDEO_REQUEST_BYTES {
                    return Err(refusal(&format!(
                        "the request's videos are larger than {} MiB",
                        sources::VIDEO_REQUEST_BYTES >> 20
                    )));
                }
                // service.py 1577-1578: the encoder's options - the resolved
                // budget plus each sampling the part names.
                let options = VideoOptions {
                    max_tokens: prompt::resolved_max_tokens(request.video_max_tokens.map(i64::from), dialect),
                    fps: fps.as_ref().and_then(prompt::sampling_of),
                    max_frames: max_frames.as_ref().and_then(Value::as_i64),
                };
                options.check().map_err(|why| refusal(&why))?;
                videos.push((data, options));
            }
        }
    }
    Ok((img_sources, videos))
}

/// The pipeline one parked request runs off the loop (`MV1b` slice 6): the
/// read under the request's policy, the normalize, the waiting budget, the
/// encode over the task's own channel and the combined file - Python's
/// `_encode_media` (service.py 1537-1587) minus the FIFO the dedicated encode
/// queue already stands in for. It blocks its thread for the engine's replies
/// (`TaskEncoder`), so it runs on a `spawn_blocking` thread.
fn media_pipeline(
    request: &GenRequest,
    media: &[MediaItem],
    dialect: &MediaDialect,
    cache: &VisionCache,
    job_tx: &tokio::sync::mpsc::UnboundedSender<SessionJob>,
    enc_timeout: Duration,
) -> MediaOutcome {
    let Ok(runtime) = tokio::runtime::Handle::try_current() else {
        return MediaOutcome::Err(EngineError::Died {
            note:
                "the media pipeline blocks its thread: it needs a tokio runtime handle, which only a runtime thread has"
                    .to_string(),
        });
    };
    let (img_sources, videos) = match read_sources(&runtime, request, media, dialect) {
        Ok(sources) => sources,
        Err(error) => return MediaOutcome::Err(error),
    };
    // The normalize and the image request budget (`vision.py` 305-338, via
    // the cache's `prepare`: dedup by source, raw-key fast path, per-source
    // budget).
    let images = match cache.prepare(&img_sources) {
        Ok(images) => images,
        Err(error) => return MediaOutcome::Err(cache_error(error)),
    };
    // service.py 1563-1567: the waiting budget - every distinct payload of the
    // request (images AND videos) held between the read and the encode; the
    // guard gives the bytes back whatever the encode answers (the `finally`,
    // 1585-1587).
    let mut held: Vec<Arc<[u8]>> = Vec::with_capacity(images.len() + videos.len());
    held.extend(images.iter().cloned());
    for (data, _) in &videos {
        held.push(Arc::from(data.as_slice()));
    }
    let guard = match cache.hold_waiting(&held) {
        Ok(guard) => guard,
        Err(error) => return MediaOutcome::Err(cache_error(error)),
    };
    // service.py 1568-1587: the encode under the task's channel - images-only
    // requests take `encode` (one ENC line, service.py 1574-1576), a request
    // with videos takes `encode_media` (the ENCV per video, 1577-1581).
    let mut encoder = match TaskEncoder::new(job_tx.clone(), enc_timeout) {
        Ok(encoder) => encoder,
        Err(error) => return MediaOutcome::Err(error),
    };
    let outcome = if videos.is_empty() {
        cache
            .encode_images_with(&images, &mut encoder)
            .map(|(path, counts)| (path, counts.into_iter().map(MediaResult::Image).collect()))
    } else {
        let mut jobs: Vec<MediaJob> = Vec::with_capacity(media.len());
        let mut ic = 0usize;
        let mut vc = 0usize;
        for item in media {
            match item.kind {
                MediaKind::Image { .. } => {
                    jobs.push(MediaJob::Image(&images[ic][..]));
                    ic += 1;
                }
                MediaKind::Video { .. } => {
                    let (data, options) = &videos[vc];
                    vc += 1;
                    jobs.push(MediaJob::Video(data, options.clone()));
                }
            }
        }
        cache.encode_media_with(&jobs, &mut encoder)
    };
    drop(guard);
    match outcome {
        Ok((path, results)) => MediaOutcome::Prepared { path, results },
        Err(error) => MediaOutcome::Err(cache_error(error)),
    }
}

/// A refused or failed source: the `ImageRefused`'s log line goes to the
/// operator's log (service.py 1557-1559 prints `e.log_line`), the client gets
/// the refusal text as the 400 `invalid_request_error` Python raises its
/// `ValueError` as.
fn source_error(error: &ImageError) -> EngineError {
    if let ImageError::Refused(refused) = error {
        if !refused.log_line.is_empty() {
            tracing::warn!("{}", refused.log_line);
        }
    }
    refusal(error.message())
}

/// The cache's error as the request's: a refusal the 400, the `ModelBusy` the
/// 409 `model_busy` (handler.py 868-869), the death the engine's death (the
/// API answers it 503 and the next request restarts), the scratch dir's `OSError`
/// the 500 Python propagates.
fn cache_error(error: CacheError) -> EngineError {
    match error {
        CacheError::Refused(text) => refusal(&text),
        CacheError::ModelBusy(text) => EngineError::Failed {
            status: Some(409),
            kind: "model_busy".to_string(),
            message: text,
        },
        CacheError::Died(note) => EngineError::Died { note },
        CacheError::Io(error) => EngineError::Failed {
            status: Some(500),
            kind: "server_error".to_string(),
            message: error.to_string(),
        },
    }
}

/// A refusal the request earns: the 400 `invalid_request_error` (service.py
/// 2725-2728's `_refuse_images`).
fn refusal(why: &str) -> EngineError {
    EngineError::Failed {
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message: why.to_string(),
    }
}
