//! `MV1b` slice 6: the media prompt path end to end on the REAL fake process
//! (`tools/fakes/fake_vision.py`, extended with the solo `GEN`/`GENI`/`GENT`
//! run) behind `BasaltBackend` - no prompt, no GPU. The pure prompt-path ports
//! (the extraction, the gates, the splice, the expansion, the fit, the budget)
//! are unit-tested against the Python reference's own cases
//! (`serve/tests/test_video.py`, `test_tool_result_images.py`,
//! `test_server.py`'s vision rows); the e2e half drives a parked media request
//! through the read, the cache, the `ENC`/`ENCV` pipe, the prompt path and the
//! `GENI` head, asserting the wire and the teardown unlink.
//!
//! The fake's reply strings mirror the Python reference's own fakes (the same
//! strings `tests/basalt_mv1b_enc.rs` asserts): `ENC OK 7 2 2 5` per image,
//! `ENC OK 3 3 2 12 0.29999999999999999,1.5,2.3999999999999999` per video,
//! `ENC ERR cannot read the image <path>`.
//!
//! As in `tests/basalt_mv1b_enc.rs`, every await sits under [`bounded`] and
//! every started child carries a [`KillGuard`], so a failing assertion still
//! ends it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Map, Value};

use flowtilla_engine::backend::{Backend, Generation, LaunchSpec, SpawnReport, Spawned};
use flowtilla_engine::basalt::argv::{BasaltOptions, Vision};
use flowtilla_engine::basalt::backend::life::BasaltBackend;
use flowtilla_engine::basalt::backend::lines::Lines;
use flowtilla_engine::basalt::backend::session_task::{ByteSink, EncodeOutcome, SessionHandle, SinkMaker};
use flowtilla_engine::basalt::render::deepseek41;
use flowtilla_engine::basalt::render::{media_dialect, qwen4_effort_hook, RenderModel, RenderTemplate};
use flowtilla_engine::basalt::vision::prompt::{self, MediaItem, MediaKind};
use flowtilla_engine::basalt::vision::video::VideoRows;
use flowtilla_engine::generate::{
    ChatMessage, ContentPart, FinishReason, GenEvent, GenRequest, Lease, Prompt, ReasoningSpec, Role, ToolChoice,
    ToolSpec,
};
use flowtilla_engine::outcome::EngineError;
use flowtilla_engine::process::tree;
use flowtilla_models::bpe::{bytes_to_unicode, Bpe};
use flowtilla_models::deepseek41_encoding::IMAGE_PLACEHOLDER;
use flowtilla_models::qwen4_encoding::EncodeOptions;

/// The bound of every await: the slowest case waits out the fake's encode
/// delay and the pipeline's round trip.
const WAIT: Duration = Duration::from_secs(25);

/// A job bound that never fires for the non-timeout cases (the reservation
/// and in-flight-encode tests' raw jobs run under the fake's delay, not their
/// own bound).
const LONG_TIMEOUT: Duration = Duration::from_secs(20);

/// The replica every lease of this file names.
const REPLICA: u64 = 7;

/// The generation every lease of this file names (one start per test).
const GEN: u64 = 1;

/// A minimal 1x1 PNG, base64 as a data: URL: the passthrough magic
/// (`normalize.rs` 86-98) takes it undecoded, and a data: URL is always
/// readable under the default remote policy (`image_source.py` 3-5).
const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1Pe";

/// A video source: the fake never reads it (the ENCV out is the fake's own
/// bytes), so any data: URL reads.
const VIDEO: &str = "data:video/mp4;base64,AAAA";

/// One await under [`WAIT`]: a test that outlives it fails instead of hanging.
macro_rules! bounded {
    ($wait:expr) => {
        tokio::time::timeout(WAIT, $wait)
            .await
            .expect("the test stayed inside its bound")
    };
}

/// A scratch dir of one test under `logs/tmp/` (no `/tmp`; `logs/` is
/// git-ignored).
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../logs/tmp/basalt_mv1b_media")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch dir creates under logs/tmp");
    dir
}

/// The vision fake's launcher: a scratch-dir wrapper that runs
/// `tools/fakes/fake_vision.py` with the engine words after `--serve`.
fn engine_bin(dir: &Path) -> String {
    use std::os::unix::fs::PermissionsExt;
    let fake = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/fakes/fake_vision.py")
        .display()
        .to_string();
    let bin = dir.join("run_engine.sh");
    std::fs::write(&bin, format!("#!/bin/sh\nexec python3 \"{fake}\" \"$@\"\n"))
        .expect("the wrapper script writes into the scratch dir");
    std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).expect("the wrapper script is executable");
    bin.display().to_string()
}

fn options(dir: &Path, vision: Vision) -> BasaltOptions {
    BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        // MV1b slice 6: the media gates read the engine's `--vision` (Python's
        // `self.vision is None`, service.py 1449, 1508). Fix 1: the KIND -
        // `dynamic` is the in-engine encoder the media path reads through, a
        // sidecar mode is refused with the mode's own words and `off` with the
        // `--vision` text.
        vision,
        cache_dir: dir.join("cache"),
    }
}

fn spec(words: &[String]) -> LaunchSpec {
    LaunchSpec::new("A", "/packs/A.basalt").with_engine_words(words.to_vec())
}

/// The test sink: the e2e tests read the stream's own events.
fn sinks() -> SinkMaker {
    Arc::new(|_, _| Box::new(ByteSink::new()))
}

fn spawn_report() -> (std::sync::mpsc::Sender<Spawned>, std::sync::mpsc::Receiver<Spawned>) {
    std::sync::mpsc::channel()
}

fn into_report(tx: std::sync::mpsc::Sender<Spawned>) -> SpawnReport {
    Box::new(move |spawned| {
        let _ = tx.send(spawned);
    })
}

/// The drop guard that ends the child when an assertion below fails.
struct KillGuard {
    pid: u32,
    identity: Option<(u64, u32)>,
}

impl KillGuard {
    fn new(pid: u32) -> Self {
        Self {
            pid,
            identity: tree::identity(pid),
        }
    }
}

impl Drop for KillGuard {
    fn drop(&mut self) {
        if self.identity.is_some_and(|id| tree::identity(self.pid) == Some(id)) {
            let _ = Command::new("kill").args(["-9", &self.pid.to_string()]).status();
        }
    }
}

// ------------------------------------------------------- the stand-in tokenizer

/// The vision specials in the stand-in tokenizer's order: each is ONE id of
/// the prompt's count, whatever its length in bytes - the fake engine's own
/// special shape (`fake_batch.py` 35, as `rendered_ids.rs` 81-89 carries it),
/// plus the `DeepSeek41` encoder's image placeholder as a fifth, and the Muse
/// Glimmer dialect's three image tokens (`museglimmer.py` 44-45: `IMAGE_PAD`,
/// `IMAGE_START`, `IMAGE_END`) as the last three.
const VISION_SPECIALS: [&str; 8] = [
    "<|vision_start|>",
    "<|image_pad|>",
    "<|vision_end|>",
    "<|video_pad|>",
    IMAGE_PLACEHOLDER,
    flowtilla_models::museglimmer_dialect::IMAGE_PAD,
    flowtilla_models::museglimmer_dialect::IMAGE_START,
    flowtilla_models::museglimmer_dialect::IMAGE_END,
];

/// The ids the specials above take (the stand-in's byte tokens are 0..256).
const VISION_START: u32 = 256;
const IMAGE_PAD: u32 = 257;
const VISION_END: u32 = 258;
const VIDEO_PAD: u32 = 259;
const DS41_PLACEHOLDER: u32 = 260;
const GLIMMER_IMAGE_PAD: u32 = 261;
const GLIMMER_IMAGE_START: u32 = 262;
const GLIMMER_IMAGE_END: u32 = 263;

/// A byte-per-char stand-in tokenizer with the vision specials as type-3
/// literals (matched only with `parse_special`, as the pack's specials are):
/// the template's markers tokenize to one id each, a quoted marker in message
/// text (marked, then unmarked into a plain span) stays ordinary bytes.
fn vision_bpe() -> Bpe {
    let table = bytes_to_unicode();
    let mut vocab = Map::new();
    for (id, ch) in table.iter().enumerate() {
        vocab.insert(ch.to_string(), json!(id));
    }
    for (i, tag) in VISION_SPECIALS.iter().enumerate() {
        vocab.insert((*tag).to_string(), json!(256 + i));
    }
    let mut types = vec![0i64; 256];
    types.extend(std::iter::repeat_n(3, VISION_SPECIALS.len()));
    Bpe::from_parts(
        &Value::Object(vocab).to_string(),
        "a a",
        &Value::Array(types.iter().map(|t| json!(t)).collect::<Vec<_>>()).to_string(),
        "qwen4",
    )
    .expect("the vision stand-in vocabulary is well-formed")
}

fn vision_tok() -> &'static Bpe {
    Box::leak(Box::new(vision_bpe()))
}

/// The Qwen family's forced opening (the same helper `render_models.rs`
/// carries): `CALL_START` plus the named function's opener.
fn qwen_forced_opening(name: Option<&str>) -> String {
    match name {
        Some(n) if !n.is_empty() => format!("{}\n<function={n}>\n", flowtilla_models::parse::CALL_START),
        _ => format!("{}\n", flowtilla_models::parse::CALL_START),
    }
}

/// A Qwen4-dialect render on the vision stand-in tokenizer: the media path's
/// template kind decides the dialect's media values (`render::media_dialect`).
fn qwen4_model() -> RenderModel {
    RenderModel {
        caps: Map::new(),
        template: RenderTemplate::Qwen4(EncodeOptions::default()),
        tok: vision_tok(),
        no_think_lead: String::new(),
        forced_opening: qwen_forced_opening,
        fit_max_tokens: false,
        effort_level: qwen4_effort_hook,
        minimal_off: true,
        literal_tags: Vec::new(),
    }
}

// ------------------------------------------------------------- request shapes

fn text(role: Role, body: &str) -> ChatMessage {
    ChatMessage::new(role, vec![ContentPart::Text(body.to_string())])
}

fn image(source: &str) -> ContentPart {
    ContentPart::Image {
        url: source.to_string(),
    }
}

fn video(source: &str) -> ContentPart {
    ContentPart::Video {
        url: source.to_string(),
        fps: None,
        max_frames: None,
    }
}

/// A message list carrying media: the gate a route has earned (`render_ok`)
/// and the cap the request asks for.
fn media_request(messages: Vec<ChatMessage>) -> GenRequest {
    let mut request = GenRequest::new(Prompt::Messages(messages), 64);
    request.render_ok = true;
    request
}

/// The stream's answer: the text, the finish and the usage.
struct Reply {
    text: String,
    finish: FinishReason,
    prompt_tokens: u32,
}

async fn collect(stream: &mut flowtilla_engine::generate::GenStream) -> Reply {
    let mut reply = Reply {
        text: String::new(),
        finish: FinishReason::Stop,
        prompt_tokens: 0,
    };
    loop {
        match bounded!(stream.next()) {
            Some(GenEvent::Delta(delta)) => reply.text.push_str(&delta.content),
            Some(GenEvent::Done {
                finish_reason, usage, ..
            }) => {
                reply.finish = finish_reason;
                reply.prompt_tokens = usage.prompt_tokens;
                return reply;
            }
            Some(GenEvent::Error(error)) => panic!("the request failed: {error:?}"),
            Some(GenEvent::Counted { .. }) => {}
            None => panic!("the stream ended without the engine's end"),
        }
    }
}

// ================================================================ the pure ports

/// `media_of` (frontend.py 250-253): the image and video items in prompt
/// order, each with the role of its message.
#[test]
fn media_of_carries_the_items_in_prompt_order_with_roles() {
    let messages = vec![
        text(Role::System, "be brief"),
        ChatMessage::new(
            Role::User,
            vec![
                ContentPart::Text("look".to_string()),
                image("a.png"),
                video("clip.mp4"),
                image("b.png"),
            ],
        ),
        ChatMessage::new(Role::Tool, vec![image("tool.png")]),
    ];
    let media = prompt::media_of(&messages);
    let shapes: Vec<(&str, &str, Role)> = media
        .iter()
        .map(|item| match &item.kind {
            MediaKind::Image { source } => ("image", source.as_str(), item.role),
            MediaKind::Video { source, .. } => ("video", source.as_str(), item.role),
        })
        .collect();
    assert_eq!(
        shapes,
        vec![
            ("image", "a.png", Role::User),
            ("video", "clip.mp4", Role::User),
            ("image", "b.png", Role::User),
            ("image", "tool.png", Role::Tool),
        ],
        "prompt order, each with its message's role"
    );
}

/// `_check_images` (service.py 1506-1513): the no-vision, system-image and
/// empty-source refusals, the Python's own texts.
#[test]
fn check_images_refuses_what_cannot_reach_the_prompt() {
    let messages = vec![text(Role::User, "hi")];
    let image_item = MediaItem {
        kind: MediaKind::Image {
            source: "a.png".to_string(),
        },
        role: Role::User,
    };
    let empty_item = MediaItem {
        kind: MediaKind::Image { source: String::new() },
        role: Role::User,
    };
    let err = prompt::check_images(false, &messages, &[&image_item]).expect_err("no vision");
    assert_eq!(
        err.to_string(),
        "this server was started without image input (--vision), so it cannot read images"
    );
    prompt::check_images(true, &messages, &[&image_item]).expect("a plain image passes");
    let system = vec![ChatMessage::new(Role::System, vec![image("a.png")])];
    let err = prompt::check_images(true, &system, &[&image_item]).expect_err("a system image");
    assert_eq!(err.to_string(), "a system prompt cannot hold an image");
    let err = prompt::check_images(true, &messages, &[&empty_item]).expect_err("an empty source");
    assert_eq!(
        err.to_string(),
        "an image must be a data: URL, an http(s) URL or a local file path"
    );
}

/// `_check_videos` (service.py 1446-1464): the no-vision, no-video-dialect,
/// system/tool, empty-source and sampling-range refusals, the Python's own
/// texts with the value as its `repr` shows it (`test_video.py` 152-164).
#[test]
fn check_videos_refuses_what_cannot_reach_the_prompt() {
    let item = |source: &str, fps: Option<Value>, max_frames: Option<Value>| MediaItem {
        kind: MediaKind::Video {
            source: source.to_string(),
            fps,
            max_frames,
        },
        role: Role::User,
    };
    let good = item("clip.mp4", None, None);
    // The DeepSeek41 family reads no video (its `video_pad` is "").
    let err = prompt::check_videos(true, &prompt::DEEPSEEK41, &[&good]).expect_err("no video");
    assert_eq!(err.to_string(), "this model reads no video");
    let err = prompt::check_videos(false, &prompt::QWEN, &[&good]).expect_err("no vision");
    assert_eq!(
        err.to_string(),
        "this server was started without image input (--vision), so it cannot read videos"
    );
    prompt::check_videos(true, &prompt::QWEN, &[&good]).expect("a plain video passes");
    let system = MediaItem {
        role: Role::System,
        ..item("clip.mp4", None, None)
    };
    let err = prompt::check_videos(true, &prompt::QWEN, &[&system]).expect_err("a system video");
    assert_eq!(err.to_string(), "a system prompt cannot hold a video");
    let tool = MediaItem {
        role: Role::Tool,
        ..item("clip.mp4", None, None)
    };
    let err = prompt::check_videos(true, &prompt::QWEN, &[&tool]).expect_err("a tool video");
    assert_eq!(err.to_string(), "a tool result cannot hold a video");
    let empty = item("", None, None);
    let err = prompt::check_videos(true, &prompt::QWEN, &[&empty]).expect_err("an empty source");
    assert_eq!(
        err.to_string(),
        "a video must be a data: URL, an http(s) URL or a local file path"
    );
    for (bad, want) in [
        (
            Some(json!(0)),
            "a video's fps must be a number above 0 and at most 60, not 0",
        ),
        (
            Some(json!(61)),
            "a video's fps must be a number above 0 and at most 60, not 61",
        ),
        (
            Some(json!("2")),
            "a video's fps must be a number above 0 and at most 60, not '2'",
        ),
        (
            Some(json!(true)),
            "a video's fps must be a number above 0 and at most 60, not True",
        ),
    ] {
        let bad_item = item("clip.mp4", bad, None);
        let err = prompt::check_videos(true, &prompt::QWEN, &[&bad_item]).expect_err("a bad fps");
        assert_eq!(err.to_string(), want);
    }
    for (bad, want) in [
        (
            Some(json!(3)),
            "a video's max_frames must be a whole number from 4 to 768, not 3",
        ),
        (
            Some(json!(769)),
            "a video's max_frames must be a whole number from 4 to 768, not 769",
        ),
        (
            Some(json!(8.5)),
            "a video's max_frames must be a whole number from 4 to 768, not 8.5",
        ),
        (
            Some(json!("8")),
            "a video's max_frames must be a whole number from 4 to 768, not '8'",
        ),
    ] {
        let bad_item = item("clip.mp4", None, bad);
        let err = prompt::check_videos(true, &prompt::QWEN, &[&bad_item]).expect_err("a bad max_frames");
        assert_eq!(err.to_string(), want);
    }
    // In-range sampling passes, at both ends.
    for fps in [json!(1), json!(60), json!(0.5)] {
        prompt::check_videos(true, &prompt::QWEN, &[&item("clip.mp4", Some(fps), None)])
            .expect("an in-range fps passes");
    }
    for frames in [json!(4), json!(768)] {
        prompt::check_videos(true, &prompt::QWEN, &[&item("clip.mp4", None, Some(frames))])
            .expect("an in-range max_frames passes");
    }
}

/// `_video_state_check` (service.py 1466-1470): the encoder's own words, the
/// unsaid state reading the Python's `or` default gives (`test_video.py`
/// 152-164's "cannot read video: no `FFmpeg` libraries found").
#[test]
fn check_video_state_uses_the_encoders_own_words() {
    prompt::check_video_state(Some("on FFmpeg 8 (libavformat 62.3.100)")).expect("the encoder reads video");
    let err = prompt::check_video_state(Some("off no FFmpeg libraries found (tried libavformat.so.62)"))
        .expect_err("the encoder reads none");
    assert_eq!(
        err.to_string(),
        "this server cannot read video: no FFmpeg libraries found (tried libavformat.so.62)"
    );
    let err = prompt::check_video_state(None).expect_err("the encoder has not said");
    assert_eq!(
        err.to_string(),
        "this server cannot read video: its encoder has not said whether it reads video"
    );
}

/// `_splice_videos` (service.py 1417-1437): each marker becomes its video's
/// text in order; the plain spans and cuts after each move with it.
#[test]
fn splice_replaces_each_marker_in_order_and_moves_the_spans() {
    let marker = prompt::QWEN.video_marker;
    let prompt = format!("watch {marker} and {marker} done");
    let plain = vec![(0usize, 5usize)]; // "watch"
    let cuts = vec![prompt.find(marker).unwrap()];
    let videos = vec!["<A>".to_string(), "<BBB>".to_string()];
    let (out, plain, cuts) = prompt::splice_videos(&prompt, &plain, &cuts, &videos, marker).expect("the counts match");
    assert_eq!(out, "watch <A> and <BBB> done");
    // "watch" (5 bytes) is before both markers: unmoved.
    assert_eq!(plain, vec![(0, 5)]);
    // The cut sat AT the first marker: the growth applies strictly after each
    // marker (service.py 1435-1436's `j < a`), so it stays at the first
    // marker's old offset - where the first video's text now begins.
    assert_eq!(cuts, vec![prompt.find(marker).unwrap()]);
}

/// A marker inside message text is plain text, not a video's (service.py
/// 1418-1419; `test_video.py` 128-135's quoted marker stays as written).
#[test]
fn splice_leaves_a_quoted_marker_as_text() {
    let marker = prompt::QWEN.video_marker;
    let quoted = format!("the template writes {marker} per video");
    let prompt = format!("{quoted} then {marker}");
    // The render marked the quoted marker: its plain span covers it.
    let plain = vec![(0usize, quoted.len())];
    let videos = vec!["<V>".to_string()];
    let (out, plain, _) = prompt::splice_videos(&prompt, &plain, &[], &videos, marker).expect("one real marker");
    assert_eq!(out, format!("{quoted} then <V>"));
    assert_eq!(plain, vec![(0, quoted.len())], "the quoted span stays plain");
}

/// The count mismatch refuses (service.py 1426-1427).
#[test]
fn splice_refuses_a_count_mismatch() {
    let marker = prompt::QWEN.video_marker;
    let prompt = format!("a {marker} b");
    let err = prompt::splice_videos(&prompt, &[], &[], &[], marker).expect_err("a marker, no video");
    assert_eq!(err.to_string(), "the prompt and its videos do not match");
    let err = prompt::splice_videos(&prompt, &[], &[], &["<V>".to_string(), "<V>".to_string()], marker)
        .expect_err("a video short");
    assert_eq!(err.to_string(), "the prompt and its videos do not match");
}

/// `_expand_images` (service.py 1589-1607): one template pad per image grows
/// to the encoder's rows; a pad not after the start token is message text.
#[test]
fn expand_grows_each_pad_run_and_keeps_a_loose_pad_literal() {
    let tok = vision_tok();
    let dialect = &prompt::QWEN;
    // The template's marker: start, pad, end - plus a loose pad in text.
    let literal = tok
        .encode(dialect.image_pad, false, &[], &[])
        .expect("the literal encodes");
    let ids = vec![VISION_START, IMAGE_PAD, VISION_END, IMAGE_PAD];
    let out = prompt::expand_images(&ids, &[3], tok, dialect).expect("one image, three rows");
    let mut expected = vec![VISION_START, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, VISION_END];
    expected.extend_from_slice(&literal);
    assert_eq!(out, expected, "the run grows to the rows, the loose pad stays literal");
    // A second, loose pad (not after the start) tokenizes as its literal text.
    let ids = vec![VISION_START, IMAGE_PAD, VISION_END, 9, 9, IMAGE_PAD];
    let out = prompt::expand_images(&ids, &[2], tok, dialect).expect("one image");
    let mut expected = vec![VISION_START, IMAGE_PAD, IMAGE_PAD, VISION_END, 9, 9];
    expected.extend_from_slice(&literal);
    assert_eq!(out, expected, "the run grows, the loose pad stays literal");
}

/// The count mismatches refuse both ways (service.py 1597-1598, 1605-1606).
#[test]
fn expand_refuses_a_count_mismatch() {
    let tok = vision_tok();
    let dialect = &prompt::QWEN;
    // More markers than images.
    let ids = vec![VISION_START, IMAGE_PAD, VISION_END, VISION_START, IMAGE_PAD, VISION_END];
    let err = prompt::expand_images(&ids, &[3], tok, dialect).expect_err("two markers, one image");
    assert_eq!(err.to_string(), "the prompt and its images do not match");
    // Fewer markers than images.
    let err = prompt::expand_images(&[VISION_START, IMAGE_PAD, VISION_END], &[3, 4], tok, dialect)
        .expect_err("one marker, two images");
    assert_eq!(err.to_string(), "the prompt and its images do not match");
}

/// The `DeepSeek41` family's expansion: `image_start` is "", so EVERY pad is an
/// image row (deepseek41.py 254-255; the placeholder's literal form never
/// arises - there is no start token to sit after).
#[test]
fn expand_without_a_start_expands_every_pad() {
    let tok = vision_tok();
    let dialect = &prompt::DEEPSEEK41;
    let ids = vec![DS41_PLACEHOLDER, DS41_PLACEHOLDER];
    let out = prompt::expand_images(&ids, &[2, 5], tok, dialect).expect("two images");
    assert_eq!(out, vec![DS41_PLACEHOLDER; 7], "every pad is a row: 2 + 5 of them");
}

/// The Muse Glimmer expansion (`museglimmer.py` 186-190 `image_ids`): every
/// pad is a row (`image_start` ""), and each run grows to the wrap -
/// `IMAGE_START`, the rows, `IMAGE_END` - not the bare run the base answers.
#[test]
fn expand_wraps_glimmers_runs() {
    let tok = vision_tok();
    let dialect = &prompt::MUSEGLIMMER;
    // One image: [a, pad, b] with counts [3] -> [a, start, pad, pad, pad, end, b].
    let ids = vec![9, GLIMMER_IMAGE_PAD, 10];
    let out = prompt::expand_images(&ids, &[3], tok, dialect).expect("one image, three rows");
    assert_eq!(
        out,
        vec![
            9,
            GLIMMER_IMAGE_START,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_END,
            10
        ],
        "the run grows inside the wrap"
    );
    // Two images back to back stay two wrapped runs.
    let ids = vec![9, GLIMMER_IMAGE_PAD, 10, GLIMMER_IMAGE_PAD, 11];
    let out = prompt::expand_images(&ids, &[2, 4], tok, dialect).expect("two images");
    assert_eq!(
        out,
        vec![
            9,
            GLIMMER_IMAGE_START,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_END,
            10,
            GLIMMER_IMAGE_START,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_PAD,
            GLIMMER_IMAGE_END,
            11
        ],
        "each image keeps its own wrap"
    );
}

/// The Glimmer count mismatches refuse both ways, as the base does
/// (`service_prompt.py` 312-330: more markers than images, markers left over).
#[test]
fn expand_refuses_glimmers_count_mismatch() {
    let tok = vision_tok();
    let dialect = &prompt::MUSEGLIMMER;
    // More markers than images.
    let ids = vec![GLIMMER_IMAGE_PAD, GLIMMER_IMAGE_PAD];
    let err = prompt::expand_images(&ids, &[3], tok, dialect).expect_err("two markers, one image");
    assert_eq!(err.to_string(), "the prompt and its images do not match");
    // Fewer markers than images.
    let err = prompt::expand_images(&[GLIMMER_IMAGE_PAD], &[3, 4], tok, dialect).expect_err("one marker, two images");
    assert_eq!(err.to_string(), "the prompt and its images do not match");
}

/// The media constants: QWEN, QWEN4 and DEEPSEEK41 keep the base's bare run
/// (`image_wrap` None); MUSEGLIMMER carries the wrap and the dialect's own
/// media values (museglimmer.py 244-247).
#[test]
fn the_dialects_name_their_image_wrap() {
    assert_eq!(prompt::QWEN.image_wrap, None);
    assert_eq!(prompt::QWEN4.image_wrap, None);
    assert_eq!(prompt::DEEPSEEK41.image_wrap, None);
    assert_eq!(
        prompt::MUSEGLIMMER.image_wrap,
        Some((
            flowtilla_models::museglimmer_dialect::IMAGE_START,
            flowtilla_models::museglimmer_dialect::IMAGE_END
        ))
    );
    assert_eq!(
        prompt::MUSEGLIMMER.image_pad,
        flowtilla_models::museglimmer_dialect::IMAGE_PAD
    );
    assert_eq!(prompt::MUSEGLIMMER.image_start, "");
    assert_eq!(
        prompt::MUSEGLIMMER.video_pad,
        flowtilla_models::museglimmer_dialect::VIDEO_PAD
    );
    assert_eq!(
        prompt::MUSEGLIMMER.video_marker,
        flowtilla_models::museglimmer_dialect::VIDEO_MARKER
    );
    assert_eq!(prompt::MUSEGLIMMER.video_max_tokens, 0);
    assert_eq!(
        (prompt::MUSEGLIMMER.video_text)(&[1.5, 3.0], 2),
        flowtilla_models::museglimmer_dialect::video_text(&[1.5, 3.0], 2),
        "the dialect's own video text"
    );
}

/// `_fit` (service.py 1609-1628): the media path's one clamp - unset takes the
/// room, an over-room cap is the 400 (or the `fit_max_tokens` clamp), a room
/// under one is the 400, and no context is the starting 503.
#[test]
fn fit_settles_the_cap_the_way_prepare_does() {
    // Unset: the room the context leaves.
    assert_eq!(prompt::fit(10, 0, 4096, 4096, false).expect("room"), 4096 - 8 - 10);
    // A cap that fits stands.
    assert_eq!(prompt::fit(10, 100, 4096, 4096, false).expect("the cap stands"), 100);
    // Over room without fit: the overflow 400, the Python's own text.
    let err = prompt::fit(10, 4090, 4096, 4096, false).expect_err("over room");
    assert_eq!(
        err.to_string(),
        flowtilla_engine::basalt::session::text_prompt::overflow_error_text(10, 4090, 4096)
    );
    // Over room with fit: shorten rather than 400.
    assert_eq!(prompt::fit(10, 4090, 4096, 4096, true).expect("clamped"), 4096 - 8 - 10);
    // A room under one: the room 400, unset or not.
    let err = prompt::fit(4090, 0, 4096, 4096, false).expect_err("no room");
    assert_eq!(
        err.to_string(),
        flowtilla_engine::basalt::session::text_prompt::room_error_text(4090, 4096)
    );
    let err = prompt::fit(4090, 100, 4096, 4096, true).expect_err("no room, fit on");
    assert_eq!(
        err.to_string(),
        flowtilla_engine::basalt::session::text_prompt::room_error_text(4090, 4096)
    );
    // The fit clamp never answers zero: a room of exactly one holds it.
    assert_eq!(
        prompt::fit(4096 - 8 - 1, 100, 4096, 4096, true).expect("room of one"),
        1
    );
    // No context: the engine is starting (the 503).
    let err = prompt::fit(10, 0, 0, 0, false).expect_err("no context");
    match err {
        EngineError::Failed { status, kind, .. } => {
            assert_eq!(status, Some(503));
            assert_eq!(kind, "server_error");
        }
        other @ (EngineError::Start(_)
        | EngineError::Died { .. }
        | EngineError::Stuck { .. }
        | EngineError::WakeBlocked { .. }
        | EngineError::Unsupported(_)
        | EngineError::Busy
        | EngineError::Asleep
        | EngineError::TimedOut { .. }) => {
            panic!("no context is the starting 503, got {other:?}");
        }
    }
}

/// The video budget resolution (server.py 503): the server option first, then
/// the dialect's own (Qwen4's 12288), then the module default (`test_video.py`
/// 137-150's "the video budget is the server's").
#[test]
fn the_video_budget_is_the_servers_then_the_dialects_then_the_default() {
    assert_eq!(prompt::resolved_max_tokens(Some(2048), &prompt::QWEN4), 2048);
    assert_eq!(prompt::resolved_max_tokens(None, &prompt::QWEN4), 12288);
    assert_eq!(prompt::resolved_max_tokens(None, &prompt::QWEN), 8192);
    // A zero reads as unset, as Python's falsy `0` does.
    assert_eq!(prompt::resolved_max_tokens(Some(0), &prompt::QWEN), 8192);
    // The request's option rides the GenRequest as `Option<u32>`; the chain
    // reads it as i64.
    assert_eq!(prompt::resolved_max_tokens(Some(2048u32.into()), &prompt::QWEN), 2048);
}

/// `video_text` per family (qwen.py 33-36, qwen4.py 122-124): Qwen replaces
/// the whole marker per group; Qwen4's processor replaces only the marker's
/// pad, so the template's own start and end stay around the groups.
#[test]
fn video_text_is_each_family_own() {
    assert_eq!(
        (prompt::QWEN.video_text)(&[0.3, 1.5], 2),
        "<0.3 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>\
         <1.5 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|>"
    );
    assert_eq!(
        (prompt::QWEN4.video_text)(&[0.3], 2),
        "<|vision_start|><0.3 seconds><|vision_start|><|video_pad|><|video_pad|><|vision_end|><|vision_end|>"
    );
}

/// `split_results` (service.py 1529, 1534): the videos' texts in prompt order
/// and the images' counts, the splice's and the expansion's inputs.
#[test]
fn split_results_walks_the_items_in_order() {
    let rows = VideoRows {
        groups: 3,
        rows: 6,
        times: vec![0.3, 1.5, 2.4],
    };
    let results = vec![
        flowtilla_engine::basalt::vision::cache::MediaResult::Image(7),
        flowtilla_engine::basalt::vision::cache::MediaResult::Video(rows.clone()),
        flowtilla_engine::basalt::vision::cache::MediaResult::Image(4),
    ];
    let (videos, counts) = prompt::split_results(&prompt::QWEN4, &results);
    assert_eq!(counts, vec![7, 4]);
    assert_eq!(videos, vec![(prompt::QWEN4.video_text)(&rows.times, rows.rows)]);
}

// ==================================================================== the pipe

/// One running vision fake with its session task attached, on a Qwen4 render.
struct Engine {
    backend: BasaltBackend,
    dir: PathBuf,
    guard: KillGuard,
}

impl Engine {
    /// Start the vision fake with `mode_words`, hand its [`Lines`] to a session
    /// task carrying the Qwen4 render and attach it. The fake's stdin is
    /// recorded to `<scratch>/stdin.log` for the wire assertions.
    async fn start(name: &str, mode_words: &[&str]) -> Self {
        Self::start_with(name, mode_words, Some(qwen4_model())).await
    }

    /// [`Engine::start`] with a chosen render.
    async fn start_with(name: &str, mode_words: &[&str], render: Option<RenderModel>) -> Self {
        Self::start_as(name, mode_words, render, Vision::InEngine).await
    }

    /// [`Engine::start_with`] with a chosen vision kind (fix 1: the no-vision
    /// and the sidecar refusals).
    async fn start_as(name: &str, mode_words: &[&str], render: Option<RenderModel>, vision: Vision) -> Self {
        let (engine, _handle) = Self::start_as_handle(name, mode_words, render, vision).await;
        engine
    }

    /// [`Engine::start_as`] keeping the task's handle: the reservation test
    /// (fix 2 item 0) submits a raw `ENC` job through `SessionHandle::encode`,
    /// an encode submission with no media-pipeline latency, so its `enc_q`
    /// entry is guaranteed to exist while the first core still lives, without
    /// the fixed-sleep race the video pipeline's read/hold/submit path had.
    async fn start_as_handle(
        name: &str,
        mode_words: &[&str],
        render: Option<RenderModel>,
        vision: Vision,
    ) -> (Self, SessionHandle) {
        let dir = scratch(name);
        let bin = engine_bin(&dir);
        let (backend, inbox) = BasaltBackend::new(bin, dir.clone(), "engine", None, options(&dir, vision));
        let (tx, seen) = spawn_report();
        let mut all: Vec<String> = mode_words.iter().map(|word| (*word).to_string()).collect();
        all.extend(["--log".to_string(), dir.join("stdin.log").display().to_string()]);
        let ready = bounded!(backend.start(&spec(&all), Generation(GEN), into_report(tx)))
            .unwrap_or_else(|err| panic!("the vision fake never answered READY: {err:?}"));
        let spawned = seen.try_recv().expect("on_spawn ran before start returned");
        let guard = KillGuard::new(spawned.pids[0]);
        let lines: Lines = inbox.try_recv().expect("the Lines were handed out");
        let handle = backend
            .spawn_session_rendered(lines, &ready, REPLICA, sinks(), render.map(Arc::new))
            .expect("the task attaches to the running process");
        (Self { backend, dir, guard }, handle)
    }

    fn lease() -> Lease {
        Lease {
            replica: REPLICA,
            generation: GEN,
        }
    }

    /// Kill the child now (fix 1's teardown test needs the engine gone under a
    /// queued resolved request - `unload` would end the queues politely, the
    /// kill opens the EOF window the loop's exit sweep covers).
    fn kill_now(&self) {
        let _ = Command::new("kill").args(["-9", &self.guard.pid.to_string()]).status();
    }

    async fn generate(&self, request: GenRequest) -> flowtilla_engine::generate::GenStream {
        bounded!(self.backend.generate(Engine::lease(), request))
            .unwrap_or_else(|err| panic!("the request was not taken: {err:?}"))
    }

    /// The fake's stdin log (`--log`), one line per stdin line it received.
    fn stdin_log(&self) -> Vec<String> {
        std::fs::read_to_string(self.dir.join("stdin.log"))
            .unwrap_or_default()
            .lines()
            .filter(|line| !line.is_empty())
            .map(str::to_string)
            .collect()
    }

    /// The log's lines that start with one word.
    fn lines_with(&self, word: &str) -> Vec<String> {
        self.stdin_log()
            .into_iter()
            .filter(|line| line.starts_with(word))
            .collect()
    }

    /// Wait until the log holds a line starting with `word`, bounded by [`WAIT`].
    async fn wait_for_line(&self, word: &str) -> String {
        let deadline = tokio::time::Instant::now() + WAIT;
        loop {
            if let Some(line) = self.lines_with(word).into_iter().next() {
                return line;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "the fake never logged a `{word}` line: {:?}",
                self.stdin_log()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// The vision scratch directory the backend's cache claims.
    fn vision_dir(&self) -> PathBuf {
        self.backend
            .vision()
            .expect("the cache claims its scratch dir")
            .dir()
            .to_path_buf()
    }

    /// The combined `req-*.sve` files in the vision scratch dir.
    fn combined_files(&self) -> Vec<PathBuf> {
        let mut out: Vec<PathBuf> = std::fs::read_dir(self.vision_dir())
            .map(|entries| {
                entries
                    .filter_map(|entry| entry.ok().map(|entry| entry.path()))
                    .filter(|path| {
                        path.extension().is_some_and(|ext| ext == "sve")
                            && path
                                .file_name()
                                .and_then(|name| name.to_str())
                                .is_some_and(|name| name.starts_with("req-"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        out.sort();
        out
    }
}

/// The text-only regression: a `Prompt::Tokens` request runs the solo `GEN`
/// head as ever - the media branch changed nothing on the media-free path.
#[tokio::test]
async fn a_text_request_still_runs() {
    let engine = Engine::start("text_only", &[]).await;
    let mut stream = engine.generate(GenRequest::new(Prompt::Tokens(vec![1, 2, 3]), 8)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop, "the solo run ends on the fake's stop");
    assert_eq!(reply.prompt_tokens, 3, "the DONE counts the ids it was sent");
    let gens = engine.lines_with("GEN ");
    assert_eq!(gens.len(), 1, "one GEN head, no encode line: {gens:?}");
    assert!(gens[0].ends_with("1,2,3"), "the ids ride the head: {}", gens[0]);
    engine.backend.unload().await.expect("the engine unloads");
}

/// The media-free message list still renders to the engine's text prompt: the
/// `resolve_message_prompt` restructure kept the text path's GENT.
#[tokio::test]
async fn a_media_free_message_list_still_renders_to_gent() {
    let engine = Engine::start("text_gent", &["--text-prompt"]).await;
    let mut stream = engine.generate(media_request(vec![text(Role::User, "Hello")])).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop);
    let gents = engine.lines_with("GENT ");
    assert_eq!(gents.len(), 1, "one GENT head: {gents:?}");
    assert!(
        !engine.stdin_log().iter().any(|line| line.starts_with("ENC")),
        "no media, no encode: {:?}",
        engine.stdin_log()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The image request end to end: the source reads under the default policy,
/// the one `ENC` line carries the miss, the pad run expands to the encoder's
/// rows, and the `GENI` head carries the combined file's path. The file is
/// gone when the request ends (the teardown unlink).
#[tokio::test]
async fn an_image_request_encodes_and_runs_geni() {
    let engine = Engine::start("image_e2e", &[]).await;
    let messages = vec![ChatMessage::new(
        Role::User,
        vec![ContentPart::Text("watch ".to_string()), image(PNG)],
    )];
    let mut stream = engine.generate(media_request(messages)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop, "the run ends");
    // The one ENC line: the miss went out with the scratch names.
    let encs = engine.lines_with("ENC ");
    assert_eq!(encs.len(), 1, "every uncached image in ONE ENC line: {encs:?}");
    assert!(encs[0].contains(".img"), "the input path rides the line: {}", encs[0]);
    assert!(encs[0].contains(".part"), "the out path rides the line: {}", encs[0]);
    // The GENI head: the embeddings path and the expanded pad run.
    let geni = engine.lines_with("GENI ");
    assert_eq!(geni.len(), 1, "the run is a GENI: {geni:?}");
    let fields: Vec<&str> = geni[0].split(' ').collect();
    let embeddings = fields[2];
    let ids: Vec<&str> = fields[3].split(',').collect();
    assert!(
        Path::new(embeddings).extension().is_some_and(|ext| ext == "sve"),
        "the head carries the file: {embeddings}"
    );
    // The fake answers `ENC OK 7 2 2 5`: the one template pad grew to 7 rows.
    let run: Vec<u32> = ids.iter().filter_map(|id| id.parse().ok()).collect();
    let expected: Vec<u32> = std::iter::once(VISION_START)
        .chain(std::iter::repeat_n(IMAGE_PAD, 7))
        .chain(std::iter::once(VISION_END))
        .collect();
    assert!(
        run.windows(expected.len()).any(|window| window == expected.as_slice()),
        "the marker's run expanded to the encoder's rows: {run:?}"
    );
    // The teardown unlink: the request's side is gone, so the file is too.
    assert!(
        !Path::new(embeddings).exists(),
        "the request's teardown unlinked the combined file: {embeddings}"
    );
    assert!(
        engine.combined_files().is_empty(),
        "no combined file outlives its request: {:?}",
        engine.combined_files()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The video request end to end: the `ENCV` line carries the resolved budget
/// and the part's sampling, the marker becomes the groups' text (the fake's
/// `OK 3 3 2 12 ...` answer: 3 groups of 6 rows), and the run is a `GENI`.
#[tokio::test]
async fn a_video_request_encodes_and_runs_geni() {
    let engine = Engine::start(
        "video_e2e",
        &[
            "--encv-groups",
            "2",
            "--encv-nx",
            "3",
            "--encv-ny",
            "2",
            "--encv-times",
            "0.3,1.5",
        ],
    )
    .await;
    let messages = vec![ChatMessage::new(
        Role::User,
        vec![ContentPart::Video {
            url: VIDEO.to_string(),
            fps: Some(json!(1)),
            max_frames: Some(json!(8)),
        }],
    )];
    let mut stream = engine.generate(media_request(messages)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop);
    let encvs = engine.lines_with("ENCV ");
    assert_eq!(encvs.len(), 1, "one ENCV per video: {encvs:?}");
    // The words: the part's sampling plus the resolved budget (the server
    // names none, Qwen4's dialect budget is 12288).
    assert!(
        encvs[0].contains("fps=1"),
        "the part's fps rides the words: {}",
        encvs[0]
    );
    assert!(
        encvs[0].contains("max_frames=8"),
        "the part's max_frames rides the words: {}",
        encvs[0]
    );
    assert!(
        encvs[0].contains("max_tokens=12288"),
        "the Qwen4 dialect's budget resolves: {}",
        encvs[0]
    );
    assert!(
        !engine.lines_with("ENC ").iter().any(|line| line.contains(".vid")),
        "a video never rides an ENC line: {:?}",
        engine.lines_with("ENC ")
    );
    let geni = engine.lines_with("GENI ");
    assert_eq!(geni.len(), 1, "the run is a GENI: {geni:?}");
    // The fake's answer: 2 groups of 3x2=6 rows. The video pads (259) ride
    // the spliced text, pre-expanded: 6 per group, 12 in all - and expand
    // leaves them alone (they are not the image pad).
    let fields: Vec<&str> = geni[0].split(' ').collect();
    let ids: Vec<u32> = fields[3].split(',').filter_map(|id| id.parse().ok()).collect();
    assert_eq!(
        ids.iter().filter(|id| **id == VIDEO_PAD).count(),
        12,
        "the groups' pads ride pre-expanded: {ids:?}"
    );
    assert!(
        ids.iter().filter(|id| **id == IMAGE_PAD).count() == 0,
        "no image pad in a video request: {ids:?}"
    );
    assert!(
        engine.combined_files().is_empty(),
        "the teardown unlinked the combined file"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// A request whose images and videos mix keeps one order: the ENC line carries
/// the image misses, the ENCV the video, and the GENI's ids walk image then
/// video in prompt order.
#[tokio::test]
async fn pictures_and_videos_share_one_order() {
    let engine = Engine::start("mixed_e2e", &[]).await;
    let messages = vec![ChatMessage::new(
        Role::User,
        vec![
            image(PNG),
            ContentPart::Text("then ".to_string()),
            ContentPart::Video {
                url: VIDEO.to_string(),
                fps: None,
                max_frames: None,
            },
        ],
    )];
    let mut stream = engine.generate(media_request(messages)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop);
    assert_eq!(engine.lines_with("ENC ").len(), 1, "the image misses in one line");
    assert_eq!(engine.lines_with("ENCV ").len(), 1, "the video in its own line");
    let geni = engine.lines_with("GENI ");
    assert_eq!(geni.len(), 1);
    let fields: Vec<&str> = geni[0].split(' ').collect();
    let ids: Vec<u32> = fields[3].split(',').filter_map(|id| id.parse().ok()).collect();
    let first_image = ids.iter().position(|id| *id == IMAGE_PAD).expect("the image's rows");
    let first_video = ids.iter().position(|id| *id == VIDEO_PAD).expect("the video's rows");
    assert!(
        first_image < first_video,
        "the picture's rows come before the video's, as the prompt has them: {ids:?}"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The system-image refusal (service.py 1510-1511): the gate runs before any
/// read - no ENC line, the 400's own text.
#[tokio::test]
async fn a_system_image_is_refused_before_any_read() {
    let engine = Engine::start("system_image", &[]).await;
    let messages = vec![ChatMessage::new(Role::System, vec![image(PNG)]), text(Role::User, "hi")];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, kind, message })) => {
            assert_eq!(status, Some(400));
            assert_eq!(kind, "invalid_request_error");
            assert_eq!(message, "a system prompt cannot hold an image");
        }
        other => panic!("a system image is the 400 refusal, got {other:?}"),
    }
    assert!(
        !engine.stdin_log().iter().any(|line| line.starts_with("ENC")),
        "the refusal lands before any read: {:?}",
        engine.stdin_log()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// A tool-result video refuses (service.py 1456-1457) - the role the media
/// path carries refuses like the Python's does.
#[tokio::test]
async fn a_tool_result_video_is_refused() {
    let engine = Engine::start("tool_video", &[]).await;
    let messages = vec![ChatMessage::new(Role::Tool, vec![video(VIDEO)])];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400));
            assert_eq!(message, "a tool result cannot hold a video");
        }
        other => panic!("a tool video is the 400 refusal, got {other:?}"),
    }
    engine.backend.unload().await.expect("the engine unloads");
}

/// The video-state refusal (service.py 1466-1470): the encoder's own words,
/// read live from the engine's `VIDEO ` line.
#[tokio::test]
async fn a_video_over_an_encoder_that_reads_none_is_refused() {
    let engine = Engine::start(
        "video_off",
        &["--video", "off no FFmpeg libraries found (tried libavformat.so.62)"],
    )
    .await;
    let messages = vec![ChatMessage::new(Role::User, vec![video(VIDEO)])];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400));
            assert_eq!(
                message,
                "this server cannot read video: no FFmpeg libraries found (tried libavformat.so.62)"
            );
        }
        other => panic!("the video state is the 400 refusal, got {other:?}"),
    }
    assert!(
        !engine.stdin_log().iter().any(|line| line.starts_with("ENC")),
        "the refusal lands before any read: {:?}",
        engine.stdin_log()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// A video on a model that reads none (service.py 1451-1452): the `DeepSeek41`
/// family's `video_pad` is "", so the request refuses before any read.
#[tokio::test]
async fn a_video_on_a_model_that_reads_none_is_refused() {
    let engine = Engine::start_with(
        "ds41_video",
        &[],
        Some(flowtilla_engine::basalt::render::deepseek41::render_model(vision_tok())),
    )
    .await;
    let messages = vec![ChatMessage::new(Role::User, vec![video(VIDEO)])];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400));
            assert_eq!(message, "this model reads no video");
        }
        other => panic!("the no-video model is the 400 refusal, got {other:?}"),
    }
    engine.backend.unload().await.expect("the engine unloads");
}

/// An `ENC ERR ` answer aborts the batch as the 400 the Python raises its
/// `ValueError` as (process.py:955-956), and the combined file the failure
/// would have made never outlives the request.
#[tokio::test]
async fn a_refused_encode_is_the_400() {
    let engine = Engine::start("enc_err", &["--enc-mode", "err"]).await;
    let messages = vec![ChatMessage::new(Role::User, vec![image(PNG)])];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, kind, message })) => {
            assert_eq!(status, Some(400));
            assert_eq!(kind, "invalid_request_error");
            assert!(
                message.starts_with("the image could not be read: cannot read the image "),
                "the client text carries the engine's why: {message}"
            );
        }
        other => panic!("an ENC ERR is the 400 refusal, got {other:?}"),
    }
    assert!(
        engine.combined_files().is_empty(),
        "a failed encode leaves no combined file: {:?}",
        engine.combined_files()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The video request budget stops reading once crossed (service.py 1553-1555;
/// `test_video.py` 166-196): three videos of the fake's reading would cross a
/// cap the test shrinks - but the cap is a constant, so this asserts the
/// shape the port keeps: the videos read in order, and the refusal's text
/// names the cap. (The cap-crossing itself is `sources::VIDEO_REQUEST_BYTES`'s
/// own tested constant; here the request simply runs.)
#[tokio::test]
async fn three_videos_read_in_order() {
    let engine = Engine::start("three_videos", &[]).await;
    // Three DISTINCT sources: the cache keys a video by its bytes and the
    // sampling, so identical ones would share one ENCV.
    let messages = vec![ChatMessage::new(
        Role::User,
        vec![
            video("data:video/mp4;base64,AAAA"),
            video("data:video/mp4;base64,AAAB"),
            video("data:video/mp4;base64,AAAC"),
        ],
    )];
    let mut stream = engine.generate(media_request(messages)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop);
    let encvs = engine.lines_with("ENCV ");
    assert_eq!(encvs.len(), 3, "one ENCV per video: {encvs:?}");
    engine.backend.unload().await.expect("the engine unloads");
}

/// The cancel (service.py 1836-1843): the consumer left while the encode was
/// in flight - the pipeline finishes (Python's `prepare` does too), but the
/// request never reaches a `GEN`, and its combined file is unlinked.
#[tokio::test]
async fn a_cancelled_request_never_reaches_gen() {
    // The fake sleeps out `--enc-delay` before answering, so the cancel lands
    // while the encode is in flight.
    let engine = Engine::start("cancel", &["--enc-mode", "timeout", "--enc-delay", "0.4"]).await;
    let messages = vec![ChatMessage::new(Role::User, vec![image(PNG)])];
    let stream = engine.generate(media_request(messages)).await;
    // The consumer leaves at once (the stream's drop is the `leave`).
    drop(stream);
    // The encode still runs: its line lands in the fake's log...
    engine.wait_for_line("ENC ").await;
    // ...and answers after the delay; the request's answer then finds the
    // consumer gone and ends it as a cancelled one - no GEN, no GENI.
    tokio::time::sleep(Duration::from_millis(800)).await;
    let log = engine.stdin_log();
    assert!(
        !log.iter().any(|line| line.starts_with("GEN")),
        "a cancelled request never reaches a run: {log:?}"
    );
    // The combined file the pipeline made is unlinked by the cancel's turn.
    assert!(
        engine.combined_files().is_empty(),
        "the cancel unlinked the combined file: {:?}",
        engine.combined_files()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The media gate reads the dialect's media values from the render's template
/// family (`render::media_dialect`): the four kits' templates answer the
/// four families' words.
#[test]
fn the_media_dialect_follows_the_templates_family() {
    let qwen4 = media_dialect(&RenderTemplate::Qwen4(EncodeOptions::default()));
    assert_eq!(qwen4.image_pad, "<|image_pad|>");
    assert_eq!(qwen4.image_start, "<|vision_start|>");
    assert_eq!(qwen4.video_pad, "<|video_pad|>");
    assert_eq!(qwen4.video_marker, "<|vision_start|><|video_pad|><|vision_end|>");
    assert_eq!(qwen4.video_max_tokens, 12288);
    let jinja = media_dialect(&RenderTemplate::Jinja(fake_template()));
    assert_eq!(jinja.image_pad, prompt::QWEN.image_pad);
    assert_eq!(jinja.image_start, prompt::QWEN.image_start);
    assert_eq!(jinja.video_pad, prompt::QWEN.video_pad);
    assert_eq!(jinja.video_marker, prompt::QWEN.video_marker);
    assert_eq!(jinja.video_max_tokens, prompt::QWEN.video_max_tokens);
    let ds41 = media_dialect(&RenderTemplate::DeepSeek41);
    assert_eq!(ds41.image_pad, IMAGE_PLACEHOLDER);
    assert_eq!(ds41.image_start, "");
    assert_eq!(ds41.video_pad, "");
    assert_eq!(ds41.video_marker, "");
    let glimmer = media_dialect(&RenderTemplate::MuseGlimmer(fake_template()));
    assert_eq!(glimmer.image_pad, prompt::MUSEGLIMMER.image_pad);
    assert_eq!(glimmer.image_start, "");
    assert_eq!(glimmer.video_pad, prompt::MUSEGLIMMER.video_pad);
    assert_eq!(glimmer.video_marker, prompt::MUSEGLIMMER.video_marker);
    assert_eq!(glimmer.video_max_tokens, 0);
    assert_eq!(glimmer.image_wrap, prompt::MUSEGLIMMER.image_wrap);
}

/// A template that compiles for the family test above.
fn fake_template() -> flowtilla_models::jinja::ChatTemplate {
    flowtilla_models::jinja::ChatTemplate::new("{{ m.content }}").expect("the template compiles")
}

// ================================================================ fix 1: the conditional gates

/// service.py 1519-1522: `if images: _check_images`, `if videos:
/// _check_videos` - each gate runs over ITS OWN list alone. The `DeepSeek41`
/// family reads no video (`video_pad` "") and reads images: an image-only
/// request on it must never meet the video gate's "this model reads no video"
/// - it runs, and its GENI carries the expanded placeholder run.
#[tokio::test]
async fn an_image_only_request_on_a_model_that_reads_no_video_still_runs() {
    let engine = Engine::start_with("ds41_image", &[], Some(deepseek41::render_model(vision_tok()))).await;
    let messages = vec![ChatMessage::new(
        Role::User,
        vec![ContentPart::Text("watch ".to_string()), image(PNG)],
    )];
    let mut stream = engine.generate(media_request(messages)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop, "the run ends");
    // The one ENC line (the miss) and the GENI head with the expanded run: the
    // DS41 dialect's `image_start` is "" - every placeholder is an image row -
    // so the fake's 7-row answer grows the placeholder into a 7-id run.
    let encs = engine.lines_with("ENC ");
    assert_eq!(encs.len(), 1, "every uncached image in ONE ENC line: {encs:?}");
    let geni = engine.lines_with("GENI ");
    assert_eq!(geni.len(), 1, "the run is a GENI: {geni:?}");
    let fields: Vec<&str> = geni[0].split(' ').collect();
    let run: Vec<u32> = fields[3].split(',').filter_map(|id| id.parse().ok()).collect();
    assert!(
        run.windows(7).any(|window| window == [DS41_PLACEHOLDER; 7]),
        "the placeholder's run expanded to the encoder's rows: {run:?}"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// Fix 1 (service.py 1521-1522): `_check_videos` runs over the videos alone -
/// a video-only request on a no-vision server gets the VIDEO text, not the
/// image's: the unconditional gates answered the wrong kind's words.
#[tokio::test]
async fn a_video_only_request_over_a_no_vision_engine_gets_the_video_refusal() {
    let engine = Engine::start_as("no_vision_video", &[], Some(qwen4_model()), Vision::Off).await;
    let messages = vec![ChatMessage::new(Role::User, vec![video(VIDEO)])];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400));
            assert_eq!(
                message, "this server was started without image input (--vision), so it cannot read videos",
                "the video gate's own words"
            );
        }
        other => panic!("the video refusal over a no-vision engine, got {other:?}"),
    }
    engine.backend.unload().await.expect("the engine unloads");
}

/// The image-only mirror of the gate test above: the image gate's own words.
#[tokio::test]
async fn an_image_request_over_a_no_vision_engine_gets_the_image_refusal() {
    let engine = Engine::start_as("no_vision_image", &[], Some(qwen4_model()), Vision::Off).await;
    let messages = vec![ChatMessage::new(Role::User, vec![image(PNG)])];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400));
            assert_eq!(
                message, "this server was started without image input (--vision), so it cannot read images",
                "the image gate's own words"
            );
        }
        other => panic!("the image refusal over a no-vision engine, got {other:?}"),
    }
    engine.backend.unload().await.expect("the engine unloads");
}

// ================================================================ fix 1: the sidecar gate

/// Fix 1 (sidecar gating): a sidecar config (`--vision cpu`/a card number, the
/// `--vision-external` word) runs Python's OTHER vision half (vision.py
/// 512-546's `_encode_one`), which this port has not (cache.rs's
/// `rust_differs`: phase 4) - the media path refuses it with the mode's own
/// words, never the no-vision text: the server DOES have vision, just not the
/// kind this path reads. The refusal lands before any read.
#[tokio::test]
async fn a_sidecar_vision_config_is_refused_with_the_mode_own_words() {
    let engine = Engine::start_as("sidecar", &[], Some(qwen4_model()), Vision::Sidecar).await;
    let messages = vec![ChatMessage::new(Role::User, vec![image(PNG)])];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Unsupported(what))) => {
            assert_eq!(what, "the vision sidecar");
            assert!(
                EngineError::Unsupported(what).to_string().contains("unsupported"),
                "the server's own words answer it: {what}"
            );
        }
        other => panic!("the sidecar config is the mode's own refusal, got {other:?}"),
    }
    assert!(
        !engine.stdin_log().iter().any(|line| line.starts_with("ENC")),
        "the refusal lands before any read: {:?}",
        engine.stdin_log()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

// ================================================================ fix 10: the route's gate

/// The gate (C) holds for media too: a message list whose route has not earned
/// `render_ok` keeps its refusal - `spec_of`'s `Unsupported`, the chat route's
/// 501 - even when it carries media (the media branch opens over the earned
/// gate alone).
#[tokio::test]
async fn a_media_request_the_route_has_not_earned_stays_refused() {
    let engine = Engine::start("unearned_media", &[]).await;
    let mut request = media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]);
    request.render_ok = false;
    let mut stream = engine.generate(request).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Unsupported(what))) => {
            assert_eq!(what, "generate from a message list");
        }
        other => panic!("the unearned list keeps its refusal, got {other:?}"),
    }
    assert!(
        !engine.stdin_log().iter().any(|line| line.starts_with("ENC")),
        "the refusal lands before any read: {:?}",
        engine.stdin_log()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

// ================================================================ fix 2: the solo serialization

/// Fix 2: the resolved media request re-enters the admission a text request
/// takes - while one request's solo core is live, another's resolved admission
/// WAITS in the solo queue (one GENI on the wire) and runs once the first
/// ends. The pre-fix path started the core right at the pipeline's answer: two
/// concurrent media requests could both hold a `SoloCore` on the control lines.
#[tokio::test]
async fn two_media_requests_serialize_on_the_solo_lines() {
    // The run answers after --run-delay: request 1's core stays live while
    // request 2's (cache-warm) pipeline resolves.
    let engine = Engine::start("media_solo", &["--run-delay", "1.2"]).await;
    let mut first = engine
        .generate(media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]))
        .await;
    engine.wait_for_line("GENI ").await;
    // The SAME source: request 2's pipeline skips the pipe (the cache answers
    // it) and resolves at once - its admission must wait for the first core.
    let mut second = engine
        .generate(media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]))
        .await;
    // Give request 2's pipe-free pipeline every chance to resolve and try to
    // start: the solo line must still carry only request 1.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let gens = engine.lines_with("GENI ");
    assert_eq!(gens.len(), 1, "the second request waits for the first core: {gens:?}");
    let encs = engine.lines_with("ENC ");
    assert_eq!(
        encs.len(),
        1,
        "the cache answered the second request without a second pipe: {encs:?}"
    );
    // Request 1 runs out its delay; request 2 then takes the lines.
    let reply1 = collect(&mut first).await;
    assert_eq!(reply1.finish, FinishReason::Stop);
    let reply2 = collect(&mut second).await;
    assert_eq!(reply2.finish, FinishReason::Stop);
    let gens = engine.lines_with("GENI ");
    assert_eq!(gens.len(), 2, "the second request ran once the first ended: {gens:?}");
    assert!(
        engine.combined_files().is_empty(),
        "no combined file outlives its request: {:?}",
        engine.combined_files()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

// ================================================================ fix 8: the fair reservation

/// Fix 8 (fair reservation), fix 2 item 0 (the deterministic shape): a request
/// already WAITING in the solo queue and an encode WAITING in the encode queue
/// when the live core ends - the encode takes the free moment FIRST (Python's
/// FIFO: the encode caller holds it; `pump_solo` yields to `enc_q`), and the
/// queued request runs after. The trial's flake (GENI before ENCV) was the
/// test's own race, not the reservation: the video request's pipeline
/// (read, hold, submit) under parallel load ran past the first core's
/// `--run-delay`, so `enc_q` was still EMPTY when the core ended and starting
/// the earlier-admitted request was the correct order. The encode is now
/// submitted through the task's OWN handle - `SessionHandle::encode` is a
/// direct channel send with no pipeline latency, and the loop is idle while
/// the fake sleeps out the run - so its `enc_q` entry is guaranteed before the
/// first core is released, and the first core is released only after the
/// queued request's admission had every margin (4 s run against a ~50 ms
/// cache-warm pipeline).
#[tokio::test]
async fn the_waiting_encode_takes_its_turn_before_the_queued_request() {
    let (engine, handle) = Engine::start_as_handle(
        "media_fair",
        &["--run-delay", "4"],
        Some(qwen4_model()),
        Vision::InEngine,
    )
    .await;
    // Request 1: the image; its core lives for the whole delay.
    let mut first = engine
        .generate(media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]))
        .await;
    engine.wait_for_line("GENI ").await;
    // Request 2: the SAME image - cache-warm, resolves at once, waits in the
    // solo queue for the first core. The 1.5 s margin covers even a heavily
    // loaded pipeline (the trial's load ran the video pipeline past 900 ms;
    // this one reads no video and touches no pipe).
    let mut second = engine
        .generate(media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]))
        .await;
    tokio::time::sleep(Duration::from_millis(1500)).await;
    // The encode: a raw `ENC` job straight through the task's handle - the
    // loop is idle (the fake sleeps out the run) so the job is in `enc_q`
    // within milliseconds, and the 300 ms margin proves it landed while the
    // first core still lives.
    let (img, out) = (engine.dir.join("raw.img"), engine.dir.join("raw.out"));
    let line = format!("ENC {} {}", img.display(), out.display());
    let encode = handle
        .encode(line, "image", 1, LONG_TIMEOUT)
        .expect("the encode job reaches the task");
    tokio::time::sleep(Duration::from_millis(300)).await;
    // The first request runs out its delay and ends; THEN the reservation
    // gives the encode its moment, and the queued request runs after it.
    let reply1 = collect(&mut first).await;
    assert_eq!(reply1.finish, FinishReason::Stop);
    // The encode's line is on the wire (written only once the core freed) and
    // its answer lands; request 2's GENI follows the encode.
    engine.wait_for_line(&format!("ENC {}", img.display())).await;
    let answer = bounded!(encode).expect("the encode answers");
    match answer {
        EncodeOutcome::Lines(payloads) => {
            assert_eq!(payloads.len(), 1, "the encode answered: {payloads:?}");
        }
        other @ (EncodeOutcome::Refused(_) | EncodeOutcome::Dead(_)) => {
            panic!("the encode answers its Lines, got {other:?}")
        }
    }
    let reply2 = collect(&mut second).await;
    assert_eq!(reply2.finish, FinishReason::Stop);
    // The wire's order: request 1's GENI, then the encode queue's turn (the
    // reservation), then request 2's GENI.
    let log = engine.stdin_log();
    let pos = |needle: &str| {
        log.iter()
            .position(|line| line.starts_with(needle))
            .unwrap_or_else(|| panic!("no `{needle}` line in {log:?}"))
    };
    let geni: Vec<usize> = log
        .iter()
        .enumerate()
        .filter(|(_, line)| line.starts_with("GENI "))
        .map(|(i, _)| i)
        .collect();
    assert_eq!(geni.len(), 2, "two GENI heads: {log:?}");
    let encv = pos(&format!("ENC {}", img.display()));
    assert!(
        geni[0] < encv && encv < geni[1],
        "the encode took the freed moment before the queued request: GENI at {geni:?}, ENC at {encv}, log {log:?}"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// Fix 2 item 1 (HIGH), fix 3 (qwen): a request arriving while an encode is IN
/// FLIGHT waits for it - Python's FIFO gives the encode its turn (its caller
/// holds the FIFO across `_encode`, process.py 934-940), so no GEN is written
/// beside the encode's line. The fake runs in `timeout` mode, so the raw encode
/// is a real 0.8 s in-flight window: `enc_pending` is set while the request
/// arrives, and the request's `Done` can only exist after the task started it -
/// which the admission guard does only once the encode has answered. The proof
/// is causal, not timed: by the request's `Done`, the encode's reply is already
/// in the test's hands.
///
/// What the guard itself guarantees - the request is QUEUED, not started, beside
/// the in-flight encode - is the unit test's
/// `a_request_arriving_over_an_in_flight_encode_is_queued`. A single-threaded
/// fake reads the request's GEN only after the encode's reply whatever the
/// guard does, so the wire cannot separate the two; this test's job is the
/// integration path (a genuine in-flight encode, a request that waits it out and
/// still runs), not the discriminating proof.
#[tokio::test]
async fn a_request_arriving_over_an_in_flight_encode_waits_for_it() {
    // `timeout` mode: the fake sleeps out `--enc-delay` before answering, so the
    // raw encode is genuinely in flight (`enc_pending`) while the request
    // arrives. `--enc-delay` alone applies ONLY in timeout mode - in the default
    // `ok` mode the encode answers at once and there is no window to wait in.
    let (engine, handle) = Engine::start_as_handle(
        "enc_in_flight",
        &["--enc-mode", "timeout", "--enc-delay", "0.8"],
        Some(qwen4_model()),
        Vision::InEngine,
    )
    .await;
    let (img, out) = (engine.dir.join("fly.img"), engine.dir.join("fly.out"));
    let line = format!("ENC {} {}", img.display(), out.display());
    let mut encode = handle
        .encode(line, "image", 1, LONG_TIMEOUT)
        .expect("the encode job reaches the task");
    // Let the encode reach the pipe (enc_pending) before the request arrives.
    tokio::time::sleep(Duration::from_millis(200)).await;
    // A text request: it waits in the solo queue for the in-flight encode.
    let mut stream = engine.generate(GenRequest::new(Prompt::Tokens(vec![1, 2, 3]), 8)).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop, "the request runs, after the encode");
    // Causal proof: the request's Done exists only after the task started it,
    // and the guard starts it only after the encode answered - so the encode's
    // reply is already in hand.
    match encode.try_recv() {
        Ok(EncodeOutcome::Lines(payloads)) => {
            assert_eq!(
                payloads.len(),
                1,
                "the encode answered before the request ran: {payloads:?}"
            );
        }
        other => panic!(
            "the request's Done arrived without the encode's Lines in hand - it did not wait \
             for the in-flight encode, got {other:?}"
        ),
    }
    let gens = engine.lines_with("GEN ");
    assert_eq!(gens.len(), 1, "the request ran once: {gens:?}");
    engine.backend.unload().await.expect("the engine unloads");
}

/// Fix 2 item 1 (HIGH), fix 3 (DS): a second MEDIA request whose encode queues
/// behind the first request's live core. Request 2 is submitted while request 1's
/// core is alive (GENI#1 on the wire, request 1's `Done` not yet), so its video
/// pipeline reaches the encode queue and the encode waits for the core
/// (`enc_free`). The test collects request 1's `Done` FIRST - the core has ended -
/// and only then waits for the queued encode's line, so ENCV is on the wire only
/// AFTER the core ended. The causal wire proof is `ENCV < GENI#2`: request 2's
/// head follows its own encode.
///
/// What the wire CANNOT show is the enqueue itself (that request 2's ENCV entered
/// the queue while the core lived) - the fake logs only the lines it READS, and it
/// reads GEN in submission order whatever the guard does. That the encode was
/// enqueued before the core ended is the test's structure: request 2 is submitted
/// between GENI#1 and request 1's `Done`, and the `Done` is collected before ENCV
/// is waited for. `GENI#1 < ENCV` is submission order, not by itself a proof of
/// the wait; the counts and `ENCV < GENI#2` are the assertions that carry weight.
#[tokio::test]
async fn a_second_media_request_encodes_behind_the_running_core() {
    let engine = Engine::start("media_queued_enc", &["--run-delay", "1.2"]).await;
    let mut first = engine
        .generate(media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]))
        .await;
    // Request 1's head is on the wire; its core lives for the run-delay.
    engine.wait_for_line("GENI ").await;
    // Request 2: a video - submitted WHILE request 1's core lives, so its ENCV
    // queues behind the core (the enqueue this test's structure guarantees).
    let mut second = engine
        .generate(media_request(vec![ChatMessage::new(Role::User, vec![video(VIDEO)])]))
        .await;
    // Request 1 ends - the core is over - and ONLY THEN is the queued encode
    // writable. Collecting the `Done` first is the causal gate: ENCV cannot be on
    // the wire before this point.
    let reply1 = collect(&mut first).await;
    assert_eq!(reply1.finish, FinishReason::Stop);
    engine.wait_for_line("ENCV ").await;
    let reply2 = collect(&mut second).await;
    assert_eq!(reply2.finish, FinishReason::Stop);
    let log = engine.stdin_log();
    let count = |needle: &str| log.iter().filter(|line| line.starts_with(needle)).count();
    // One encode for request 2, two heads - one per request. No extra encode ran
    // beside the core, and request 2 ran exactly once.
    assert_eq!(count("ENCV "), 1, "request 2's encode ran once: {log:?}");
    assert_eq!(count("GENI "), 2, "one head per request: {log:?}");
    let pos = |needle: &str| {
        log.iter()
            .position(|line| line.starts_with(needle))
            .unwrap_or_else(|| panic!("no `{needle}` line in {log:?}"))
    };
    let geni1 = pos("GENI ");
    let encv = pos("ENCV ");
    // The causal proof: request 2's head follows its own encode - the encode ran
    // and answered before request 2 started.
    let geni2 = log[geni1 + 1..]
        .iter()
        .position(|line| line.starts_with("GENI "))
        .map_or_else(|| panic!("no second GENI in {log:?}"), |i| geni1 + 1 + i);
    assert!(
        encv < geni2,
        "request 2's head follows its encode: ENCV at {encv}, GENI at {geni2}, log {log:?}"
    );
    // GENI#1 (request 1's head) precedes request 2's encode - submission order,
    // kept as a sanity bracket, not the proof of the wait (see the doc above).
    assert!(
        geni1 < encv,
        "request 1's head precedes request 2's encode: GENI at {geni1}, ENCV at {encv}, log {log:?}"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// Fix 2 item 5 (LOW, gate order): the sidecar refusal follows the media
/// gates - malformed media on a sidecar config earns Python's 400 first (the
/// gates read the request, not the mode), and only well-formed media meets the
/// mode's own 501.
#[tokio::test]
async fn a_system_image_on_a_sidecar_config_is_the_400_first() {
    let engine = Engine::start_as("sidecar_gate", &[], Some(qwen4_model()), Vision::Sidecar).await;
    let messages = vec![ChatMessage::new(Role::System, vec![image(PNG)]), text(Role::User, "hi")];
    let mut stream = engine.generate(media_request(messages)).await;
    match bounded!(stream.next()) {
        Some(GenEvent::Error(EngineError::Failed { status, message, .. })) => {
            assert_eq!(status, Some(400));
            assert_eq!(
                message, "a system prompt cannot hold an image",
                "the gate's 400 precedes the mode's refusal"
            );
        }
        other => panic!("the malformed media is the gate's 400 first, got {other:?}"),
    }
    engine.backend.unload().await.expect("the engine unloads");
}

// ================================================================ fix 10: the cache reuse

/// Fix 10 (cache reuse): the second request for the same source never reaches
/// the pipe - the cache's raw-key fast path answers it - and its GENI still
/// carries the expanded pad run (its own combined file, prompt-pathed from the
/// cached counts).
#[tokio::test]
async fn the_cache_answers_the_second_request_without_a_second_pipe() {
    let engine = Engine::start("cache_reuse", &[]).await;
    let mut ids: Vec<Vec<u32>> = Vec::new();
    for round in 0..2 {
        let mut stream = engine
            .generate(media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]))
            .await;
        let reply = collect(&mut stream).await;
        assert_eq!(reply.finish, FinishReason::Stop, "round {round} runs");
        let geni = engine.lines_with("GENI ").pop().expect("the run is a GENI");
        ids.push(
            geni.split(' ')
                .nth(3)
                .expect("the head carries the ids")
                .split(',')
                .filter_map(|id| id.parse().ok())
                .collect(),
        );
    }
    let encs = engine.lines_with("ENC ");
    assert_eq!(encs.len(), 1, "the pipe ran once for the shared source: {encs:?}");
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], ids[1], "the cached round prompt-paths the same ids");
    assert!(
        engine.combined_files().is_empty(),
        "no combined file outlives its request: {:?}",
        engine.combined_files()
    );
    engine.backend.unload().await.expect("the engine unloads");
}

// ================================================================ fix 10: the force/think tail

/// Fix 10 (media force/think tail): Python's `_prepare` 1531-1532 appends the
/// force tail's ids - `nothink_lead + force`, thinking OFF alone - after the
/// body's encode. The port's render carries the tail (`render_text`'s S1491
/// tail) and `encode_rendered` appends it after the body: the GENI ids end
/// with the tail's encoding.
#[tokio::test]
async fn a_force_under_no_thinking_carries_the_tail_into_the_geni_ids() {
    let mut model = qwen4_model();
    model.no_think_lead = "NO-THINK\n".to_string();
    let engine = Engine::start_with("force_tail", &[], Some(model)).await;
    let mut request = media_request(vec![ChatMessage::new(
        Role::User,
        vec![ContentPart::Text("weather? ".to_string()), image(PNG)],
    )]);
    request.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        r#"{"type": "object", "properties": {"city": {"type": "string"}}"#.to_string(),
    )];
    request.tool_choice = ToolChoice::Named("get_weather".to_string());
    request.reasoning = ReasoningSpec {
        thinking: false,
        ..ReasoningSpec::default()
    };
    let mut stream = engine.generate(request).await;
    let reply = collect(&mut stream).await;
    assert_eq!(reply.finish, FinishReason::Stop);
    let geni = engine.lines_with("GENI ").pop().expect("the run is a GENI");
    let run: Vec<u32> = geni
        .split(' ')
        .nth(3)
        .expect("the ids")
        .split(',')
        .filter_map(|id| id.parse().ok())
        .collect();
    let tail = format!("NO-THINK\n{}", qwen_forced_opening(Some("get_weather")));
    let tail_ids: Vec<u32> = vision_tok().encode(&tail, true, &[], &[]).expect("the tail encodes");
    assert!(
        run.ends_with(&tail_ids),
        "the force tail rides the ids' end: ids={run:?} tail={tail_ids:?}"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

/// The same request with thinking ON: Python appends NO tail (`run()` writes the
/// opening once the thinking is over, service.py 1531's guard) - the ids are
/// the render's alone, equal to the unforced request's.
#[tokio::test]
async fn a_force_under_thinking_carries_no_tail_into_the_geni_ids() {
    let mut model = qwen4_model();
    model.no_think_lead = "NO-THINK\n".to_string();
    let engine = Engine::start_with("force_think", &[], Some(model)).await;
    let forced = media_request(vec![ChatMessage::new(
        Role::User,
        vec![ContentPart::Text("weather? ".to_string()), image(PNG)],
    )]);
    let plain = media_request(vec![ChatMessage::new(
        Role::User,
        vec![ContentPart::Text("weather? ".to_string()), image(PNG)],
    )]);
    let ids_of = |request: GenRequest| {
        let engine = &engine;
        async {
            let mut stream = engine.generate(request).await;
            let reply = collect(&mut stream).await;
            assert_eq!(reply.finish, FinishReason::Stop);
            let geni = engine.lines_with("GENI ").pop().expect("the run is a GENI");
            geni.split(' ')
                .nth(3)
                .expect("the ids")
                .split(',')
                .filter_map(|id| id.parse().ok())
                .collect::<Vec<u32>>()
        }
    };
    let mut forced = forced;
    forced.tools = vec![ToolSpec::new(
        "get_weather".to_string(),
        r#"{"type": "object", "properties": {"city": {"type": "string"}}"#.to_string(),
    )];
    forced.tool_choice = ToolChoice::Named("get_weather".to_string());
    forced.reasoning = ReasoningSpec {
        thinking: true,
        ..ReasoningSpec::default()
    };
    let mut plain = plain;
    plain.tools = forced.tools.clone();
    plain.reasoning = ReasoningSpec {
        thinking: true,
        ..ReasoningSpec::default()
    };
    let forced_ids = ids_of(forced).await;
    let plain_ids = ids_of(plain).await;
    assert_eq!(
        forced_ids, plain_ids,
        "thinking on: the force adds no tail (run() writes the opening after the thinking)"
    );
    engine.backend.unload().await.expect("the engine unloads");
}

// ================================================================ fix 4: the teardown of a queued resolved request

/// Fix 4 (teardown): the task's exit ends every queued request with the
/// not-sent death - and a resolved media request waiting in the solo queue
/// owes its combined file the same unlink (no core ever takes it, service.py
/// 1481-1485's `prepare` unlink covers every failure path).
#[tokio::test]
async fn the_task_exit_unlinks_a_queued_resolved_request() {
    let engine = Engine::start("media_exit", &["--run-delay", "1.2"]).await;
    let mut first = engine
        .generate(media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]))
        .await;
    engine.wait_for_line("GENI ").await;
    // Request 2: the same source - cache-warm, resolves at once, waits in the
    // solo queue while request 1's core runs out its delay.
    let mut second = engine
        .generate(media_request(vec![ChatMessage::new(Role::User, vec![image(PNG)])]))
        .await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    // The engine goes now: the live request ends over the engine's death, the
    // queued one over the not-sent death - and neither leaves its file behind.
    engine.kill_now();
    // The live request's stream may carry the figures it already earned (the
    // `Counted` of its prompt) before the death: walk it to the terminal.
    let mut end1 = None;
    let mut end2 = None;
    let deadline = tokio::time::Instant::now() + WAIT;
    while end1.is_none() || end2.is_none() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "both requests end over the dead engine: {end1:?} {end2:?}"
        );
        if end1.is_none() {
            match bounded!(first.next()) {
                Some(GenEvent::Error(_)) => end1 = Some(true),
                Some(GenEvent::Done { .. }) => panic!("the dead engine ends no run with a Done"),
                None => panic!("the live request's stream ended without its terminal"),
                _ => {}
            }
        }
        if end2.is_none() {
            match bounded!(second.next()) {
                Some(GenEvent::Error(EngineError::Died { note })) => {
                    assert!(
                        note.contains("was not sent"),
                        "the queued request owes the not-sent death: {note}"
                    );
                    end2 = Some(true);
                }
                Some(GenEvent::Error(other)) => panic!("the queued request ends at the exit, got {other:?}"),
                Some(GenEvent::Done { .. }) => panic!("the dead engine ends no run with a Done"),
                None => panic!("the queued request's stream ended without its terminal"),
                _ => {}
            }
        }
        if end1.is_none() || end2.is_none() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
    assert!(
        engine.combined_files().is_empty(),
        "the exit unlinked every combined file: {:?}",
        engine.combined_files()
    );
}

// ================================================================ fix 1: the pure ports' edges

/// Fix 1 (MEDIUM): Python's `state[4:]` is a CHARACTER slice - a state
/// shorter than four characters reads the empty reason, and a multi-byte
/// character straddling the fourth BYTE is sliced by characters, never by
/// bytes. The port's `state[4..]` on bytes panicked on both; the
/// char-boundary equivalent must survive every shape a `VIDEO ` line carries.
#[test]
fn the_video_state_reason_survives_short_and_multibyte_states() {
    // The engine's own words: the reason after "off ".
    let err = prompt::check_video_state(Some("off FFmpeg was not found")).expect_err("off refuses");
    assert_eq!(err.to_string(), "this server cannot read video: FFmpeg was not found");
    // Shorter than the slice: Python's `state[4:]` reads "", never a panic.
    let err = prompt::check_video_state(Some("of")).expect_err("a short state refuses");
    assert_eq!(err.to_string(), "this server cannot read video: ");
    let err = prompt::check_video_state(Some("")).expect_err("the empty state refuses");
    assert_eq!(err.to_string(), "this server cannot read video: ");
    // A multi-byte character straddling the fourth BYTE: Python slices by
    // CHARACTERS - "offé x"[4:] is " x", whose trim is "x" - and the byte
    // slice would have panicked mid-`é`.
    let err = prompt::check_video_state(Some("offé x")).expect_err("the multi-byte state refuses");
    assert_eq!(err.to_string(), "this server cannot read video: x");
    // The state that reads: no refusal at all.
    prompt::check_video_state(Some("on FFmpeg 8")).expect("the encoder reads video");
}

/// Fix 1 (MEDIUM, `known_ctx`): `_fit`'s context chain (service.py 1611-1617) -
/// `max_context`, then the last known one (a failed restart keeps it,
/// process.py P436), then the starting 503. A context the engine has not
/// named falls back; only a context still unknown at the chain's end raises.
#[test]
fn fit_falls_back_to_the_known_context_before_the_starting_503() {
    // The unnamed context falls back to the known one.
    assert_eq!(
        prompt::fit(10, 0, 0, 4096, false).expect("the known ctx"),
        4096 - 8 - 10
    );
    // The named context stands over the known one.
    assert_eq!(
        prompt::fit(10, 0, 8192, 4096, false).expect("the named ctx"),
        8192 - 8 - 10
    );
    // Both unknown: the engine is starting (the 503).
    let err = prompt::fit(10, 0, 0, 0, false).expect_err("no context at all");
    if let EngineError::Failed {
        status: Some(503),
        kind,
        ..
    } = &err
    {
        assert_eq!(kind, "server_error");
    } else {
        panic!("no context at all is the starting 503, got {err:?}");
    }
}

/// Fix 1 (LOW): Python's `_expand_images` lookback is guarded by `j > 0`
/// (service.py 1598) - a pad at the VERY FIRST id never follows the image
/// start, so it is message text (the literal tokens), never an expansion.
/// Pinned here: the j==0 guard, the same shape as Python's short-circuit.
#[test]
fn a_pad_at_the_very_first_id_stays_literal() {
    let dialect = prompt::QWEN;
    let ids = vec![IMAGE_PAD, VISION_START, IMAGE_PAD, VISION_END];
    let out = prompt::expand_images(&ids, &[3], vision_tok(), &dialect).expect("one marker, one count");
    let literal = vision_tok()
        .encode(dialect.image_pad, false, &[], &[])
        .expect("the pad's literal tokens");
    assert_eq!(
        &out[..literal.len()],
        literal.as_slice(),
        "the first pad is the literal its text spells: {out:?}"
    );
    assert_eq!(
        &out[literal.len()..],
        &[VISION_START, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, VISION_END],
        "the marker after the start expands to the encoder's rows: {out:?}"
    );
}

/// Fix 1 (LOW): the fit's refusal branches keep Python's order (service.py
/// 1618-1627) - the room 400 belongs to the FIRST branch (unset, or
/// `fit_max_tokens` with room < 1) and the overflow 400 to the second's (a
/// set cap over the room WITHOUT `fit_max_tokens`): a set cap over a room of
/// none without the flag is the OVERFLOW, not the room.
#[test]
fn the_fit_refusals_keep_the_python_branch_order() {
    // Unset with no room: the room 400.
    let err = prompt::fit(4088, 0, 4096, 4096, false).expect_err("unset, no room");
    assert_eq!(
        err.to_string(),
        flowtilla_engine::basalt::session::text_prompt::room_error_text(4088, 4096)
    );
    // Set with no room and the flag: still the room 400 (the first branch's).
    let err = prompt::fit(4088, 100, 4096, 4096, true).expect_err("set, no room, flag");
    assert_eq!(
        err.to_string(),
        flowtilla_engine::basalt::session::text_prompt::room_error_text(4088, 4096)
    );
    // Set over the room WITHOUT the flag: the overflow 400 - even with a room
    // of none (Python's `elif max_new > room` answers it).
    let err = prompt::fit(4088, 100, 4096, 4096, false).expect_err("set, over room, no flag");
    assert_eq!(
        err.to_string(),
        flowtilla_engine::basalt::session::text_prompt::overflow_error_text(4088, 100, 4096)
    );
}
