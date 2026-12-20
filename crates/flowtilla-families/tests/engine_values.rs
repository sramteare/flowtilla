//! The engine's dialect values built from a `DialectSpec` (`DialectTexts::of`,
//! `ShapeDialect::of`, `MediaDialect::of`) pinned to today's per-family
//! constructors and engine constants, before the old ones are deleted.

use flowtilla_engine::basalt::pack::DialectKind;
use flowtilla_engine::basalt::vision::prompt::{self, MediaDialect};
use flowtilla_engine::shaping::{DialectTexts, ShapeDialect};
use flowtilla_families::deepseek41::SPEC as DEEPSEEK41_SPEC;
use flowtilla_families::gemma4::SPEC as GEMMA4_SPEC;
use flowtilla_families::museglimmer::SPEC as MUSEGLIMMER_SPEC;
use flowtilla_families::qwen::SPEC as QWEN_SPEC;
use flowtilla_families::qwen4::SPEC as QWEN4_SPEC;

fn assert_shape_eq(new: &ShapeDialect, old: &ShapeDialect) {
    assert_eq!(new.texts, old.texts);
    assert_eq!(new.stop_ids, old.stop_ids);
    assert_eq!(new.reasoning_ban, old.reasoning_ban);
    assert_eq!(new.forced_call_ends_reply, old.forced_call_ends_reply);
    assert_eq!(new.no_think_lead, old.no_think_lead);
}

fn assert_media_eq(new: &MediaDialect, old: &MediaDialect) {
    assert_eq!(new.image_pad, old.image_pad);
    assert_eq!(new.image_start, old.image_start);
    assert_eq!(new.video_pad, old.video_pad);
    assert_eq!(new.video_marker, old.video_marker);
    assert_eq!(new.video_max_tokens, old.video_max_tokens);
    assert_eq!(new.image_wrap, old.image_wrap);
    assert_eq!((new.video_text)(&[0.5, 2.0], 3), (old.video_text)(&[0.5, 2.0], 3));
}

#[test]
fn qwen_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&QWEN_SPEC), DialectTexts::qwen());
    let ids = vec![11, 22];
    let old = ShapeDialect {
        texts: DialectTexts::qwen(),
        stop_ids: ids.clone(),
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
    };
    assert_shape_eq(&ShapeDialect::of(&QWEN_SPEC, ids), &old);
    assert_media_eq(&flowtilla_families::qwen::engines::basalt::media(), &prompt::QWEN);
    assert_eq!(DialectKind::Qwen.video_pad(), QWEN_SPEC.video_pad);
    assert_eq!(DialectKind::Qwen.video_max_tokens(), QWEN_SPEC.video_max_tokens);
}

#[test]
fn qwen4_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&QWEN4_SPEC), DialectTexts::qwen4());
    let ids = vec![11, 22];
    let old = ShapeDialect {
        texts: DialectTexts::qwen4(),
        stop_ids: ids.clone(),
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
    };
    assert_shape_eq(&ShapeDialect::of(&QWEN4_SPEC, ids), &old);
    assert_media_eq(&flowtilla_families::qwen4::engines::basalt::media(), &prompt::QWEN4);
    assert_eq!(DialectKind::Qwen4.video_pad(), QWEN4_SPEC.video_pad);
    assert_eq!(DialectKind::Qwen4.video_max_tokens(), QWEN4_SPEC.video_max_tokens);
}

#[test]
fn deepseek41_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&DEEPSEEK41_SPEC), DialectTexts::deepseek41());
    let ids = vec![11, 22];
    assert_shape_eq(
        &ShapeDialect::of(&DEEPSEEK41_SPEC, ids.clone()),
        &ShapeDialect::deepseek41(ids),
    );
    assert_media_eq(
        &flowtilla_families::deepseek41::engines::basalt::media(),
        &prompt::DEEPSEEK41,
    );
    assert_eq!(DialectKind::DeepSeek41.video_pad(), DEEPSEEK41_SPEC.video_pad);
    assert_eq!(
        DialectKind::DeepSeek41.video_max_tokens(),
        DEEPSEEK41_SPEC.video_max_tokens
    );
}

#[test]
fn gemma4_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&GEMMA4_SPEC), DialectTexts::gemma4());
    let ids = vec![11, 22];
    assert_shape_eq(&ShapeDialect::of(&GEMMA4_SPEC, ids.clone()), &ShapeDialect::gemma4(ids));
    assert_media_eq(&flowtilla_families::gemma4::engines::basalt::media(), &prompt::GEMMA4);
    assert_eq!(DialectKind::Gemma4.video_pad(), GEMMA4_SPEC.video_pad);
    assert_eq!(DialectKind::Gemma4.video_max_tokens(), GEMMA4_SPEC.video_max_tokens);
}

#[test]
fn museglimmer_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&MUSEGLIMMER_SPEC), DialectTexts::museglimmer());
    let ids = vec![11, 22];
    assert_shape_eq(
        &ShapeDialect::of(&MUSEGLIMMER_SPEC, ids.clone()),
        &ShapeDialect::museglimmer(ids),
    );
    assert_media_eq(
        &flowtilla_families::museglimmer::engines::basalt::media(),
        &prompt::MUSEGLIMMER,
    );
    assert_eq!(DialectKind::MuseGlimmer.video_pad(), MUSEGLIMMER_SPEC.video_pad);
    assert_eq!(
        DialectKind::MuseGlimmer.video_max_tokens(),
        MUSEGLIMMER_SPEC.video_max_tokens
    );
}
