//! The engine's dialect values built from a `DialectSpec` (`DialectTexts::of`,
//! `ShapeDialect::of`, `MediaDialect::of`) pinned to the old per-family
//! values, written from the models crate's constants.

use flowtilla_engine::basalt::pack::DialectKind;
use flowtilla_engine::basalt::vision::prompt::{self, MediaDialect};
use flowtilla_engine::shaping::{DialectTexts, ShapeDialect};
use flowtilla_families::deepseek41::SPEC as DEEPSEEK41_SPEC;
use flowtilla_families::gemma4::SPEC as GEMMA4_SPEC;
use flowtilla_families::museglimmer::SPEC as MUSEGLIMMER_SPEC;
use flowtilla_families::qwen;
use flowtilla_families::qwen::SPEC as QWEN_SPEC;
use flowtilla_families::qwen4::dialect::{video_text as qwen4_video_text, VIDEO_MAX_TOKENS};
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

fn qwen_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: qwen::dialect::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: qwen::dialect::REASONING_WRAP_UP.to_string(),
        answer_lead: qwen::dialect::ANSWER_LEAD.to_string(),
        call_newlines: 2,
        thinks_in_blocks: qwen::dialect::THINKS_IN_BLOCKS,
    }
}

fn qwen4_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: "</think>".to_string(),
        reasoning_wrap_up: "\n\nI have thought about this long enough; time to give my answer.</think>".to_string(),
        answer_lead: qwen::dialect::ANSWER_LEAD.to_string(),
        call_newlines: 2,
        thinks_in_blocks: qwen::dialect::THINKS_IN_BLOCKS,
    }
}

fn deepseek41_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: flowtilla_families::deepseek41::dialect::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: 2,
        thinks_in_blocks: false,
    }
}

fn gemma4_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: flowtilla_families::gemma4::dialect::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: flowtilla_families::gemma4::dialect::CALL_NEWLINES,
        thinks_in_blocks: false,
    }
}

fn museglimmer_texts() -> DialectTexts {
    DialectTexts {
        reasoning_close: flowtilla_families::museglimmer::dialect::REASONING_CLOSE.to_string(),
        reasoning_wrap_up: String::new(),
        answer_lead: String::new(),
        call_newlines: 0,
        thinks_in_blocks: false,
    }
}

#[test]
fn qwen_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&QWEN_SPEC), qwen_texts());
    let ids = vec![11, 22];
    let old = ShapeDialect {
        texts: qwen_texts(),
        stop_ids: ids.clone(),
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
    };
    assert_shape_eq(&ShapeDialect::of(&QWEN_SPEC, ids), &old);
    let old_media = MediaDialect {
        image_pad: qwen::dialect::IMAGE_PAD,
        image_start: qwen::dialect::IMAGE_START,
        video_pad: qwen::dialect::VIDEO_PAD,
        video_marker: qwen::dialect::VIDEO_MARKER,
        video_text: qwen::dialect::video_text,
        video_max_tokens: 0,
        image_wrap: None,
    };
    assert_media_eq(&flowtilla_families::qwen::engines::basalt::media(), &old_media);
    assert_eq!(DialectKind::Qwen.video_pad(), QWEN_SPEC.video_pad);
    assert_eq!(DialectKind::Qwen.video_max_tokens(), QWEN_SPEC.video_max_tokens);
}

#[test]
fn qwen4_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&QWEN4_SPEC), qwen4_texts());
    let ids = vec![11, 22];
    let old = ShapeDialect {
        texts: qwen4_texts(),
        stop_ids: ids.clone(),
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
    };
    assert_shape_eq(&ShapeDialect::of(&QWEN4_SPEC, ids), &old);
    let old_media = MediaDialect {
        image_pad: qwen::dialect::IMAGE_PAD,
        image_start: qwen::dialect::IMAGE_START,
        video_pad: qwen::dialect::VIDEO_PAD,
        video_marker: qwen::dialect::VIDEO_MARKER,
        video_text: qwen4_video_text,
        video_max_tokens: VIDEO_MAX_TOKENS,
        image_wrap: None,
    };
    assert_media_eq(&flowtilla_families::qwen4::engines::basalt::media(), &old_media);
    assert_eq!(DialectKind::Qwen4.video_pad(), QWEN4_SPEC.video_pad);
    assert_eq!(DialectKind::Qwen4.video_max_tokens(), QWEN4_SPEC.video_max_tokens);
}

#[test]
fn deepseek41_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&DEEPSEEK41_SPEC), deepseek41_texts());
    let ids = vec![11, 22];
    let old = ShapeDialect {
        texts: deepseek41_texts(),
        stop_ids: ids.clone(),
        reasoning_ban: String::new(),
        forced_call_ends_reply: flowtilla_families::deepseek41::dialect::FORCED_CALL_ENDS_REPLY,
        no_think_lead: flowtilla_families::deepseek41::dialect::NOTHINK_LEAD.to_string(),
    };
    assert_shape_eq(&ShapeDialect::of(&DEEPSEEK41_SPEC, ids), &old);
    let old_media = MediaDialect {
        image_pad: flowtilla_families::deepseek41::encoding::IMAGE_PLACEHOLDER,
        image_start: "",
        video_pad: "",
        video_marker: "",
        video_text: prompt::no_video_text,
        video_max_tokens: 0,
        image_wrap: None,
    };
    assert_media_eq(&flowtilla_families::deepseek41::engines::basalt::media(), &old_media);
    assert_eq!(DialectKind::DeepSeek41.video_pad(), DEEPSEEK41_SPEC.video_pad);
    assert_eq!(
        DialectKind::DeepSeek41.video_max_tokens(),
        DEEPSEEK41_SPEC.video_max_tokens
    );
}

#[test]
fn gemma4_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&GEMMA4_SPEC), gemma4_texts());
    let ids = vec![11, 22];
    let old = ShapeDialect {
        texts: gemma4_texts(),
        stop_ids: ids.clone(),
        reasoning_ban: flowtilla_families::gemma4::dialect::REASONING_BAN.to_string(),
        forced_call_ends_reply: flowtilla_families::gemma4::dialect::FORCED_CALL_ENDS_REPLY,
        no_think_lead: flowtilla_families::gemma4::dialect::NOTHINK_LEAD.to_string(),
    };
    assert_shape_eq(&ShapeDialect::of(&GEMMA4_SPEC, ids.clone()), &old);
    let old_media = MediaDialect {
        image_pad: flowtilla_families::gemma4::dialect::IMAGE_PAD,
        image_start: flowtilla_families::gemma4::dialect::IMAGE,
        video_pad: "",
        video_marker: "",
        video_text: prompt::no_video_text,
        video_max_tokens: 0,
        image_wrap: None,
    };
    assert_media_eq(&flowtilla_families::gemma4::engines::basalt::media(), &old_media);
    assert_eq!(DialectKind::Gemma4.video_pad(), GEMMA4_SPEC.video_pad);
    assert_eq!(DialectKind::Gemma4.video_max_tokens(), GEMMA4_SPEC.video_max_tokens);
}

#[test]
fn museglimmer_engine_values_match_the_old_constructors() {
    assert_eq!(DialectTexts::of(&MUSEGLIMMER_SPEC), museglimmer_texts());
    let ids = vec![11, 22];
    let old = ShapeDialect {
        texts: museglimmer_texts(),
        stop_ids: ids.clone(),
        reasoning_ban: String::new(),
        forced_call_ends_reply: false,
        no_think_lead: String::new(),
    };
    assert_shape_eq(&ShapeDialect::of(&MUSEGLIMMER_SPEC, ids), &old);
    let old_media = MediaDialect {
        image_pad: flowtilla_families::museglimmer::dialect::IMAGE_PAD,
        image_start: "",
        video_pad: flowtilla_families::museglimmer::dialect::VIDEO_PAD,
        video_marker: flowtilla_families::museglimmer::dialect::VIDEO_MARKER,
        video_text: flowtilla_families::museglimmer::dialect::video_text,
        video_max_tokens: 0,
        image_wrap: Some((
            flowtilla_families::museglimmer::dialect::IMAGE_START,
            flowtilla_families::museglimmer::dialect::IMAGE_END,
        )),
    };
    assert_media_eq(&flowtilla_families::museglimmer::engines::basalt::media(), &old_media);
    assert_eq!(DialectKind::MuseGlimmer.video_pad(), MUSEGLIMMER_SPEC.video_pad);
    assert_eq!(
        DialectKind::MuseGlimmer.video_max_tokens(),
        MUSEGLIMMER_SPEC.video_max_tokens
    );
}
