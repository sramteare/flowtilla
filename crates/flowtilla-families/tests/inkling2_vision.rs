use flowtilla_engine::basalt::vision::prompt::{check_videos, expand_images, MediaItem, MediaKind};
use flowtilla_engine::generate::Role;
use flowtilla_families::inkling2::engines::basalt as inkling2;
use flowtilla_models::bpe::Bpe;
use serde_json::Value;

fn load(source: &str) -> Value {
    match serde_json::from_str(source) {
        Ok(value) => value,
        Err(error) => panic!("invalid corpus JSON: {error}"),
    }
}

fn corpus() -> Value {
    load(include_str!("data/inkling2/vision_corpus.json"))
}

fn array(value: &Value) -> &[Value] {
    match value.as_array() {
        Some(values) => values,
        None => panic!("expected an array"),
    }
}

fn string(value: &Value) -> &str {
    match value.as_str() {
        Some(text) => text,
        None => panic!("expected a string"),
    }
}

fn number(value: &Value) -> u64 {
    match value.as_u64() {
        Some(number) => number,
        None => panic!("expected a non-negative integer"),
    }
}

fn usize_number(value: &Value) -> usize {
    match usize::try_from(number(value)) {
        Ok(number) => number,
        Err(error) => panic!("integer does not fit usize: {error}"),
    }
}

fn u32_number(value: &Value) -> u32 {
    match u32::try_from(number(value)) {
        Ok(number) => number,
        Err(error) => panic!("integer does not fit u32: {error}"),
    }
}

fn u32_values(value: &Value) -> Vec<u32> {
    array(value).iter().map(u32_number).collect()
}

fn byte_offset(text: &str, offset: usize) -> usize {
    match text
        .char_indices()
        .map(|(byte, _)| byte)
        .chain(std::iter::once(text.len()))
        .nth(offset)
    {
        Some(byte) => byte,
        None => panic!("character offset {offset} is outside the text"),
    }
}

fn byte_spans(text: &str, value: &Value) -> Vec<(usize, usize)> {
    array(value)
        .iter()
        .map(|pair| {
            let pair = array(pair);
            assert_eq!(pair.len(), 2, "expected a span pair");
            (
                byte_offset(text, usize_number(&pair[0])),
                byte_offset(text, usize_number(&pair[1])),
            )
        })
        .collect()
}

fn byte_offsets(text: &str, value: &Value) -> Vec<usize> {
    array(value)
        .iter()
        .map(|value| byte_offset(text, usize_number(value)))
        .collect()
}

fn tokenizer(corpus: &Value) -> &'static Bpe {
    let table = flowtilla_models::bpe::bytes_to_unicode();
    let mut vocab = serde_json::Map::new();
    for (id, ch) in table.iter().enumerate() {
        vocab.insert(ch.to_string(), serde_json::json!(id));
    }
    let mut types = vec![0i64; 256];
    for (i, tag) in array(&corpus["specials"]).iter().enumerate() {
        vocab.insert(string(tag).to_string(), serde_json::json!(256 + i));
        types.push(3);
    }
    let vocab_json = Value::Object(vocab).to_string();
    let types_json = Value::Array(types.iter().map(|value| serde_json::json!(value)).collect()).to_string();
    let tok = match Bpe::from_parts(&vocab_json, "a a", &types_json, "qwen4") {
        Ok(tok) => tok,
        Err(error) => panic!("the media stand-in vocabulary is well-formed: {error:?}"),
    };
    Box::leak(Box::new(tok))
}

#[test]
fn stand_in_vocabulary_encodes_as_python() {
    let corpus = corpus();
    let tok = tokenizer(&corpus);
    for case in array(&corpus["cases"]) {
        let name = string(&case["name"]);
        let text = string(&case["text"]);
        let plain = byte_spans(text, &case["plain"]);
        let cuts = byte_offsets(text, &case["cuts"]);
        let actual = match tok.encode(text, true, &plain, &cuts) {
            Ok(ids) => ids,
            Err(error) => panic!("{name}: {error:?}"),
        };
        assert_eq!(actual, u32_values(&case["ids"]), "{name}");
    }
}

#[test]
fn expand_images_matches_python() {
    let corpus = corpus();
    let cases = array(&corpus["cases"]);
    assert_eq!(cases.len(), 6);
    let tok = tokenizer(&corpus);
    let media = inkling2::media();
    for case in cases {
        let name = string(&case["name"]);
        let ids = u32_values(&case["ids"]);
        let counts = array(&case["counts"]).iter().map(usize_number).collect::<Vec<_>>();
        let result = expand_images(&ids, &counts, tok, &media);
        if let Some(error) = case.get("error") {
            let Err(actual) = result else {
                panic!("{name}: expected a refusal");
            };
            assert_eq!(actual.to_string(), string(&error["message"]), "{name}");
        } else {
            let Ok(actual) = result else {
                panic!("{name}: expansion refused");
            };
            assert_eq!(actual, u32_values(&case["expanded"]), "{name}");
        }
    }
}

#[test]
fn video_is_refused_and_media_is_the_class() {
    let corpus = load(include_str!("data/inkling2/dialect_corpus.json"));
    let dialect = &corpus["dialect"];
    let media = inkling2::media();
    assert!(media.image_wrap.is_none(), "the base image_ids has no wrap");
    assert_eq!(media.image_pad, string(&dialect["image_pad"]));
    assert_eq!(media.image_start, string(&dialect["image_start"]));
    assert_eq!(media.video_pad, string(&dialect["video_pad"]));
    assert_eq!(media.video_marker, string(&dialect["video_marker"]));

    let video_item = MediaItem {
        kind: MediaKind::Video {
            source: "clip.mp4".to_string(),
            fps: None,
            max_frames: None,
        },
        role: Role::User,
    };
    let error = match check_videos(true, &media, &[&video_item]) {
        Ok(()) => panic!("the video was accepted"),
        Err(error) => error,
    };
    assert_eq!(error.to_string(), "this model reads no video");
}
