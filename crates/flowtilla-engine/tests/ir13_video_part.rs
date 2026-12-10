//! IR-13: [`ContentPart::Video`] carries the video's source and the client's
//! own `fps`/`max_frames` exactly as sent (the raw options of the basalt
//! frontend's `_video_item`, `serve/frontend.py` 182-215 - validation is the
//! render's, `MV1b` or LE4). This test only asks the carrying questions: a
//! request built with every form of the two options (the string `"2"`, the
//! integer `2`, the float `2.0`, `true`, JSON null, absent) clones equal, and
//! every option comes back as the exact same `serde_json::Value` - the
//! integer `2` stays an integer and serialises as `2`, the float `2.0` stays
//! a float and serialises as `2.0`. Nothing is normalised on the way.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_engine::generate::{ChatMessage, ContentPart, GenRequest, Prompt, Role};
use serde_json::{json, Value};

/// The source of every part under test.
const URL: &str = "https://example.invalid/clip.mp4";

/// Every form one of the two options can arrive in: the client's JSON, by a
/// name for the assertion messages.
fn option_forms() -> Vec<(&'static str, Option<Value>)> {
    vec![
        ("string \"2\"", Some(json!("2"))),
        ("integer 2", Some(json!(2))),
        ("float 2.0", Some(json!(2.0))),
        ("bool true", Some(json!(true))),
        ("null", Some(Value::Null)),
        ("absent", None),
    ]
}

/// The part as the client sent it: every field stored raw.
fn video_part(url: String, fps: Option<Value>, max_frames: Option<Value>) -> ContentPart {
    ContentPart::Video { url, fps, max_frames }
}

/// One user message with one video part of the given options, in a whole
/// request.
fn video_request(fps: Option<Value>, max_frames: Option<Value>) -> GenRequest {
    GenRequest::new(
        Prompt::Messages(vec![ChatMessage::new(
            Role::User,
            vec![video_part(URL.to_string(), fps, max_frames)],
        )]),
        1,
    )
}

/// The one video part of the request's one message: its source and options.
fn video_of(request: &GenRequest) -> (&str, Option<&Value>, Option<&Value>) {
    let Prompt::Messages(messages) = &request.input else {
        panic!("the request was built from messages");
    };
    let [message] = messages.as_slice() else {
        panic!("the request was built with one message");
    };
    let [ContentPart::Video { url, fps, max_frames }] = message.content.as_slice() else {
        panic!("the message was built with one video part");
    };
    (url.as_str(), fps.as_ref(), max_frames.as_ref())
}

/// `got` is `want` in its exact JSON form: the same value, the same kind
/// (`is_i64`/`is_f64`/`is_boolean`/`is_null`/`is_string`) and the same
/// serialised text - `2` never became `2.0`, `"2"` never became `2`.
fn assert_exact(label: &str, got: Option<&Value>, want: Option<&Value>) {
    match (got, want) {
        (None, None) => {}
        (Some(got), Some(want)) => {
            assert_eq!(got, want, "{label}: the value changed on the way");
            assert_eq!(got.is_i64(), want.is_i64(), "{label}: an integer appeared or vanished");
            assert_eq!(got.is_f64(), want.is_f64(), "{label}: a float appeared or vanished");
            assert_eq!(
                got.is_boolean(),
                want.is_boolean(),
                "{label}: a bool appeared or vanished"
            );
            assert_eq!(got.is_null(), want.is_null(), "{label}: a null appeared or vanished");
            assert_eq!(
                got.is_string(),
                want.is_string(),
                "{label}: a string appeared or vanished"
            );
            let got_text = serde_json::to_string(got).expect("a Value always serialises");
            let want_text = serde_json::to_string(want).expect("a Value always serialises");
            assert_eq!(got_text, want_text, "{label}: the wire text changed");
        }
        (_, _) => panic!("{label}: the option appeared or vanished"),
    }
}

#[test]
fn every_option_form_round_trips_through_clone() {
    for (name, value) in option_forms() {
        let request = video_request(value.clone(), value.clone());
        let cloned = request.clone();
        assert_eq!(request, cloned, "a request with {name} options did not clone equal");
        let (url, fps, max_frames) = video_of(&cloned);
        assert_eq!(url, URL, "{name}: the source changed on the way");
        let want = value.as_ref();
        assert_exact(&format!("{name} fps"), fps, want);
        assert_exact(&format!("{name} max_frames"), max_frames, want);
    }
}

#[test]
fn the_integer_two_stays_an_integer_and_the_float_two_a_float() {
    let int_request = video_request(Some(json!(2)), Some(json!(2)));
    let (_, fps, _) = video_of(&int_request);
    let integer = fps.expect("the fps was sent");
    let flt_request = video_request(Some(json!(2.0)), Some(json!(2.0)));
    let (_, fps, _) = video_of(&flt_request);
    let float = fps.expect("the fps was sent");
    assert!(integer.is_i64() && !integer.is_f64(), "2 came back as {integer:?}");
    assert!(float.is_f64() && !float.is_i64(), "2.0 came back as {float:?}");
    assert_eq!(serde_json::to_string(integer).expect("serialises"), "2");
    assert_eq!(serde_json::to_string(float).expect("serialises"), "2.0");
    assert_ne!(integer, float, "2 and 2.0 collapsed into one form");
    assert_ne!(
        video_request(Some(json!(2)), None),
        video_request(Some(json!(2.0)), None),
        "2 and 2.0 collapsed into one form inside the request"
    );
}

#[test]
fn the_string_the_bool_and_the_null_stay_themselves() {
    for (value, text) in [(json!("2"), "\"2\""), (json!(true), "true"), (Value::Null, "null")] {
        let request = video_request(Some(value.clone()), Some(value.clone()));
        let (_, fps, max_frames) = video_of(&request);
        assert_eq!(serde_json::to_string(fps.expect("sent")).expect("serialises"), text);
        assert_eq!(
            serde_json::to_string(max_frames.expect("sent")).expect("serialises"),
            text
        );
    }
}

#[test]
fn absent_options_stay_absent() {
    let request = video_request(None, None);
    let (_, fps, max_frames) = video_of(&request);
    assert!(fps.is_none(), "fps was absent and came back as {fps:?}");
    assert!(
        max_frames.is_none(),
        "max_frames was absent and came back as {max_frames:?}"
    );
}

#[test]
fn every_source_is_carried_unchanged() {
    for url in [
        "data:video/mp4;base64,AAAA",
        "https://example.invalid/clip.mp4",
        "/home/user/clips/clip.mp4",
        "",
    ] {
        let request = GenRequest::new(
            Prompt::Messages(vec![ChatMessage::new(
                Role::User,
                vec![video_part(url.to_string(), None, None)],
            )]),
            1,
        );
        let cloned = request.clone();
        assert_eq!(request, cloned, "a request with source {url:?} did not clone equal");
        assert_eq!(video_of(&cloned).0, url, "the source {url:?} changed on the way");
    }
}

#[test]
fn a_video_part_is_its_own_variant() {
    let same_source = ContentPart::Image { url: URL.to_string() };
    assert_ne!(
        video_part(URL.to_string(), None, None),
        same_source,
        "a video is not an image"
    );
    assert_ne!(
        video_part(URL.to_string(), None, None),
        video_part(URL.to_string(), Some(json!(2)), None),
        "an absent option equals a sent one"
    );
}
