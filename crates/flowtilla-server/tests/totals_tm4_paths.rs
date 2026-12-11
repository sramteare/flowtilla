//! TM4 (lane F): the path rules and the reset of `serve/totals.py`
//! (basalt @ 0db0a4faa 21-31 `totals_path_of`, 33-40 `totals_path_for_model`,
//! 97-105 `totals_reset_file`). Goldens from `gen.py`, never hand-typed.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod totals_tm4 {

    use std::fs;
    use std::path::{Path, PathBuf};

    use flowtilla_server::telemetry::totals::{totals_path_for_model, totals_path_of, totals_reset_file};
    use serde_json::Value;

    fn goldens() -> Value {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/totals_tm4/goldens.json");
        serde_json::from_str(&fs::read_to_string(path).expect("goldens.json is readable")).expect("valid JSON")
    }

    fn opt_str(value: &Value) -> Option<&str> {
        if value.is_null() {
            return None;
        }
        Some(value.as_str().expect("given/config are strings or null"))
    }

    fn tmp_subdir(name: &str) -> PathBuf {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch dir is creatable");
        dir
    }

    #[test]
    fn totals_path_of_answers_like_the_python() {
        let g = goldens();
        let cases = g["paths_of"].as_array().expect("paths_of is a list");
        assert!(cases.len() >= 19, "the paths_of goldens are empty: {}", cases.len());
        for case in cases {
            let given = opt_str(&case["given"]);
            let config = opt_str(&case["config"]);
            let shown = format!("given={:?} config={:?}", case["given"], case["config"]);
            if let Some(want_err) = case.get("error").and_then(Value::as_str) {
                match totals_path_of(given, config) {
                    Err(message) => assert_eq!(message, want_err, "path_of {shown}"),
                    ok => panic!("path_of {shown} answered {ok:?}, the Python raised {want_err:?}"),
                }
            } else {
                match &case["expect"] {
                    Value::Null => assert_eq!(totals_path_of(given, config), Ok(None), "path_of {shown}"),
                    Value::String(want) => {
                        assert_eq!(totals_path_of(given, config), Ok(Some(want.clone())), "path_of {shown}");
                    }
                    other @ (Value::Bool(_) | Value::Number(_) | Value::Array(_) | Value::Object(_)) => {
                        panic!("unexpected golden shape {other}")
                    }
                }
            }
        }
    }

    #[test]
    fn the_slug_rule_is_the_python_s() {
        let g = goldens();
        let cases = g["slugs"].as_array().expect("slugs is a list");
        assert!(cases.len() >= 21, "the slug goldens are empty: {}", cases.len());
        for case in cases {
            let model = case["model"].as_str().expect("a model name");
            let path = case["path"].as_str().expect("a path");
            if let Some(want) = case["expect"].as_str() {
                assert_eq!(
                    totals_path_for_model(path, model),
                    Ok(want.to_string()),
                    "slug {model:?}"
                );
            } else {
                let want_err = case["error"].as_str().expect("the recorded message");
                match totals_path_for_model(path, model) {
                    Err(message) => assert_eq!(message, want_err, "slug {model:?}"),
                    ok => panic!("slug {model:?} answered {ok:?}, the Python raised {want_err:?}"),
                }
            }
        }
    }

    #[test]
    fn reset_moves_the_file_to_prev_json_and_returns_it() {
        let g = goldens();
        let cases = g["reset"].as_array().expect("reset is a list");
        assert!(cases.len() >= 8, "the reset goldens are empty: {}", cases.len());
        let dir = tmp_subdir("totals_tm4_reset");
        for case in cases {
            let name = case["name"].as_str().expect("a file name");
            let path = dir.join(name);
            if name != "never_written.json" {
                if name == "rel/./t.json" {
                    fs::create_dir_all(dir.join("rel")).expect("the rel dir is creatable");
                }
                fs::write(&path, "OLD CONTENT").expect("writable");
            }
            let prev = totals_reset_file(&path).expect("reset runs without an io error");
            let want_prev = case["prev_name"].as_str();
            if let Some(want) = want_prev {
                let got = prev.unwrap_or_else(|| panic!("reset({name}) returned None, the Python moved it to {want}"));
                assert_eq!(
                    got.file_name().expect("a name").to_string_lossy(),
                    want,
                    "reset({name}) prev name"
                );
                if name == "rel/./t.json" {
                    assert_eq!(
                        got.to_str().expect("utf-8"),
                        dir.join("rel").join("t.prev.json").to_str().expect("utf-8"),
                        "reset({name}): pathlib drops the lone `.` component, so the \
                         answer names the normalised text"
                    );
                }
                // The golden records the path relative to the generator's own
                // directory (`work/`); the Rust path is compared the same way.
                let want_text = case["prev_path_text"].as_str().expect("the recorded text");
                assert!(
                    !want_text.starts_with('/'),
                    "reset({name}): the golden records a relative path, found {want_text}"
                );
                let want_rel = want_text
                    .strip_prefix("work/")
                    .unwrap_or_else(|| panic!("reset({name}): the golden's root is the work dir, found {want_text}"));
                let got_rel = got
                    .strip_prefix(&dir)
                    .unwrap_or_else(|_| panic!("reset({name}): the prev path stands under the test dir"));
                assert_eq!(
                    got_rel.to_string_lossy(),
                    want_rel,
                    "reset({name}) prev path, relative to its root"
                );
                assert!(!path.exists(), "reset({name}): the old path is gone - the file MOVED");
                assert_eq!(
                    fs::read(&got).expect("prev readable"),
                    b"OLD CONTENT",
                    "reset({name}) kept the bytes"
                );
            } else {
                assert_eq!(
                    prev, None,
                    "reset({name}) of a missing file answers None, as the Python"
                );
                assert!(
                    !dir.join(format!("{name}.prev.json")).exists(),
                    "and nothing is created"
                );
            }
        }
    }

    #[test]
    fn reset_writes_no_new_file_until_the_next_add() {
        // `totals_reset_file` itself only moves (basalt @ 0db0a4faa serve/totals.py
        // 97-105): after it the totals path is empty, and it comes back only when
        // the next write happens.
        let dir = tmp_subdir("totals_tm4_reset_next");
        let path = dir.join("app.totals.json");
        fs::write(&path, "{}").expect("writable");
        totals_reset_file(&path).expect("reset").expect("there was a file");
        assert!(!path.exists(), "no new totals file appears out of a reset");
        assert!(
            dir.join("app.totals.prev.json").is_file(),
            "the old one stands as .prev.json"
        );
        assert_eq!(fs::read_dir(&dir).expect("readable").count(), 1, "and nothing else");
    }
}
