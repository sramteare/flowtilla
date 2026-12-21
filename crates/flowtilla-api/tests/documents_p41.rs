//! P4.1 A1: the text half of `serve/api/documents.py::expand_documents`,
//! against the goldens `tools/p41_documents_fixtures.py` made from the
//! Python. The API sections of the golden file have no Rust test in this
//! run; only the `"parts"` cases, which this port answers directly, are
//! compared here - items or the error text, exactly.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_api::documents::{expand_documents, NONPRINTABLE_RANGES};
use serde_json::Value;

fn parts() -> Vec<Value> {
    let data: Value =
        serde_json::from_str(include_str!("data/documents/p41_documents.json")).expect("the golden file is JSON");
    data["parts"]
        .as_array()
        .expect("the golden file has a parts list")
        .clone()
}

#[test]
fn parts_are_not_empty() {
    assert!(!parts().is_empty(), "no parts cases: a vacuous pass");
}

#[test]
fn parts_match_the_python_goldens() {
    for case in parts() {
        let name = case["name"].as_str().expect("case has a name");
        let content = case["content"].as_array().expect("case has content").clone();
        if case.get("rust_differs").is_some() {
            println!("rust_differs case {name}: checking the Rust refusal");
            let rust_error = case["rust_error"].as_str().expect("rust_differs case has rust_error");
            assert_eq!(expand_documents(&content), Err(rust_error.to_string()), "case {name}");
            continue;
        }
        if let Some(items) = case["out"].get("items") {
            assert_eq!(
                expand_documents(&content),
                Ok(items.as_array().expect("items is a list").clone()),
                "case {name}"
            );
        } else if let Some(error) = case["out"].get("error").and_then(Value::as_str) {
            assert_eq!(expand_documents(&content), Err(error.to_string()), "case {name}");
        } else {
            panic!("case {name}: out has neither items nor error");
        }
    }
}

#[test]
fn nonprintable_ranges_match_the_golden_table() {
    let data: Value =
        serde_json::from_str(include_str!("data/documents/p41_documents.json")).expect("the golden file is JSON");
    let golden: Vec<(u32, u32)> = data["nonprintable_ranges"]
        .as_array()
        .expect("the golden file has a nonprintable_ranges list")
        .iter()
        .map(|pair| {
            let pair = pair.as_array().expect("a range is a pair");
            (
                u32::try_from(pair[0].as_u64().expect("range lo is a number"))
                    .expect("range lo fits in u32"),
                u32::try_from(pair[1].as_u64().expect("range hi is a number"))
                    .expect("range hi fits in u32"),
            )
        })
        .collect();
    assert_eq!(&golden, NONPRINTABLE_RANGES);
}

#[test]
fn rust_differs_cases_are_pinned() {
    let cases = parts();
    let mut names: Vec<&str> = cases
        .iter()
        .filter(|case| case.get("rust_differs").is_some())
        .map(|case| case["name"].as_str().expect("case has a name"))
        .collect();
    names.sort_unstable();
    assert_eq!(
        names,
        [
            "anthropic_url_with_title",
            "anthropic_url_with_url",
            "docx_zip_empty_media",
            "docx_zip_word_media",
            "file_url_https",
            "file_url_local_path",
            "file_url_with_filename",
            "input_file_file_url",
            "pdf_application_pdf",
            "pdf_empty_media",
            "pdf_leading_0b_empty_media",
            "pdf_leading_whitespace_empty_media",
            "pdf_octet_stream_media",
            "pk_bytes_naming_word_part",
            "pptx_zip_powerpoint_media",
            "xlsx_zip_octet_media",
        ],
    );
}
