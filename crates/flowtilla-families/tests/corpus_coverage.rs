//! Coverage test 3 (design section 10): one row per `FAMILIES` entry
//! naming its render, parser and tokenizer corpora by workspace-root
//! path and, per corpus, the test target that reads it. A missing
//! corpus is an explicit gap with a reason, never left out.

#[path = "support/py_json_loose.rs"]
pub mod py_json_loose;

use std::collections::BTreeSet;
use std::path::Path;

use flowtilla_families::registry::FAMILIES;
use serde_json::Value;

struct Corpus {
    /// Workspace-root-relative path, when the corpus exists.
    path: Option<&'static str>,
    /// `crate --test target` that reads it, when the corpus exists.
    test: Option<&'static str>,
    /// Why there is no corpus, when there is none.
    gap: Option<&'static str>,
    /// Python's `json.dumps` output `serde_json` cannot read as-is (bare
    /// `NaN`/`Infinity`, a lone-surrogate escape, nesting past 128):
    /// non-emptiness is checked after the sanitizing
    /// `support/py_json_loose.rs` applies, never by hand-editing the corpus.
    loose: bool,
}

struct Row {
    name: &'static str,
    render: Corpus,
    parser: Corpus,
    tokenizer: Corpus,
}

const fn present(path: &'static str, test: &'static str) -> Corpus {
    Corpus {
        path: Some(path),
        test: Some(test),
        gap: None,
        loose: false,
    }
}

const fn present_loose(path: &'static str, test: &'static str) -> Corpus {
    Corpus {
        path: Some(path),
        test: Some(test),
        gap: None,
        loose: true,
    }
}

const fn gap(reason: &'static str) -> Corpus {
    Corpus {
        path: None,
        test: None,
        gap: Some(reason),
        loose: false,
    }
}

const ROWS: &[Row] = &[
    Row {
        name: "deepseek41",
        render: present(
            "crates/flowtilla-engine/tests/data/basalt_deepseek41/render_corpus.json",
            "flowtilla-families --test basalt_ds41_render",
        ),
        parser: present(
            "crates/flowtilla-models/tests/data/deepseek41/parser_corpus.jsonl",
            "flowtilla-families --test deepseek41_parser",
        ),
        tokenizer: present(
            "crates/flowtilla-models/tests/data/deepseek41/tokenizer_corpus.jsonl",
            "flowtilla-models --test deepseek41_tokenizer",
        ),
    },
    Row {
        name: "ernie55",
        render: present(
            "crates/flowtilla-families/tests/data/ernie55/goldens.json",
            "flowtilla-families --test ernie55_goldens",
        ),
        parser: present(
            "crates/flowtilla-families/tests/data/ernie55/goldens.json",
            "flowtilla-families --test ernie55_goldens",
        ),
        // No ERNIE 5.5 pack on this machine, so no tokenizer corpus exists.
        tokenizer: gap("no ERNIE 5.5 pack on this machine"),
    },
    Row {
        name: "gemma4",
        render: present(
            "crates/flowtilla-engine/tests/data/gemma4/render_corpus.json",
            "flowtilla-families --test basalt_gemma4_corpus",
        ),
        parser: present(
            "crates/flowtilla-models/tests/data/gemma4/parser_corpus.json",
            "flowtilla-families --test gemma4_dialect_corpus",
        ),
        // The SentencePiece path is ported and pinned on synthetic vocabularies
        // (flowtilla-models --test gemma4_spm, flowtilla-families --test
        // gemma4_spm_kit); with no Gemma 4 pack there is no real-vocabulary corpus.
        tokenizer: gap(
            "SentencePiece path ported (synthetic goldens); no Gemma 4 pack on this machine \
             for a real-vocabulary tokenizer corpus",
        ),
    },
    Row {
        name: "glm5next",
        render: present(
            "crates/flowtilla-families/tests/data/glm5next/render_corpus.json",
            "flowtilla-families --test glm5next_render",
        ),
        parser: present(
            "crates/flowtilla-families/tests/data/glm5next/parser_corpus.json",
            "flowtilla-families --test glm5next_dialect",
        ),
        tokenizer: present(
            "crates/flowtilla-families/tests/data/glm5next/tokenizer_corpus.json",
            "flowtilla-families --test glm5next_tokenizer",
        ),
    },
    Row {
        name: "hy4flash",
        render: present(
            "crates/flowtilla-families/tests/data/hy4flash/render_corpus.json",
            "flowtilla-families --test hy4flash_render",
        ),
        parser: present(
            "crates/flowtilla-families/tests/data/hy4flash/parser_corpus.json",
            "flowtilla-families --test hy4flash_dialect",
        ),
        tokenizer: present(
            "crates/flowtilla-families/tests/data/hy4flash/tokenizer_corpus.json",
            "flowtilla-families --test hy4flash_tokenizer",
        ),
    },
    Row {
        name: "inkling2",
        render: present(
            "crates/flowtilla-families/tests/data/inkling2/render_corpus.json",
            "flowtilla-families --test inkling2_render",
        ),
        parser: present(
            "crates/flowtilla-families/tests/data/inkling2/parser_corpus.json",
            "flowtilla-families --test inkling2_parser",
        ),
        tokenizer: present(
            "crates/flowtilla-families/tests/data/inkling2/tokenizer_corpus.json",
            "flowtilla-families --test inkling2_tokenizer",
        ),
    },
    Row {
        name: "mistral5",
        render: present(
            "crates/flowtilla-families/tests/data/mistral5/render_corpus.json",
            "flowtilla-families --test mistral5_render",
        ),
        parser: present_loose(
            "crates/flowtilla-families/tests/data/mistral5/parser_corpus.json",
            "flowtilla-families --test mistral5_parser",
        ),
        tokenizer: present(
            "crates/flowtilla-families/tests/data/mistral5/tokenizer_corpus.json",
            "flowtilla-families --test mistral5_tokenizer",
        ),
    },
    Row {
        name: "museglimmer",
        render: present(
            "crates/flowtilla-engine/tests/data/museglimmer/render_corpus.json",
            "flowtilla-families --test basalt_museglimmer_render",
        ),
        parser: present(
            "crates/flowtilla-models/tests/data/museglimmer/parser_corpus.json",
            "flowtilla-families --test museglimmer_dialect",
        ),
        tokenizer: present(
            "crates/flowtilla-models/tests/data/museglimmer/tokenizer_corpus.json",
            "flowtilla-models --test museglimmer_tokenizer",
        ),
    },
    Row {
        name: "qwen4",
        render: present(
            "crates/flowtilla-models/tests/data/qwen4/encoding_corpus.jsonl",
            "flowtilla-families --test qwen4_encoding",
        ),
        parser: present(
            "crates/flowtilla-models/tests/data/qwen4/parser_corpus.jsonl",
            "flowtilla-families --test qwen4_output_parser",
        ),
        tokenizer: present(
            "crates/flowtilla-models/tests/data/qwen4/tokenizer_corpus.jsonl",
            "flowtilla-models --test qwen4_tokenizer",
        ),
    },
    Row {
        name: "qwen",
        render: present(
            "crates/flowtilla-models/tests/data/qwen/template_corpus.jsonl",
            "flowtilla-families --test qwen_template",
        ),
        parser: present(
            "crates/flowtilla-models/tests/data/qwen4/parser_corpus.jsonl",
            "flowtilla-families --test qwen_parser",
        ),
        tokenizer: present(
            "crates/flowtilla-models/tests/data/qwen/tokenizer_corpus.jsonl",
            "flowtilla-models --test qwen_tokenizer",
        ),
    },
];

fn check_non_empty(failures: &mut Vec<String>, family: &str, kind: &str, file: &Path, loose: bool) {
    let text = match std::fs::read_to_string(file) {
        Ok(text) => text,
        Err(err) => {
            failures.push(format!("{family} {kind} {}: cannot read: {err}", file.display()));
            return;
        }
    };
    if file.extension().is_some_and(|ext| ext == "jsonl") {
        let mut cases = 0usize;
        for (line_no, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            match serde_json::from_str::<Value>(line) {
                Ok(_) => cases += 1,
                Err(err) => failures.push(format!(
                    "{family} {kind} {} line {}: {err}",
                    file.display(),
                    line_no + 1
                )),
            }
        }
        if cases == 0 {
            failures.push(format!("{family} {kind} {}: no JSON cases", file.display()));
        }
        return;
    }
    let value: Value = match if loose {
        py_json_loose::loads_loose(&text)
    } else {
        serde_json::from_str(&text)
    } {
        Ok(value) => value,
        Err(err) => {
            failures.push(format!("{family} {kind} {}: not JSON: {err}", file.display()));
            return;
        }
    };
    let empty = match &value {
        Value::Array(items) => items.is_empty(),
        Value::Object(entries) => entries.is_empty(),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => true,
    };
    if empty {
        failures.push(format!("{family} {kind} {}: parses to an empty corpus", file.display()));
    }
}

fn check_corpus(failures: &mut Vec<String>, family: &str, kind: &str, corpus: &Corpus, root: &Path) {
    if let Some(reason) = corpus.gap {
        if corpus.path.is_some() || corpus.test.is_some() || reason.is_empty() {
            failures.push(format!(
                "{family} {kind}: gap must carry only a reason, got path={:?} test={:?} reason={reason:?}",
                corpus.path, corpus.test
            ));
        }
        return;
    }
    let (Some(path), Some(test)) = (corpus.path, corpus.test) else {
        failures.push(format!(
            "{family} {kind}: neither a corpus nor a gap reason (path={:?} test={:?})",
            corpus.path, corpus.test
        ));
        return;
    };
    let file = root.join(path);
    if file.is_file() {
        check_non_empty(failures, family, kind, &file, corpus.loose);
    } else {
        failures.push(format!("{family} {kind}: {path} does not exist"));
    }
    let parts: Vec<&str> = test.split_whitespace().collect();
    let Some(target_file) = (|| {
        let [krate, flag, target] = parts.as_slice() else {
            return None;
        };
        if *flag != "--test" {
            return None;
        }
        Some(root.join(format!("crates/{krate}/tests/{target}.rs")))
    })() else {
        failures.push(format!("{family} {kind}: unrecognised test target {test:?}"));
        return;
    };
    if !target_file.is_file() {
        failures.push(format!(
            "{family} {kind}: test target {test:?} has no file at {}",
            target_file.display()
        ));
    }
}

#[test]
fn every_family_has_non_empty_corpora_with_test_targets() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut failures: Vec<String> = Vec::new();

    let row_names: BTreeSet<&str> = ROWS.iter().map(|row| row.name).collect();
    if row_names.len() != ROWS.len() {
        failures.push("corpus table has a duplicate family name".to_string());
    }
    let family_names: BTreeSet<&str> = FAMILIES.iter().map(|family| family.spec().name).collect();
    if row_names != family_names {
        failures.push(format!(
            "corpus table families: expected {family_names:?} got {row_names:?}"
        ));
    }

    for row in ROWS {
        check_corpus(&mut failures, row.name, "render", &row.render, &root);
        check_corpus(&mut failures, row.name, "parser", &row.parser, &root);
        check_corpus(&mut failures, row.name, "tokenizer", &row.tokenizer, &root);
    }

    assert!(
        failures.is_empty(),
        "corpus coverage fails in {} place(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
