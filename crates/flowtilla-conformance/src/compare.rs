use std::path::Path;

use serde_json::Value;

const MAX_RENDER: usize = 200;

pub struct Report {
    pub lines: Vec<String>,
    pub scenarios: usize,
    pub differing: usize,
}

impl Report {
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        i32::from(self.differing != 0)
    }
}

/// Compare the recorded results of `names` (the `name` field of every selected
/// scenario) between two result directories. A name without a `<name>.json` on
/// a side is a difference line; a top-level `error` key or a step `error` key
/// on either side is always a difference, even when both sides carry the same
/// harness error. Top-level keys starting with `_` (e.g. the `_reference`
/// header `record` stamps) are ignored on both sides. Files in the dirs for
/// names that are not selected are ignored.
#[must_use]
pub fn compare_dirs(dir_a: &Path, dir_b: &Path, names: &[String]) -> Report {
    let mut lines = Vec::new();
    let mut differing = 0;
    for name in names {
        let a_path = dir_a.join(format!("{name}.json"));
        let b_path = dir_b.join(format!("{name}.json"));
        let mut scenario_lines = Vec::new();
        let a_missing = !a_path.is_file();
        let b_missing = !b_path.is_file();
        if a_missing {
            scenario_lines.push(format!("{name}: missing on A"));
        }
        if b_missing {
            scenario_lines.push(format!("{name}: missing on B"));
        }
        if !a_missing && !b_missing {
            let a = load(&a_path);
            let b = load(&b_path);
            match (&a, &b) {
                (Ok(av), Ok(bv)) => {
                    harness_error_lines(name, "A", av, &mut scenario_lines);
                    harness_error_lines(name, "B", bv, &mut scenario_lines);
                    diff_value(name, "", av, bv, &mut scenario_lines);
                }
                _ => scenario_lines.push(format!(
                    "{name} : {} != {}",
                    render_opt(a.as_ref().ok()),
                    render_opt(b.as_ref().ok())
                )),
            }
        }
        if !scenario_lines.is_empty() {
            differing += 1;
        }
        lines.extend(scenario_lines);
    }

    Report {
        lines,
        scenarios: names.len(),
        differing,
    }
}

/// One line per harness error found in a loaded result on `side`: a top-level
/// `error` key, or an `error` key in any recorded step (named by its index).
fn harness_error_lines(name: &str, side: &str, value: &Value, out: &mut Vec<String>) {
    let Some(map) = value.as_object() else {
        return;
    };
    if let Some(err) = map.get("error") {
        out.push(format!("{name}: harness error on {side}: {}", error_kind(err)));
    }
    if let Some(steps) = map.get("steps").and_then(Value::as_array) {
        for (index, step) in steps.iter().enumerate() {
            if let Some(err) = step.get("error") {
                out.push(format!(
                    "{name}: harness error on {side} in step {index}: {}",
                    error_kind(err)
                ));
            }
        }
    }
}

fn error_kind(err: &Value) -> String {
    match err.get("kind").and_then(Value::as_str) {
        Some(kind) => kind.to_string(),
        None => render(err),
    }
}

fn load(path: &Path) -> Result<Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn diff_value(scenario: &str, pointer: &str, a: &Value, b: &Value, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(am), Value::Object(bm)) => {
            for (key, av) in am {
                if pointer.is_empty() && key.starts_with('_') {
                    continue;
                }
                let child = format!("{pointer}/{}", escape(key));
                match bm.get(key) {
                    Some(bv) => diff_value(scenario, &child, av, bv, out),
                    None => out.push(format!("{scenario} {child}: {} != <missing>", render(av))),
                }
            }
            for (key, bv) in bm {
                if pointer.is_empty() && key.starts_with('_') {
                    continue;
                }
                if !am.contains_key(key) {
                    let child = format!("{pointer}/{}", escape(key));
                    out.push(format!("{scenario} {child}: <missing> != {}", render(bv)));
                }
            }
        }
        (Value::Array(aa), Value::Array(ab)) => {
            for (i, av) in aa.iter().enumerate() {
                let child = format!("{pointer}/{i}");
                match ab.get(i) {
                    Some(bv) => diff_value(scenario, &child, av, bv, out),
                    None => out.push(format!("{scenario} {child}: {} != <missing>", render(av))),
                }
            }
            for (i, bv) in ab.iter().enumerate().skip(aa.len()) {
                let child = format!("{pointer}/{i}");
                out.push(format!("{scenario} {child}: <missing> != {}", render(bv)));
            }
        }
        _ => {
            if a != b {
                out.push(format!("{scenario} {pointer}: {} != {}", render(a), render(b)));
            }
        }
    }
}

fn escape(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

fn render_opt(value: Option<&Value>) -> String {
    match value {
        Some(v) => render(v),
        None => "<missing>".to_string(),
    }
}

fn render(value: &Value) -> String {
    let text = value.to_string();
    if text.chars().count() <= MAX_RENDER {
        return text;
    }
    let head: String = text.chars().take(MAX_RENDER).collect();
    format!("{head}...")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn scratch(name: &str) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../logs/tmp")
            .join(format!("compare-test-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn write(dir: &Path, scenario: &str, value: &Value) -> Result<(), Box<dyn std::error::Error>> {
        std::fs::write(
            dir.join(format!("{scenario}.json")),
            serde_json::to_string_pretty(value)?,
        )?;
        Ok(())
    }

    fn names(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn identical_dirs_have_no_differences_and_exit_zero() -> Result<(), Box<dyn std::error::Error>> {
        let root = scratch("identical")?;
        let a = root.join("a");
        let b = root.join("b");
        std::fs::create_dir_all(&a)?;
        std::fs::create_dir_all(&b)?;
        let value = json!({"steps": [{"status": 200, "headers": {"content-type": "application/json"}, "body": {"id": "<id:1>"}}]});
        write(&a, "001-models", &value)?;
        write(&a, "010-chat", &value)?;
        write(&b, "001-models", &value)?;
        write(&b, "010-chat", &value)?;
        std::fs::write(a.join("010-chat.raw.json"), "{}")?;
        std::fs::write(a.join("010-chat.server.log"), "noise\n")?;

        let report = compare_dirs(&a, &b, &names(&["001-models", "010-chat"]));
        assert_eq!(report.lines, Vec::<String>::new());
        assert_eq!(report.scenarios, 2);
        assert_eq!(report.differing, 0);
        assert_eq!(report.exit_code(), 0);
        Ok(())
    }

    #[test]
    fn a_changed_field_reports_its_exact_pointer_and_exits_one() -> Result<(), Box<dyn std::error::Error>> {
        let root = scratch("changed")?;
        let a = root.join("a");
        let b = root.join("b");
        std::fs::create_dir_all(&a)?;
        std::fs::create_dir_all(&b)?;
        write(
            &a,
            "010-chat",
            &json!({"steps": [{"status": 200, "body": {"id": "<id:1>", "text": "hi"}}]}),
        )?;
        write(
            &b,
            "010-chat",
            &json!({"steps": [{"status": 400, "body": {"id": "<id:1>", "text": "hi"}}]}),
        )?;

        let report = compare_dirs(&a, &b, &names(&["010-chat"]));
        assert_eq!(report.lines, vec!["010-chat /steps/0/status: 200 != 400"]);
        assert_eq!(report.scenarios, 1);
        assert_eq!(report.differing, 1);
        assert_eq!(report.exit_code(), 1);
        Ok(())
    }

    #[test]
    fn a_scenario_missing_from_one_side_is_reported() -> Result<(), Box<dyn std::error::Error>> {
        let root = scratch("missing")?;
        let a = root.join("a");
        let b = root.join("b");
        std::fs::create_dir_all(&a)?;
        std::fs::create_dir_all(&b)?;
        write(&a, "001-models", &json!({"steps": []}))?;
        write(&a, "010-chat", &json!({"steps": [{"status": 200}]}))?;
        write(&b, "001-models", &json!({"steps": []}))?;

        let selected = names(&["001-models", "010-chat"]);
        let report = compare_dirs(&a, &b, &selected);
        assert_eq!(report.scenarios, 2);
        assert_eq!(report.differing, 1);
        assert_eq!(report.exit_code(), 1);
        assert_eq!(report.lines.len(), 1);
        assert_eq!(report.lines[0], "010-chat: missing on B");

        let report = compare_dirs(&b, &a, &selected);
        assert_eq!(report.lines, vec!["010-chat: missing on A"]);

        write(&b, "010-chat", &json!({"steps": [{"status": 200}]}))?;
        let report = compare_dirs(&a, &b, &selected);
        assert_eq!(report.differing, 0);
        Ok(())
    }

    #[test]
    fn files_for_names_that_are_not_selected_are_ignored() -> Result<(), Box<dyn std::error::Error>> {
        let root = scratch("unselected")?;
        let a = root.join("a");
        let b = root.join("b");
        std::fs::create_dir_all(&a)?;
        std::fs::create_dir_all(&b)?;
        write(&a, "001-models", &json!({"steps": []}))?;
        write(&b, "001-models", &json!({"steps": []}))?;
        write(&a, "099-stray", &json!({"steps": [{"status": 200}]}))?;

        let report = compare_dirs(&a, &b, &names(&["001-models"]));
        assert_eq!(report.lines, Vec::<String>::new());
        assert_eq!(report.scenarios, 1);
        assert_eq!(report.differing, 0);
        assert_eq!(report.exit_code(), 0);
        Ok(())
    }

    #[test]
    fn top_level_underscore_keys_are_ignored_on_both_sides() -> Result<(), Box<dyn std::error::Error>>
    {
        let root = scratch("underscore")?;
        let a = root.join("a");
        let b = root.join("b");
        std::fs::create_dir_all(&a)?;
        std::fs::create_dir_all(&b)?;
        write(
            &a,
            "001-models",
            &json!({"_reference": "basalt-live-main @ 0db0a4faa", "steps": [{"status": 200}]}),
        )?;
        write(&b, "001-models", &json!({"steps": [{"status": 200}]}))?;

        let report = compare_dirs(&a, &b, &names(&["001-models"]));
        assert_eq!(report.lines, Vec::<String>::new());
        assert_eq!(report.differing, 0);
        assert_eq!(report.exit_code(), 0);

        write(
            &b,
            "001-models",
            &json!({"_meta": {"nested": 1}, "steps": [{"status": 200}]}),
        )?;
        write(
            &a,
            "001-models",
            &json!({"steps": [{"status": 200, "_inner": 1}]}),
        )?;
        let report = compare_dirs(&a, &b, &names(&["001-models"]));
        assert_eq!(
            report.lines,
            vec!["001-models /steps/0/_inner: 1 != <missing>"]
        );
        Ok(())
    }

    #[test]
    fn the_same_harness_error_on_both_sides_is_still_a_difference(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let root = scratch("same-error")?;
        let a = root.join("a");
        let b = root.join("b");
        std::fs::create_dir_all(&a)?;
        std::fs::create_dir_all(&b)?;
        let err = json!({"error": {"kind": "did_not_start", "exit": null}});
        write(&a, "010-chat", &err)?;
        write(&b, "010-chat", &err)?;

        let report = compare_dirs(&a, &b, &names(&["010-chat"]));
        assert_eq!(
            report.lines,
            vec![
                "010-chat: harness error on A: did_not_start",
                "010-chat: harness error on B: did_not_start",
            ]
        );
        assert_eq!(report.differing, 1);
        assert_eq!(report.exit_code(), 1);
        Ok(())
    }

    #[test]
    fn a_step_error_names_the_step_and_is_always_a_difference(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let root = scratch("step-error")?;
        let a = root.join("a");
        let b = root.join("b");
        std::fs::create_dir_all(&a)?;
        std::fs::create_dir_all(&b)?;
        let with_error = json!({"steps": [{"status": 200}, {"error": {"kind": "step_timeout"}}]});
        write(&a, "011-chat-stream", &with_error)?;
        write(&b, "011-chat-stream", &with_error)?;

        let report = compare_dirs(&a, &b, &names(&["011-chat-stream"]));
        assert_eq!(
            report.lines,
            vec![
                "011-chat-stream: harness error on A in step 1: step_timeout",
                "011-chat-stream: harness error on B in step 1: step_timeout",
            ]
        );
        assert_eq!(report.differing, 1);
        assert_eq!(report.exit_code(), 1);
        Ok(())
    }

    #[test]
    fn a_missing_key_inside_a_scenario_is_a_difference() -> Result<(), Box<dyn std::error::Error>> {
        let root = scratch("missing-key")?;
        let a = root.join("a");
        let b = root.join("b");
        std::fs::create_dir_all(&a)?;
        std::fs::create_dir_all(&b)?;
        write(
            &a,
            "011-chat-stream",
            &json!({"steps": [{"status": 200, "body": [{"data": "[DONE]"}]}]}),
        )?;
        write(
            &b,
            "011-chat-stream",
            &json!({"steps": [{"status": 200, "body": [{"data": "[DONE]"}, {"data": 1}]}]}),
        )?;

        let report = compare_dirs(&a, &b, &names(&["011-chat-stream"]));
        assert_eq!(
            report.lines,
            vec!["011-chat-stream /steps/0/body/1: <missing> != {\"data\":1}"]
        );
        assert_eq!(report.exit_code(), 1);
        Ok(())
    }
}
