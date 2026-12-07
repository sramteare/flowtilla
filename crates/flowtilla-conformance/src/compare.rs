use std::collections::BTreeSet;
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

#[must_use]
pub fn compare_dirs(dir_a: &Path, dir_b: &Path) -> Report {
    let mut lines = Vec::new();
    let mut names: BTreeSet<String> = BTreeSet::new();
    collect(dir_a, &mut names);
    collect(dir_b, &mut names);

    let mut differing = 0;
    for name in &names {
        let a_path = dir_a.join(format!("{name}.json"));
        let b_path = dir_b.join(format!("{name}.json"));
        let a = load(&a_path);
        let b = load(&b_path);
        let mut scenario_lines = Vec::new();
        match (&a, &b) {
            (Ok(av), Ok(bv)) => diff_value(name, "", av, bv, &mut scenario_lines),
            _ => scenario_lines.push(format!(
                "{name} : {} != {}",
                render_opt(a.as_ref().ok()),
                render_opt(b.as_ref().ok())
            )),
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

fn collect(dir: &Path, names: &mut BTreeSet<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Some(stem) = name.strip_suffix(".json") else {
            continue;
        };
        if Path::new(stem)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("raw"))
        {
            continue;
        }
        if path.is_file() {
            names.insert(stem.to_string());
        }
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
                let child = format!("{pointer}/{}", escape(key));
                match bm.get(key) {
                    Some(bv) => diff_value(scenario, &child, av, bv, out),
                    None => out.push(format!("{scenario} {child}: {} != <missing>", render(av))),
                }
            }
            for (key, bv) in bm {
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

        let report = compare_dirs(&a, &b);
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

        let report = compare_dirs(&a, &b);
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

        let report = compare_dirs(&a, &b);
        assert_eq!(report.scenarios, 2);
        assert_eq!(report.differing, 1);
        assert_eq!(report.exit_code(), 1);
        assert_eq!(report.lines.len(), 1);
        assert_eq!(
            report.lines[0],
            "010-chat : {\"steps\":[{\"status\":200}]} != <missing>"
        );

        write(&b, "010-chat", &json!({"steps": [{"status": 200}]}))?;
        let report = compare_dirs(&a, &b);
        assert_eq!(report.differing, 0);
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

        let report = compare_dirs(&a, &b);
        assert_eq!(
            report.lines,
            vec!["011-chat-stream /steps/0/body/1: <missing> != {\"data\":1}"]
        );
        assert_eq!(report.exit_code(), 1);
        Ok(())
    }
}
