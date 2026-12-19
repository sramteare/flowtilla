use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scenario {
    pub name: String,
    #[serde(default)]
    pub server_args: Vec<String>,
    pub steps: Vec<Step>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Step {
    pub method: String,
    pub path: String,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub body: Option<Value>,
    #[serde(default)]
    pub raw_body: Option<String>,
}

pub struct Loaded {
    pub file_stem: String,
    pub scenario: Scenario,
}

pub fn load_dir(dir: &Path) -> Result<Vec<Loaded>, String> {
    let entries = std::fs::read_dir(dir).map_err(|e| format!("cannot read {}: {e}", dir.display()))?;
    let mut paths: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e == "json"))
        .collect();
    paths.sort();

    let mut loaded = Vec::new();
    for path in paths {
        let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let scenario: Scenario =
            serde_json::from_str(&text).map_err(|e| format!("bad json in {}: {e}", path.display()))?;
        let file_stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_string();
        loaded.push(Loaded { file_stem, scenario });
    }
    Ok(loaded)
}

pub fn select<'a>(loaded: &'a [Loaded], only: &[String]) -> Result<Vec<&'a Loaded>, String> {
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    for item in loaded {
        *seen.entry(item.scenario.name.as_str()).or_insert(0) += 1;
    }
    for (name, count) in &seen {
        if *count > 1 {
            return Err(format!("duplicate scenario name: {name}"));
        }
    }
    let mut selected: Vec<&Loaded> = if only.is_empty() {
        loaded.iter().collect()
    } else {
        let mut picked = Vec::new();
        for name in only {
            let item = loaded
                .iter()
                .find(|l| l.scenario.name == *name || l.file_stem == *name)
                .ok_or_else(|| format!("no such scenario: {name}"))?;
            picked.push(item);
        }
        picked
    };
    if selected.is_empty() {
        return Err("no scenarios selected: the scenarios dir is empty or nothing matches the selection".to_string());
    }
    selected.sort_by(|a, b| a.file_stem.cmp(&b.file_stem));
    Ok(selected)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// The floor: how many scenarios this round ships; raised when scenarios are added, never lowered.
    const SCENARIO_FLOOR: usize = 54;

    /// How many `*.json` files sit directly in `dir`: the same filter `load_dir`
    /// reads with (a directory entry that is a file whose extension is `json`),
    /// so the two counts can only disagree when a file does not load.
    fn json_file_count(dir: &Path) -> std::io::Result<usize> {
        let entries = std::fs::read_dir(dir)?;
        Ok(entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.is_file() && path.extension().is_some_and(|ext| ext == "json"))
            .count())
    }

    #[test]
    fn unknown_field_names_file_and_field() -> Result<(), Box<dyn std::error::Error>> {
        let dir = repo_root().join(format!("logs/tmp/scenario-typo-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(
            dir.join("typo.json"),
            r#"{"name":"typo","steps":[{"verb":"GET","path":"/x"}]}"#,
        )?;
        let result = load_dir(&dir);
        std::fs::remove_dir_all(&dir)?;
        let Err(err) = result else {
            return Err("scenario with unknown field loaded".into());
        };
        if !err.contains("typo.json") || !err.contains("verb") {
            return Err(format!("error does not name file and field: {err}").into());
        }
        Ok(())
    }

    #[test]
    fn an_empty_selection_is_an_error() {
        assert!(select(&[], &[]).is_err());
        assert!(select(&[], &["anything".to_string()]).is_err());
    }

    #[test]
    fn shipped_scenarios_still_load() -> Result<(), Box<dyn std::error::Error>> {
        let dir = repo_root().join("conformance/scenarios");
        let shipped = json_file_count(&dir)?;
        let loaded = load_dir(&dir)?;
        if loaded.len() != shipped {
            return Err(format!(
                "{} of the {} json files in conformance/scenarios loaded",
                loaded.len(),
                shipped
            )
            .into());
        }
        if loaded.len() < SCENARIO_FLOOR {
            return Err(format!(
                "{} scenarios load, below the floor of {SCENARIO_FLOOR}: a shipped scenario was lost or stopped loading",
                loaded.len()
            )
            .into());
        }
        Ok(())
    }
}
