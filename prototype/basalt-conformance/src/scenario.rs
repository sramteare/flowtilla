use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use serde_json::Value;

#[derive(Debug, Deserialize)]
pub struct Scenario {
    pub name: String,
    #[serde(default)]
    pub server_args: Vec<String>,
    pub steps: Vec<Step>,
}

#[derive(Debug, Deserialize)]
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
        .filter(|p| p.is_file() && p.extension().map(|e| e == "json").unwrap_or(false))
        .collect();
    paths.sort();

    let mut loaded = Vec::new();
    for path in paths {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let scenario: Scenario = serde_json::from_str(&text)
            .map_err(|e| format!("bad json in {}: {e}", path.display()))?;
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
    if only.is_empty() {
        return Ok(loaded.iter().collect());
    }
    let mut selected = Vec::new();
    for name in only {
        let item = loaded
            .iter()
            .find(|l| l.scenario.name == *name || l.file_stem == *name)
            .ok_or_else(|| format!("no such scenario: {name}"))?;
        selected.push(item);
    }
    selected.sort_by(|a, b| a.file_stem.cmp(&b.file_stem));
    Ok(selected)
}
