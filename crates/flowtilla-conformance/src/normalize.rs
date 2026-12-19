use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use regex::Regex;
use serde::Deserialize;
use serde_json::{Map, Value};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Rules {
    #[serde(default)]
    pub id_patterns: Vec<String>,
    #[serde(default)]
    pub mask_keys: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Normalizer {
    patterns: Vec<Regex>,
    mask_keys: BTreeSet<String>,
}

struct Walk<'a> {
    patterns: &'a [Regex],
    mask_keys: &'a BTreeSet<String>,
    ids: HashMap<String, usize>,
    next_id: usize,
}

impl Normalizer {
    pub fn new(rules: &Rules) -> Self {
        let patterns = rules
            .id_patterns
            .iter()
            .map(|p| Regex::new(p).unwrap_or_else(|e| panic!("bad id pattern {p}: {e}")))
            .collect();
        Normalizer {
            patterns,
            mask_keys: rules.mask_keys.iter().cloned().collect(),
        }
    }

    pub fn normalize(&self, value: &Value) -> Value {
        let mut walk = Walk {
            patterns: &self.patterns,
            mask_keys: &self.mask_keys,
            ids: HashMap::new(),
            next_id: 0,
        };
        walk_value(value, &mut walk)
    }
}

pub fn load_rules(path: &Path) -> Result<Rules, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("bad json in {}: {e}", path.display()))
}

fn masked_marker(value: &Value) -> Value {
    let kind = match value {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    };
    Value::String(format!("<masked:{kind}>"))
}

fn walk_value(value: &Value, walk: &mut Walk) -> Value {
    match value {
        Value::String(s) => match walk.id_of(s) {
            Some(n) => Value::String(format!("<id:{n}>")),
            None => Value::String(s.clone()),
        },
        Value::Array(items) => Value::Array(items.iter().map(|v| walk_value(v, walk)).collect()),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (key, val) in map {
                if walk.mask_keys.contains(key) {
                    out.insert(key.clone(), masked_marker(val));
                } else {
                    out.insert(key.clone(), walk_value(val, walk));
                }
            }
            Value::Object(out)
        }
        other @ (Value::Null | Value::Bool(_) | Value::Number(_)) => other.clone(),
    }
}

impl Walk<'_> {
    fn id_of(&mut self, s: &str) -> Option<usize> {
        if !self.patterns.iter().any(|p| p.is_match(s)) {
            return None;
        }
        if let Some(&n) = self.ids.get(s) {
            return Some(n);
        }
        self.next_id += 1;
        self.ids.insert(s.to_string(), self.next_id);
        Some(self.next_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rules() -> Result<Rules, Box<dyn std::error::Error>> {
        Ok(serde_json::from_str(
            r#"{"id_patterns": ["^chatcmpl-[0-9a-f]+$", "^msg_[0-9A-Za-z]+$"],
                "mask_keys": ["created", "timings"]}"#,
        )?)
    }

    #[test]
    fn two_distinct_ids_get_distinct_numbers_and_a_repeat_reuses_one() -> Result<(), Box<dyn std::error::Error>> {
        let value = json!({
            "first": "chatcmpl-aaa",
            "second": "chatcmpl-bbb",
            "third": "chatcmpl-aaa",
            "nested": {"id": "chatcmpl-bbb"}
        });
        let out = Normalizer::new(&rules()?).normalize(&value);
        assert_eq!(out["first"], json!("<id:1>"));
        assert_eq!(out["second"], json!("<id:2>"));
        assert_eq!(out["third"], json!("<id:1>"));
        assert_eq!(out["nested"]["id"], json!("<id:2>"));
        Ok(())
    }

    #[test]
    fn mask_keys_mask_nested_keys_and_keep_the_key() -> Result<(), Box<dyn std::error::Error>> {
        let value = json!({
            "created": 1_700_000_000,
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"timings": {"prompt_n": 3, "predicted_ms": 12}, "total": 9}
        });
        let out = Normalizer::new(&rules()?).normalize(&value);
        assert_eq!(out["created"], json!("<masked:number>"));
        assert_eq!(out["usage"]["timings"], json!("<masked:object>"));
        assert_eq!(out["usage"]["total"], json!(9));
        assert_eq!(out["choices"][0]["message"]["content"], json!("hi"));
        Ok(())
    }

    #[test]
    fn masking_keeps_the_json_type_of_the_masked_value() -> Result<(), Box<dyn std::error::Error>> {
        let custom: Rules =
            serde_json::from_str(r#"{"id_patterns": [], "mask_keys": ["n", "b", "num", "s", "arr", "obj"]}"#)?;
        let value = json!({"n": null, "b": true, "num": 3, "s": "x", "arr": [1, 2], "obj": {"k": 1}});
        let out = Normalizer::new(&custom).normalize(&value);
        assert_eq!(out["n"], json!("<masked:null>"));
        assert_eq!(out["b"], json!("<masked:bool>"));
        assert_eq!(out["num"], json!("<masked:number>"));
        assert_eq!(out["s"], json!("<masked:string>"));
        assert_eq!(out["arr"], json!("<masked:array>"));
        assert_eq!(out["obj"], json!("<masked:object>"));
        let null_timings = Normalizer::new(&rules()?).normalize(&json!({"timings": null}));
        let obj_timings = Normalizer::new(&rules()?).normalize(&json!({"timings": {"a": 1}}));
        assert_eq!(null_timings["timings"], json!("<masked:null>"));
        assert_eq!(obj_timings["timings"], json!("<masked:object>"));
        assert_ne!(null_timings, obj_timings);
        Ok(())
    }

    #[test]
    fn a_string_that_only_contains_an_id_as_a_substring_is_unchanged() -> Result<(), Box<dyn std::error::Error>> {
        let value = json!({"text": "id is chatcmpl-abc123 done", "other": "msg_abc"});
        let out = Normalizer::new(&rules()?).normalize(&value);
        assert_eq!(out["text"], json!("id is chatcmpl-abc123 done"));
        assert_eq!(out["other"], json!("<id:1>"));
        Ok(())
    }

    #[test]
    fn rules_come_from_data_not_from_code() -> Result<(), Box<dyn std::error::Error>> {
        let custom: Rules = serde_json::from_str(r#"{"id_patterns": ["^custom-[0-9]+$"], "mask_keys": ["secret"]}"#)?;
        let value = json!({"id": "custom-7", "other": "chatcmpl-aaa", "secret": "x"});
        let out = Normalizer::new(&custom).normalize(&value);
        assert_eq!(out["id"], json!("<id:1>"));
        assert_eq!(out["other"], json!("chatcmpl-aaa"));
        assert_eq!(out["secret"], json!("<masked:string>"));
        Ok(())
    }

    #[test]
    fn load_rules_reads_the_rules_from_a_json_file() -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join(format!("normalize-rules-{}.json", std::process::id()));
        std::fs::write(&path, r#"{"id_patterns": ["^file-[0-9]+$"], "mask_keys": ["k"]}"#)?;
        let rules = load_rules(&path)?;
        assert_eq!(rules.id_patterns, vec!["^file-[0-9]+$".to_string()]);
        assert_eq!(rules.mask_keys, vec!["k".to_string()]);
        let value = json!({"a": "file-1", "b": "chatcmpl-x", "k": 1});
        let out = Normalizer::new(&rules).normalize(&value);
        assert_eq!(out["a"], json!("<id:1>"));
        assert_eq!(out["b"], json!("chatcmpl-x"));
        assert_eq!(out["k"], json!("<masked:number>"));
        assert!(load_rules(&dir.join("no-such-rules.json")).is_err_and(|e| e.contains("cannot read")));
        Ok(())
    }
}
