use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;

#[derive(Debug, Deserialize)]
pub struct Target {
    pub cmd: Vec<String>,
    #[serde(default)]
    pub cwd: String,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

pub fn load(path: &Path) -> Result<BTreeMap<String, Target>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("bad json in {}: {e}", path.display()))
}

pub fn expand(cmd: &[String], port: u16, server_args: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for word in cmd {
        if word == "{port}" {
            out.push(port.to_string());
        } else if word == "{args}" {
            out.extend(server_args.iter().cloned());
        } else {
            out.push(word.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_and_args_words_are_replaced() {
        let cmd: Vec<String> = serde_json::from_str(
            r#"["python", "-m", "serve.server", "--port", "{port}", "{args}"]"#,
        )
        .unwrap();
        let args: Vec<String> = serde_json::from_str(r#"["--script", "Hello."]"#).unwrap();
        assert_eq!(
            expand(&cmd, 4321, &args),
            vec![
                "python",
                "-m",
                "serve.server",
                "--port",
                "4321",
                "--script",
                "Hello."
            ]
        );
        assert_eq!(expand(&cmd, 4321, &[]), vec!["python", "-m", "serve.server", "--port", "4321"]);
    }

    #[test]
    fn targets_are_loaded_from_a_json_file() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("targets-{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"python": {"cmd": ["python", "{port}"], "cwd": ".", "env": {"A": "b"}}}"#,
        )
        .unwrap();
        let targets = load(&path).unwrap();
        let python = targets.get("python").unwrap();
        assert_eq!(python.cmd, vec!["python", "{port}"]);
        assert_eq!(python.cwd, ".");
        assert_eq!(python.env.get("A").map(String::as_str), Some("b"));
        assert!(load(&dir.join("no-such-targets.json")).is_err());
    }
}
