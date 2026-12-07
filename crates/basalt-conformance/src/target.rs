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

/// Reads the targets file and expands every `cmd` word and the `cwd` with [`expand_word`], so that what
/// the runner spawns is a plain path.  An unknown key (a `_comment`, say) is ignored by serde.
pub fn load(path: &Path) -> Result<BTreeMap<String, Target>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut targets: BTreeMap<String, Target> =
        serde_json::from_str(&text).map_err(|e| format!("bad json in {}: {e}", path.display()))?;
    for (name, target) in &mut targets {
        for word in &mut target.cmd {
            *word = expand_word(word).map_err(|e| format!("target {name}: {e}"))?;
        }
        target.cwd = expand_word(&target.cwd).map_err(|e| format!("target {name}: {e}"))?;
    }
    Ok(targets)
}

/// One word of a target: a leading `~/` becomes `$HOME`, and every `${NAME}` becomes the value of `NAME`
/// in the environment.  A variable that is not set is an error naming it, never an empty string; a `~`
/// anywhere else is left as it is.
pub fn expand_word(word: &str) -> Result<String, String> {
    let mut out = String::with_capacity(word.len());
    let mut rest = word;
    if let Some(after_tilde) = rest.strip_prefix("~/") {
        let home = std::env::var("HOME")
            .map_err(|_| "`HOME` is not set, cannot expand a leading `~/`".to_string())?;
        out.push_str(&home);
        out.push('/');
        rest = after_tilde;
    }
    while let Some(open) = rest.find("${") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find('}') else {
            return Err(format!("unterminated ${{...}} in {word:?}"));
        };
        let name = &after_open[..close];
        if !is_var_name(name) {
            return Err(format!("not a variable name, ${{{name}}} in {word:?}"));
        }
        let value = std::env::var(name).map_err(|_| format!("`${name}` is not set (in {word:?})"))?;
        out.push_str(&value);
        rest = &after_open[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn is_var_name(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_') && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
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

    #[test]
    fn an_env_var_word_is_expanded() {
        std::env::set_var("BASALT_CONFORMANCE_TEST_REF", "/srv/reference");
        assert_eq!(
            expand_word("${BASALT_CONFORMANCE_TEST_REF}/.venv/bin/python").unwrap(),
            "/srv/reference/.venv/bin/python"
        );
        assert_eq!(expand_word("${BASALT_CONFORMANCE_TEST_REF}").unwrap(), "/srv/reference");
        assert_eq!(
            expand_word("a${BASALT_CONFORMANCE_TEST_REF}b${BASALT_CONFORMANCE_TEST_REF}c").unwrap(),
            "a/srv/referenceb/srv/referencec"
        );
        std::env::remove_var("BASALT_CONFORMANCE_TEST_REF");
    }

    #[test]
    fn an_unset_env_var_is_an_error_naming_it() {
        std::env::remove_var("BASALT_CONFORMANCE_TEST_UNSET");
        let err = expand_word("${BASALT_CONFORMANCE_TEST_UNSET}/bin/python").unwrap_err();
        assert!(err.contains("BASALT_CONFORMANCE_TEST_UNSET"), "{err}");
        assert!(expand_word("${BASALT_CONFORMANCE_TEST_UNSET}").is_err());
        assert!(expand_word("${BASALT_CONFORMANCE_TEST_UNSET}${}").is_err());
    }

    #[test]
    fn a_leading_tilde_becomes_the_home_directory() {
        let home = std::env::var("HOME").expect("HOME is set");
        assert_eq!(expand_word("~/x").unwrap(), format!("{home}/x"));
        assert_eq!(expand_word("~/x/y").unwrap(), format!("{home}/x/y"));
    }

    #[test]
    fn a_tilde_anywhere_else_is_left_alone() {
        assert_eq!(expand_word("~").unwrap(), "~");
        assert_eq!(expand_word("~root").unwrap(), "~root");
        assert_eq!(expand_word("/srv/~/x").unwrap(), "/srv/~/x");
        assert_eq!(expand_word("a~/b").unwrap(), "a~/b");
    }

    #[test]
    fn load_expands_the_cmd_words_and_the_cwd() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("targets-expand-{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"python": {"cmd": ["${BASALT_CONFORMANCE_TEST_TWO}/bin/python", "-m", "serve.server", "{port}"],
                           "cwd": "~/work", "env": {}}}"#,
        )
        .unwrap();
        std::env::set_var("BASALT_CONFORMANCE_TEST_TWO", "/srv/reference");
        let home = std::env::var("HOME").expect("HOME is set");
        let python = load(&path).unwrap().remove("python").unwrap();
        assert_eq!(
            python.cmd,
            vec!["/srv/reference/bin/python", "-m", "serve.server", "{port}"]
        );
        assert_eq!(python.cwd, format!("{home}/work"));

        std::env::remove_var("BASALT_CONFORMANCE_TEST_TWO");
        let err = load(&path).unwrap_err();
        assert!(err.contains("BASALT_CONFORMANCE_TEST_TWO"), "{err}");
        assert!(err.contains("python"), "{err}");
    }

    #[test]
    fn the_repository_targets_file_loads_with_its_comment_key() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/targets.json");
        std::env::set_var("BASALT_REF", "/srv/reference");
        let targets = load(&path).unwrap();
        let python = targets.get("python").unwrap();
        assert_eq!(python.cwd, "/srv/reference");
        assert!(
            python
                .cmd
                .first()
                .is_some_and(|word| word.starts_with("/srv/reference/")),
            "{:?}",
            python.cmd
        );
        std::env::remove_var("BASALT_REF");
    }
}
