//! EU10 step A: replay the committed wire transcripts. Every
//! `*.wire` file under `tests/data/wire/<version>/` is parsed record
//! by record; the wire profile is picked from the pre-READY `INFO`
//! lines exactly as the READY handshake picks it, and every `<` line
//! is classified exactly as the live pump does: the reader's
//! `not_understood_with` classifier under that profile (the profile's
//! `pmatch_turn` flag), nothing more. Engine chatter such as
//! `Loading model` or `CUDA: ...` and blank lines count zero live,
//! so they replay clean. Every `>` line must start with a command
//! word `wire::Command` produces.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};

use base64::Engine as _;
use flowtilla_engine::basalt::backend::reader;
use flowtilla_engine::basalt::wire_profile;

const KNOWN_COMMANDS: &[&str] = &[
    "GEN", "GENI", "GENT", "PROMPT", "PROMPTI", "PMATCH", "PFREE", "SGEN", "SGENI", "BGEN", "BGENI", "STOP", "BSTOP",
    "BYIELD", "VRAM", "SLEEP", "WAKE", "TRACE", "ENC", "ENCV", "STATS", "QUIT",
];

fn corpus_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/wire")
}

fn collect_wires(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("the corpus dir {}: {e}", dir.display()))
        .map(|entry| entry.expect("a corpus entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_wires(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "wire") {
            out.push(path);
        }
    }
}

/// The profile the handshake would pick from this transcript's
/// pre-READY `INFO` lines, through the one `wire_profile::profile_for`
/// the handshake calls. The replay passes no BUILD.json: transcripts
/// carry none, so a transcript without `INFO engine=` uses the same
/// fallback as live. A version newer than every verified range replays
/// under the newest profile, as the handshake would with the override.
fn profile_of(lines: &[&str]) -> bool {
    let mut info_lines: Vec<&str> = Vec::new();
    for line in lines {
        let Some(text) = line.strip_prefix("< ") else {
            continue;
        };
        if text.starts_with("INFO ") {
            info_lines.push(text);
        } else if text.starts_with("READY") {
            break;
        }
    }
    wire_profile::profile_for(&info_lines, None, false)
        .or_else(|_| wire_profile::profile_for(&info_lines, None, true))
        .expect("the newest profile always picks")
        .pmatch_turn
}

fn failure(file: &str, line: usize, text: &str) -> String {
    format!("{file}:{line}: {text}")
}

/// Check one transcript, returning one failure per bad line.
fn check_transcript(file: &str, text: &str) -> Vec<String> {
    let lines: Vec<&str> = text.lines().collect();
    let mut failures = Vec::new();
    if !lines
        .first()
        .is_some_and(|first| first.starts_with("# flowtilla wire tap v1 model=") && first.contains(" generation="))
    {
        failures.push(failure(file, 1, "missing or malformed wire-tap header"));
    }
    let pmatch_turn = profile_of(&lines);
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        let number = i + 1;
        if let Some(command) = line.strip_prefix("> ") {
            let word = command.split_whitespace().next().unwrap_or("");
            if !KNOWN_COMMANDS.contains(&word) {
                failures.push(failure(
                    file,
                    number,
                    &format!("unknown command word {word:?} in {line}"),
                ));
            }
        } else if let Some(count) = line.strip_prefix(">raw ") {
            let Ok(n) = count.parse::<usize>() else {
                failures.push(failure(file, number, &format!("malformed >raw count in {line}")));
                i += 1;
                continue;
            };
            let Some(encoded) = lines.get(i + 1) else {
                failures.push(failure(file, number, "a >raw record with no base64 line"));
                break;
            };
            match base64::engine::general_purpose::STANDARD.decode(encoded) {
                Ok(bytes) if bytes.len() == n => {}
                Ok(bytes) => failures.push(failure(
                    file,
                    number,
                    &format!(">raw {n} decoded to {} bytes", bytes.len()),
                )),
                Err(error) => failures.push(failure(file, number, &format!(">raw body is not base64: {error}"))),
            }
            i += 2;
            continue;
        } else if let Some(engine_line) = line.strip_prefix("< ") {
            if reader::not_understood_with(engine_line, pmatch_turn).is_some() {
                failures.push(failure(
                    file,
                    number,
                    &format!("not understood under this profile: {engine_line}"),
                ));
            }
        } else if !line.starts_with("# ") {
            failures.push(failure(file, number, &format!("unknown transcript record: {line}")));
        }
        i += 1;
    }
    failures
}

fn replay_dir(dir: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    collect_wires(dir, &mut files);
    if files.is_empty() {
        return Err(format!("no .wire transcripts under {}", dir.display()));
    }
    let mut failures = Vec::new();
    for path in &files {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let text =
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("the transcript at {}: {e}", path.display()));
        failures.extend(check_transcript(&name, &text));
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("\n"))
    }
}

#[test]
fn wire_replay_committed_corpus_replays_clean() {
    replay_dir(&corpus_root()).expect("every committed transcript replays clean");
}

#[test]
fn wire_replay_chatter_and_blank_lines_replay_clean() {
    // Live, the pump classifies with reader::not_understood_with only:
    // engine chatter and a blank line count zero even though
    // EngineLine::parse answers Other for them.
    let text = "# flowtilla wire tap v1 model=chatter generation=1\n\
                < INFO engine=0.0.1\n\
                < Loading model\n\
                < CUDA: device 0\n\
                < \n\
                < READY 4096 stop\n\
                < T 111\n";
    assert!(
        check_transcript("chatter.wire", text).is_empty(),
        "chatter and a blank line replay clean"
    );
}

#[test]
fn wire_replay_planted_unknown_word_fails_naming_file_and_line() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/wire_replay_plant");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the plant dir creates");
    std::fs::write(
        dir.join("planted.wire"),
        "# flowtilla wire tap v1 model=planted generation=1\n\
         < INFO engine=0.0.1\n\
         < READY 4096 stop\n\
         < ENCM 3 ok\n",
    )
    .expect("the planted transcript writes");
    let err = replay_dir(&dir).expect_err("a planted unknown word must fail the replay");
    assert!(err.contains("planted.wire:4"), "the failure names file:line: {err}");
    assert!(err.contains("ENCM 3 ok"), "the failure names the line: {err}");
}

#[test]
fn wire_replay_pmatch_turn_fails_on_v07_and_passes_on_v010() {
    let transcript = |version: &str| {
        format!(
            "# flowtilla wire tap v1 model=pmatch generation=1\n< INFO engine={version}\n< READY 4096 stop\n< PMATCH 1 3:4:turn\n"
        )
    };
    let failures = check_transcript("v07.wire", &transcript("0.7.2"));
    assert!(
        failures
            .iter()
            .any(|f| f.contains("v07.wire:4") && f.contains("3:4:turn")),
        "a :turn PMATCH fails on v07: {failures:?}"
    );
    assert!(
        check_transcript("v010.wire", &transcript("0.10.0")).is_empty(),
        "the same PMATCH passes on v010"
    );
}

#[test]
fn wire_replay_bad_raw_count_and_unknown_command_fail() {
    let text = "# flowtilla wire tap v1 model=x generation=1\n< INFO engine=0.0.1\n< READY 4096 stop\n> FROB 1\n> PROMPT 3\n>raw 3\nYWI=\n";
    let failures = check_transcript("bad.wire", text);
    assert!(
        failures.iter().any(|f| f.contains("bad.wire:4")),
        "unknown command: {failures:?}"
    );
    assert!(
        failures.iter().any(|f| f.contains("bad.wire:6")),
        "wrong raw count: {failures:?}"
    );
}
