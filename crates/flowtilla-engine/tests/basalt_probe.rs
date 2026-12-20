//! Tests of the engine-binary probes (`flowtilla_engine::basalt::probe`).
//!
//! Python: the assertions of `serve/tests/test_server.py:1274-1320`
//! (`test_model_plan`: `gpu_text`, `check_gpu`, `model_plan`),
//! `serve/tests/test_config.py:270-277, 576-589, 735-738, 745-750`
//! (`check_engine_flags`) and `serve/tests/test_startup.py:289-299`
//! (`engine_flags_of`), run against the fake engine scripts of
//! `tests/data/basalt_la2/` instead of the mocks those tests patch over.

// A test may expect: the fakes are its own, and a fake that stops answering
// is a bug in the test, not a case to answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use flowtilla_engine::basalt::probe;
use serde_json::{Map, Value};

const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/basalt_la2");

fn fake(name: &str) -> PathBuf {
    Path::new(DIR).join(name)
}

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|word| (*word).to_string()).collect()
}

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|word| (*word).to_string()).collect()
}

/// The argv the fake `--gpu-plan` echoed back into its plan JSON.
fn argv_of(plan: &Map<String, Value>) -> Vec<String> {
    plan["argv"]
        .as_array()
        .expect("the fake echoes its argv")
        .iter()
        .map(|word| word.as_str().expect("argv words are strings").to_string())
        .collect()
}

/// serve/tests/test_server.py:1276-1278: `gpu_text` of a list, a number and
/// `None`.
#[test]
fn gpu_text_answers_like_python() {
    assert_eq!(probe::gpu_text_list(&[0, 1]), "0,1");
    assert_eq!(probe::gpu_text(Some("1")), "1");
    assert_eq!(probe::gpu_text(None), "");
    assert_eq!(probe::gpu_text_list(&[3, 1]), "3,1");
}

/// serve/tests/test_server.py:1279-1281: every accepted `(gpu, gpu-mode,
/// gpu-share)` of `check_gpu` (the `None` of a tuple reads as `gpu_text`'s
/// `""`).
#[test]
fn check_gpu_accepts_the_good_settings() {
    for (gpu, mode, share) in [
        ("", "", ""),
        ("0", "", ""),
        ("1,0", "peer", ""),
        ("0,1", "split", ""),
        ("all", "tensor", ""),
        ("all", "", ""),
        ("0,1", "peer", "3,1"),
        ("0,1", "split", "3,1"),
        ("all", "peer", "1,1,1"),
        ("0,1", "pool", ""),
        ("all", "pool", ""),
    ] {
        let outcome = probe::check_gpu(gpu, mode, share);
        outcome.unwrap();
    }
}

/// serve/tests/test_server.py:1283-1301: every rejected `(gpu, gpu-mode,
/// gpu-share)` of `check_gpu` with its exact `ValueError` text.
#[test]
fn check_gpu_rejects_with_the_exact_texts() {
    let card = |g: &str| -> String {
        format!(
            "gpu \"{g}\": expected a card number like 0, a list like 0,1 (the first is \
             the main card), or all; see docs/configuration/gpus.md"
        )
    };
    let many = |g: &str, n: usize| -> String {
        format!(
            "gpu {g} names {n} cards: set gpu-mode to peer, split or tensor; see \
             docs/configuration/gpus.md"
        )
    };
    let mode_bad = |m: &str| -> String {
        format!(
            "gpu-mode \"{m}\": expected peer, split, tensor or pool; see \
             docs/configuration/gpus.md"
        )
    };
    let one_card_mode =
        |m: &str| -> String { format!("gpu-mode {m}: gpu names one card (gpu \"0\"); a mode needs two or more") };
    let one_card_share = "gpu-share: gpu names one card (gpu \"0\"); shares need two or more".to_string();
    let pool_share = "gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica".to_string();
    let share_bad = |s: &str| -> String {
        format!(
            "gpu-share \"{s}\": expected one positive number per card of gpu (2 cards), \
             like 3,1"
        )
    };
    let all_share = "gpu-share \"-1,1\": expected one positive number per card of gpu, like \
                     3,1"
    .to_string();
    for (gpu, mode, share, want) in [
        ("auto", "", "", card("auto")),
        ("a,b", "", "", card("a,b")),
        ("0,0", "", "", card("0,0")),
        ("-1", "", "", card("-1")),
        ("0,", "", "", card("0,")),
        ("0,1", "", "", many("0,1", 2)),
        ("0,1,2", "", "1,1,1", many("0,1,2", 3)),
        ("0,1", "auto", "", mode_bad("auto")),
        ("0", "pool", "", one_card_mode("pool")),
        ("0,1", "pool", "1,1", pool_share),
        ("0", "peer", "", one_card_mode("peer")),
        ("", "split", "", one_card_mode("split")),
        ("0", "", "1", one_card_share),
        ("0,1", "peer", "3", share_bad("3")),
        ("0,1", "peer", "0,1", share_bad("0,1")),
        ("0,1", "peer", "a,b", share_bad("a,b")),
        ("all", "peer", "-1,1", all_share),
    ] {
        assert_eq!(probe::check_gpu(gpu, mode, share), Err(want));
    }
}

/// serve/tests/test_config.py:270-277 (`test_unknown_engine_key`): the first
/// unknown `--` word is named with its place, value words are not names, and
/// a `None` known set (an unreadable binary) checks nothing.
#[test]
fn check_engine_flags_names_the_unknown_word() {
    let known = set(&["--spec", "--kv"]);
    assert_eq!(
        probe::check_engine_flags(&words(&["--spc", "1"]), Some(&known), "--config c.json"),
        Err("--config c.json: --spc is not an engine flag".to_string())
    );
    assert_eq!(
        probe::check_engine_flags(&words(&["--kv", "int8"]), Some(&known), "x"),
        Ok(())
    );
    assert_eq!(
        probe::check_engine_flags(&words(&["--spec", "-1", "--kv", "int8"]), Some(&known), "x"),
        Ok(())
    );
    assert_eq!(
        probe::check_engine_flags(&words(&["--anything", "1"]), None, "x"),
        Ok(())
    );
    assert_eq!(
        probe::check_engine_flags(&words(&["--kv", "int8", "--kvv", "1"]), Some(&known), "command line"),
        Err("command line: --kvv is not an engine flag".to_string())
    );
}

/// serve/tests/test_config.py:576-579 (`test_negative_value_words`): a
/// negative value word is a value, not a refused name.
#[test]
fn check_engine_flags_takes_negative_values() {
    let known = set(&["--vram-reserve-mib", "--x"]);
    assert_eq!(
        probe::check_engine_flags(&words(&["--vram-reserve-mib", "-1", "--x", "-2"]), Some(&known), "cli"),
        Ok(())
    );
}

/// serve/tests/test_config.py:581-589 (`test_gpu_is_a_server_setting`): the
/// gpu words are server settings even when the engine lists them, a word
/// near them is refused as unknown.
#[test]
fn check_engine_flags_refuses_the_gpu_words() {
    assert_eq!(
        probe::check_engine_flags(&words(&["--peer-device", "1"]), Some(&set(&["--gpu"])), "cli"),
        Err("cli: --peer-device is not an engine flag".to_string())
    );
    assert_eq!(
        probe::check_engine_flags(&words(&["--gpu", "0,1"]), Some(&set(&["--gpu"])), "--config c.json"),
        Err("--config c.json: gpu is a server setting (--gpu, or \"gpu\" in a model entry)".to_string())
    );
    for flag in ["--gpu-mode", "--gpu-share"] {
        let name = flag.trim_start_matches('-');
        assert_eq!(
            probe::check_engine_flags(&words(&[flag, "peer"]), Some(&set(&[flag])), "--config c.json"),
            Err(format!(
                "--config c.json: {name} is a server setting ({flag}, or \"{name}\" in a model entry)"
            ))
        );
    }
    // Unchecked (known=None): the gpu words are refused even though no
    // unknown-flag check runs, while an ordinary unknown flag passes.
    for flag in ["--gpu", "--gpu-mode", "--gpu-share"] {
        let name = flag.trim_start_matches('-');
        assert_eq!(
            probe::check_engine_flags(&words(&[flag, "0,1"]), None, "cli"),
            Err(format!(
                "cli: {name} is a server setting ({flag}, or \"{name}\" in a model entry)"
            ))
        );
    }
    assert_eq!(
        probe::check_engine_flags(&words(&["--anything", "1"]), None, "cli"),
        Ok(())
    );
}

/// serve/tests/test_config.py:735-738 (`test_parallel_is_not_a_setting`) and
/// :745-750 (`test_slot_full_context_is_gone`): words that were server
/// options are now refused as engine flags.
#[test]
fn check_engine_flags_refuses_words_that_are_not_engine_flags() {
    let known = set(&["--max-running", "--max-context"]);
    assert_eq!(
        probe::check_engine_flags(&words(&["--parallel", "2"]), Some(&known), "config"),
        Err("config: --parallel is not an engine flag".to_string())
    );
    assert_eq!(
        probe::check_engine_flags(
            &words(&["--max-running", "4", "--slot-full-context"]),
            Some(&known),
            "command line"
        ),
        Err("command line: --slot-full-context is not an engine flag".to_string())
    );
}

/// serve/tests/test_startup.py:291-293 (`test_the_flags_are_what_the_engine_
/// prints`): the set is the `--` words of the run's stdout (the value word
/// `int8` prints among them is no flag, config.py:44). The fake takes
/// `--list-flags` as its only argument, which pins the argv of :293 too.
#[test]
fn engine_flags_of_keeps_the_long_words() {
    let got = probe::engine_flags_of(&fake("fake_basalt"), probe::LIST_FLAGS_TIMEOUT)
        .expect("the fake lists flags")
        .expect("the fake can be run");
    assert_eq!(
        got,
        set(&[
            "--list-flags",
            "--gpu-plan",
            "--gpu",
            "--gpu-mode",
            "--gpu-share",
            "--kv",
            "--max-context"
        ])
    );
}

/// serve/tests/test_startup.py:296-298: `("", 2)`, `("--kv\n", 2)` and
/// `("", 0)` all raise the same error, with config.py:46's exact message.
#[test]
fn engine_flags_of_answers_the_three_not_listings() {
    for name in [
        "fake_basalt_noflags",
        "fake_basalt_failing_plan",
        "fake_basalt_plan_error",
    ] {
        let bin = fake(name);
        let err = probe::engine_flags_of(&bin, probe::LIST_FLAGS_TIMEOUT)
            .err()
            .unwrap_or_else(|| panic!("{name} lists no flags and must be an error"));
        assert_eq!(
            err.to_string(),
            format!(
                "{} does not list its flags (--list-flags): rebuild the engine",
                bin.to_string_lossy()
            )
        );
    }
}

/// `serve/tests/test_startup.py:299`: a missing binary is not an error, it
/// leaves the flags unchecked.
#[test]
fn engine_flags_of_leaves_a_missing_binary_unchecked() {
    let missing = Path::new(DIR).join("no_such_engine");
    assert_eq!(
        probe::engine_flags_of(&missing, probe::LIST_FLAGS_TIMEOUT).expect("unchecked"),
        None
    );
}

/// config.py:41-43: a binary that outlives the timeout counts as one that
/// cannot be run — and the timeout must be waited out, not hung on.
#[test]
fn engine_flags_of_answers_a_timeout_with_none() {
    let bin = fake("fake_basalt_slow");
    let started = Instant::now();
    let got = probe::engine_flags_of(&bin, Duration::from_secs(1)).expect("timeout reads None");
    assert!(got.is_none());
    assert!(
        started.elapsed() >= Duration::from_millis(900),
        "the timeout was cut short: {:?}",
        started.elapsed()
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "the timeout was ignored: {:?}",
        started.elapsed()
    );
}

/// config.py:41-43 with a grandchild: the child exits at once but leaves
/// `sleep 30` holding the inherited stdout, so the pipe never closes. The
/// deadline still decides — Python's `TimeoutExpired` path answers `None`,
/// long before the grandchild ends (the test does not wait for the sleep).
#[test]
fn engine_flags_of_answers_a_held_pipe_with_none() {
    let bin = fake("fake_basalt_grandchild");
    let started = Instant::now();
    let got = probe::engine_flags_of(&bin, Duration::from_secs(1)).expect("a held pipe reads unchecked");
    assert!(got.is_none());
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "the read outlived the deadline: {:?}",
        started.elapsed()
    );
}

/// config.py:41-43 with a waiting grandchild: a non-exec wrapper that
/// backgrounds `sleep 60` and waits for it outlives the timeout as a
/// grandchild when only the direct child is killed. The probe must return
/// unchecked and the grandchild (by the pid its pid file records, never by
/// name) must be gone from /proc afterwards.
#[test]
fn engine_flags_of_timeout_kills_the_grandchild() {
    let pid_file = Path::new(DIR).join("grandchild.pid");
    let _ = std::fs::remove_file(&pid_file);
    let bin = fake("fake_basalt_grandchild_waiting");
    let started = Instant::now();
    let got = probe::engine_flags_of(&bin, Duration::from_secs(1)).expect("timeout reads None");
    assert!(got.is_none(), "a timed-out probe reads unchecked");
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "the timeout was ignored: {:?}",
        started.elapsed()
    );
    let pid_text = std::fs::read_to_string(&pid_file).expect("the wrapper records its grandchild's pid");
    let pid: u32 = pid_text.trim().parse().expect("the recorded pid parses");
    let mut still_alive = true;
    let poll_until = Instant::now() + Duration::from_secs(3);
    while Instant::now() < poll_until {
        if !Path::new(&format!("/proc/{pid}")).exists() {
            still_alive = false;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    if still_alive {
        // Clean up the leak the assertion is about, then fail on the record.
        let _ = std::process::Command::new("kill")
            .arg("-9")
            .arg(pid.to_string())
            .status();
    }
    let _ = std::fs::remove_file(&pid_file);
    assert!(!still_alive, "grandchild pid {pid} survived the probe timeout");
}

/// serve/tests/test_server.py:1300-1303: `model_plan` answers with the plan
/// and runs `[bin, --model, path, <words>, --gpu-plan, --gpu, <gpu>]`.
#[test]
fn model_plan_builds_the_argv_and_reads_the_plan() {
    let bin = fake("fake_basalt");
    let bin_str = bin.to_string_lossy().to_string();
    let plan = probe::model_plan(
        &bin,
        "/m.basalt",
        "1,0",
        &words(&["--kv", "int8"]),
        "",
        "",
        probe::GPU_PLAN_TIMEOUT,
    )
    .expect("the fake plans");
    assert_eq!(plan["devices"], Value::from("1,0"));
    assert_eq!(
        argv_of(&plan),
        words(&[
            &bin_str,
            "--model",
            "/m.basalt",
            "--kv",
            "int8",
            "--gpu-plan",
            "--gpu",
            "1,0"
        ])
    );
}

/// serve/tests/test_server.py:1305-1309: `--gpu`, `--gpu-mode` and
/// `--gpu-share` follow `--gpu-plan` in that order, values behind flags.
#[test]
fn model_plan_appends_the_gpu_words_in_order() {
    let bin = fake("fake_basalt");
    let bin_str = bin.to_string_lossy().to_string();
    let plan = probe::model_plan(&bin, "/m.basalt", "1,0", &[], "peer", "3,1", probe::GPU_PLAN_TIMEOUT)
        .expect("the fake plans");
    assert_eq!(
        argv_of(&plan),
        words(&[
            &bin_str,
            "--model",
            "/m.basalt",
            "--gpu-plan",
            "--gpu",
            "1,0",
            "--gpu-mode",
            "peer",
            "--gpu-share",
            "3,1"
        ])
    );
    assert_eq!(plan["mode"], Value::from("peer"));
    assert_eq!(plan["shares"], Value::from("3,1"));
}

/// serve/tests/test_server.py:1311-1312: with nothing to say about the gpu
/// the argv stops at `--gpu-plan`.
#[test]
fn model_plan_runs_bare_when_no_gpu_word_is_set() {
    let bin = fake("fake_basalt");
    let bin_str = bin.to_string_lossy().to_string();
    let plan = probe::model_plan(&bin, "/m.basalt", "", &[], "", "", probe::GPU_PLAN_TIMEOUT).expect("the fake plans");
    assert_eq!(argv_of(&plan), words(&[&bin_str, "--model", "/m.basalt", "--gpu-plan"]));
    assert_eq!(plan["devices"], Value::from("0"));
}

/// serve/tests/test_server.py:1314-1315 (and vision.py:65-66): a plan that
/// carries its own `"error"` raises it, exit code 0 and all.
#[test]
fn model_plan_raises_the_error_the_plan_carries() {
    assert_eq!(
        probe::model_plan(
            &fake("fake_basalt_plan_error"),
            "/m.basalt",
            "",
            &[],
            "",
            "",
            probe::GPU_PLAN_TIMEOUT
        ),
        Err("no room on card 0".to_string())
    );
}

/// vision.py:65-66 with Python's truthiness: a plan whose `error` is `0.0`
/// carries no error (`fake_basalt_zero_error`), so the plan stands.
#[test]
fn model_plan_takes_a_zero_error_for_no_error() {
    let plan = probe::model_plan(
        &fake("fake_basalt_zero_error"),
        "/m.basalt",
        "",
        &[],
        "",
        "",
        probe::GPU_PLAN_TIMEOUT,
    )
    .expect("a 0.0 error is no error");
    assert_eq!(plan["devices"], Value::from("0"));
}

/// vision.py:68 with a signal death: Python's `returncode` is minus the
/// signal number, and `fake_basalt_segv` dies of `SIGSEGV`, so the exit-code
/// text names `(exit code -11)`.
#[test]
fn model_plan_names_a_signal_death_as_its_negative_number() {
    let err = probe::model_plan(
        &fake("fake_basalt_segv"),
        "/m.basalt",
        "",
        &[],
        "",
        "",
        probe::GPU_PLAN_TIMEOUT,
    )
    .expect_err("a run killed by a signal plans nothing");
    assert!(err.contains("(exit code -11)"), "{err}");
}

/// serve/tests/test_server.py:1317-1318 (and vision.py:60, 67-68): no plan
/// and a non-zero exit raise the `error: ` line of the stderr, trimmed.
#[test]
fn model_plan_raises_the_error_lines_of_the_stderr() {
    assert_eq!(
        probe::model_plan(
            &fake("fake_basalt_failing_plan"),
            "/m.basalt",
            "3",
            &[],
            "",
            "",
            probe::GPU_PLAN_TIMEOUT
        ),
        Err("gpu 3 is not a card".to_string())
    );
}

/// `serve/tests/test_server.py:1320` (and vision.py:58-59): a binary that
/// cannot be run, or answers too late, makes the `could not check` text.
#[test]
fn model_plan_cannot_check_without_an_answer() {
    let bin = fake("fake_basalt_slow");
    let started = Instant::now();
    assert_eq!(
        probe::model_plan(&bin, "/m.basalt", "", &[], "", "", Duration::from_secs(1)),
        Err(format!("{} could not check this model's flags", bin.to_string_lossy()))
    );
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "the timeout was ignored: {:?}",
        started.elapsed()
    );
    let missing = Path::new(DIR).join("no_such_engine");
    assert_eq!(
        probe::model_plan(&missing, "/m.basalt", "", &[], "", "", probe::GPU_PLAN_TIMEOUT),
        Err(format!(
            "{} could not check this model's flags",
            missing.to_string_lossy()
        ))
    );
}

/// vision.py:79 with the stderr of `serve/tests/test_server.py:1317`: a group
/// the engine answers `unknown argument: <flag>` for is refused; one it
/// plans for is not.
#[test]
fn flag_refused_reads_the_unknown_argument_line() {
    let bin = fake("fake_basalt");
    assert!(probe::flag_refused(
        &bin,
        "/m.basalt",
        &words(&["--bogus"]),
        probe::GPU_PLAN_TIMEOUT
    ));
    assert!(!probe::flag_refused(
        &bin,
        "/m.basalt",
        &words(&["--kv", "int8"]),
        probe::GPU_PLAN_TIMEOUT
    ));
}

/// vision.py:77-78: a binary that cannot be run refuses nothing.
#[test]
fn flag_refused_is_false_without_a_run() {
    let missing = Path::new(DIR).join("no_such_engine");
    assert!(!probe::flag_refused(
        &missing,
        "/m.basalt",
        &words(&["--bogus"]),
        probe::GPU_PLAN_TIMEOUT
    ));
}

/// vision.py:79: the line is looked for with `group[0]`, so a refusal of
/// another flag does not refuse the group's first word.
#[test]
fn flag_refused_names_the_groups_first_word() {
    let bin = fake("fake_basalt");
    assert!(!probe::flag_refused(
        &bin,
        "/m.basalt",
        &words(&["--x", "--bogus"]),
        probe::GPU_PLAN_TIMEOUT
    ));
}
