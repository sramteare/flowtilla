//! LB1: the four built-in engine profiles parse, and the pure rendering of
//! their argv/env templates (`openai_child::profile`).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_config::profile::parse_profiles;
use flowtilla_config::profile::EngineProfile;
use flowtilla_engine::backend::LaunchSpec;
use flowtilla_engine::openai_child::profile::{builtin, builtins, render_argv, render_env};
use serde_json::{json, Value};

/// The fixed launch every golden is rendered with.
fn spec() -> LaunchSpec {
    LaunchSpec::new("x", "/m/x.gguf")
        .with_cards(vec![1])
        .with_flags(vec!["--extra".to_string()])
        .with_shares(vec![1.0])
        .with_port(Some(18123))
        .with_alias(Some("x".to_string()))
        .with_free_vram_mib(vec![40000])
}

/// A profile of these argv words and no env, parsed by the one parser.
fn profile_with(argv: &[&str]) -> EngineProfile {
    let section = json!([{"name": "t",
        "argv": argv,
        "env": [],
        "health": {"path": "/health", "loading_status": [], "ready_status": 200},
        "stop": "signals",
        "caps": {"tools": false, "grammar": false, "logprobs": false, "vision": false,
                 "prompt_cache": false, "multi_card": "one"}}]);
    parse_profiles("profiles", &section).unwrap().remove("t").unwrap()
}

#[test]
fn the_four_builtins_parse_and_name_themselves_by_their_file_stems() {
    let profiles = builtins();
    assert_eq!(profiles.len(), 4);
    let mut names: Vec<&str> = profiles.iter().map(|p| p.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["llama_server", "maya", "sglang", "vllm"]);
    for name in ["llama_server", "vllm", "sglang", "maya"] {
        assert_eq!(builtin(name).unwrap().name, name);
    }
    assert!(builtin("no_such_engine").is_none());
}

#[test]
fn llama_server_golden_argv_and_env() {
    let profile = builtin("llama_server").unwrap();
    assert_eq!(
        render_argv(&profile, &spec()).unwrap(),
        [
            "llama-server",
            "--model",
            "/m/x.gguf",
            "--port",
            "18123",
            "--alias",
            "x",
            "--host",
            "127.0.0.1",
            "--slots",
            "--metrics",
            "--no-webui",
            "--tensor-split",
            "1",
            "--extra",
        ]
    );
    assert_eq!(
        render_env(&profile, &spec()).unwrap(),
        [("CUDA_VISIBLE_DEVICES".to_string(), "1".to_string())]
    );
}

#[test]
fn vllm_golden_argv_and_env() {
    let profile = builtin("vllm").unwrap();
    assert_eq!(
        render_argv(&profile, &spec()).unwrap(),
        [
            "vllm",
            "serve",
            "/m/x.gguf",
            "--port",
            "18123",
            "--served-model-name",
            "x",
            "--host",
            "127.0.0.1",
            "--tensor-parallel-size",
            "1",
            "--enable-sleep-mode",
            "--extra",
        ]
    );
    assert_eq!(
        render_env(&profile, &spec()).unwrap(),
        [("CUDA_VISIBLE_DEVICES".to_string(), "1".to_string())]
    );
    let sleep = profile.sleep.clone().unwrap();
    assert_eq!(
        (sleep.sleep_path.as_str(), sleep.wake_path.as_str()),
        ("/sleep", "/wake_up")
    );
}

#[test]
fn sglang_golden_argv_and_env() {
    let profile = builtin("sglang").unwrap();
    assert_eq!(
        render_argv(&profile, &spec()).unwrap(),
        [
            "python",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "/m/x.gguf",
            "--port",
            "18123",
            "--served-model-name",
            "x",
            "--host",
            "127.0.0.1",
            "--tp-size",
            "1",
            "--enable-metrics",
            "--extra",
        ]
    );
    assert_eq!(
        render_env(&profile, &spec()).unwrap(),
        [("CUDA_VISIBLE_DEVICES".to_string(), "1".to_string())]
    );
}

#[test]
fn maya_golden_argv_and_env() {
    let profile = builtin("maya").unwrap();
    assert_eq!(
        render_argv(&profile, &spec()).unwrap(),
        [
            "python",
            "maya.py",
            "--config",
            "/m/x.gguf",
            "--host",
            "127.0.0.1",
            "--port",
            "18123",
            "--extra"
        ]
    );
    assert_eq!(render_env(&profile, &spec()).unwrap(), []);
}

#[test]
fn a_word_with_two_placeholders_and_text_around_them_renders_wholly() {
    let profile = profile_with(&["pre-{port}-{alias}-post"]);
    assert_eq!(render_argv(&profile, &spec()).unwrap(), ["pre-18123-x-post", "--extra"]);
}

#[test]
fn the_card_placeholders_join_three_cards_with_commas() {
    let profile = profile_with(&["c={cards}", "v={free_vram_mib}", "n={n_cards}", "s={shares}"]);
    let many = LaunchSpec::new("m", "/m/x.gguf")
        .with_cards(vec![3, 1, 2])
        .with_shares(vec![0.5, 0.25, 0.25])
        .with_free_vram_mib(vec![40000, 20000, 8000]);
    assert_eq!(
        render_argv(&profile, &many).unwrap(),
        ["c=3,1,2", "v=40000,20000,8000", "n=3", "s=0.5,0.25,0.25"]
    );
}

#[test]
fn a_missing_port_refuses_naming_it() {
    let profile = builtin("vllm").unwrap();
    let no_port = LaunchSpec::new("x", "/m/x.gguf")
        .with_alias(Some("x".to_string()))
        .with_cards(vec![1]);
    let err = render_argv(&profile, &no_port).unwrap_err();
    assert!(err.contains("{port}"), "the refusal must name the placeholder: {err}");
}

#[test]
fn a_missing_alias_refuses_naming_it() {
    let profile = builtin("llama_server").unwrap();
    let no_alias = LaunchSpec::new("x", "/m/x.gguf").with_port(Some(18123));
    let err = render_argv(&profile, &no_alias).unwrap_err();
    assert!(err.contains("{alias}"), "the refusal must name the placeholder: {err}");
}

#[test]
fn flags_are_appended_after_the_rendered_argv_unrendered() {
    let profile = profile_with(&["engine", "--keep", "{port}"]);
    let with_flags = LaunchSpec::new("x", "/m/x.gguf")
        .with_port(Some(1))
        .with_flags(vec!["--flag-a".to_string(), "{port}".to_string()]);
    assert_eq!(
        render_argv(&profile, &with_flags).unwrap(),
        ["engine", "--keep", "1", "--flag-a", "{port}"]
    );
}

#[test]
fn a_profile_with_no_env_renders_no_env() {
    let profile = profile_with(&["engine"]);
    assert_eq!(render_env(&profile, &spec()).unwrap(), []);
}

#[test]
fn health_paths_and_statuses_match_the_payload_fixtures() {
    let llama = builtin("llama_server").unwrap();
    assert_eq!(llama.health.path, "/health");
    assert_eq!(llama.health.loading_status, [503]);
    assert_eq!(llama.health.ready_status, 200);

    let sglang = builtin("sglang").unwrap();
    assert_eq!(sglang.health.path, "/health");
    assert_eq!(sglang.health.loading_status, [503]);
    assert_eq!(sglang.health.ready_status, 200);

    let vllm = builtin("vllm").unwrap();
    assert_eq!(vllm.health.path, "/health");
    assert_eq!(vllm.health.loading_status, [503]);
    assert_eq!(vllm.health.ready_status, 200);

    let maya = builtin("maya").unwrap();
    assert_eq!(maya.health.path, "/health");
    assert_eq!(maya.health.ready_status, 200);
}

#[test]
fn no_embedded_file_carries_a_placeholder_the_parser_does_not_know() {
    for (name, text) in [
        ("llama_server", include_str!("../profiles/llama_server.json")),
        ("vllm", include_str!("../profiles/vllm.json")),
        ("sglang", include_str!("../profiles/sglang.json")),
        ("maya", include_str!("../profiles/maya.json")),
    ] {
        let value: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{name}: not valid JSON: {e}"));
        let parsed = parse_profiles("profiles", &Value::Array(vec![value]));
        assert!(parsed.is_ok(), "{name}: {}", parsed.unwrap_err());
    }
}
