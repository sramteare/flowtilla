//! LB1: the four built-in engine profiles parse, and the pure rendering of
//! their argv/env templates (`openai_child::profile`).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use flowtilla_config::profile::parse_profiles;
use flowtilla_config::profile::EngineProfile;
use flowtilla_engine::backend::LaunchSpec;
use flowtilla_engine::openai_child::profile::{builtin, builtins, launch_cwd, render_argv, render_env};
use serde_json::json;

/// The cardless refusal, exactly as `NO_CARDS` in `profile.rs` words it.
const NO_CARDS: &str = "no cards: the router assigns the launch's cards before it renders";

/// The fixed launch every golden is rendered with. The model name is `m` and
/// the alias `a`, so no golden can confuse `{alias}` with the model. The flag
/// `--extra` stands for the router's model-entry words
/// (`flowtilla-config`'s `schema.rs:751` copies them verbatim from the config
/// entry): no engine knows them (`vllm serve` exits "unrecognized arguments"),
/// so no golden may carry it. `engine_words` stays as empty as `LaunchSpec::new`
/// made it, so the goldens below are the rendered templates alone;
/// [`engine_words_golden`] carries the one golden that appends them.
fn spec() -> LaunchSpec {
    LaunchSpec::new("m", "/m/x.gguf")
        .with_cards(vec![1])
        .with_flags(vec!["--extra".to_string()])
        .with_shares(vec![1.0])
        .with_port(Some(18123))
        .with_alias(Some("a".to_string()))
        .with_free_vram_mib(vec![40000])
}

/// The same launch over cards `[1, 3]` with NO shares given: the multi-card
/// golden — `{n_cards}` counts the cards and `{shares}` renders one equal
/// share per card.
fn multi_spec() -> LaunchSpec {
    LaunchSpec::new("m", "/m/x.gguf")
        .with_cards(vec![1, 3])
        .with_port(Some(18123))
        .with_alias(Some("a".to_string()))
        .with_free_vram_mib(vec![40000, 20000])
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

/// The same profile shape with a `"cwd"` the parser accepts (a path, no
/// placeholders — P0b refuses a `{...}` span in it).
fn profile_with_cwd(argv: &[&str], cwd: &str) -> EngineProfile {
    let section = json!([{"name": "t",
        "argv": argv,
        "cwd": cwd,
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
    let s = spec().with_save_dir(Some("/srv/flowtilla/slot-saves/a".to_string()));
    // spec()'s --extra must not appear: spec.flags is never appended.
    assert_eq!(
        render_argv(&profile, &s).unwrap(),
        [
            "llama-server",
            "--model",
            "/m/x.gguf",
            "--port",
            "18123",
            "--alias",
            "a",
            "--host",
            "127.0.0.1",
            "--slots",
            "--metrics",
            "--no-webui",
            "--slot-save-path",
            "/srv/flowtilla/slot-saves/a",
            "--tensor-split",
            "1",
        ]
    );
    // CUDA_DEVICE_ORDER=PCI_BUS_ID before CUDA_VISIBLE_DEVICES: CUDA
    // enumerates fastest-first by default, so without it the router's NVML
    // card numbers would address other cards.
    assert_eq!(
        render_env(&profile, &s).unwrap(),
        [
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "1".to_string()),
        ]
    );
}

#[test]
fn save_dir_renders_and_is_refused_unset() {
    let profile = profile_with(&["x", "--dir", "{save_dir}"]);
    let s = spec().with_save_dir(Some("/srv/s".into()));
    assert_eq!(render_argv(&profile, &s).unwrap(), ["x", "--dir", "/srv/s"]);
    assert_eq!(
        render_argv(&profile, &spec()).unwrap_err(),
        "{save_dir}: the launch has no save folder yet; the adapter assigns it before launching"
    );
}

#[test]
fn vllm_golden_argv_and_env() {
    let profile = builtin("vllm").unwrap();
    // --enable-prompt-tokens-details: cached tokens in
    // usage.prompt_tokens_details (vLLM 0.33 entrypoints/common/
    // cli_args.py:156, completion/serving.py:508-509). No --extra.
    assert_eq!(
        render_argv(&profile, &spec()).unwrap(),
        [
            "vllm",
            "serve",
            "/m/x.gguf",
            "--port",
            "18123",
            "--served-model-name",
            "a",
            "--host",
            "127.0.0.1",
            "--tensor-parallel-size",
            "1",
            "--enable-sleep-mode",
            "--enable-prompt-tokens-details",
        ]
    );
    // VLLM_SERVER_DEV_MODE=1: the /sleep and /wake_up dev routes are
    // registered only with it (entrypoints/launchers/api_server/routers.py:46-49;
    // envs.py:171 declares it False).
    assert_eq!(
        render_env(&profile, &spec()).unwrap(),
        [
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("VLLM_SERVER_DEV_MODE".to_string(), "1".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "1".to_string()),
        ]
    );
    let sleep = profile.sleep.clone().unwrap();
    // A bare POST /sleep defaults to level=1 mode="abort", which aborts
    // in-flight requests (vLLM 0.33 entrypoints/serve/dev/sleep/
    // api_router.py:29-30; PauseMode v1/engine/__init__.py:33), so the path
    // pins the query mode=wait — finish in-flight requests first.
    assert_eq!(
        (sleep.sleep_path.as_str(), sleep.wake_path.as_str()),
        ("/sleep?level=1&mode=wait", "/wake_up")
    );
}

#[test]
fn sglang_golden_argv_and_env() {
    let profile = builtin("sglang").unwrap();
    // python3 -m sglang.launch_server (docs get-started/install.mdx:239);
    // --tool-call-parser auto: "auto" is in the flag's choices
    // (srt/server_args.py:404-412); --enable-cache-report cached tokens in
    // usage (srt/arg_groups/fields/serving.py:192). No --extra.
    assert_eq!(
        render_argv(&profile, &spec()).unwrap(),
        [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "/m/x.gguf",
            "--port",
            "18123",
            "--served-model-name",
            "a",
            "--host",
            "127.0.0.1",
            "--tp-size",
            "1",
            "--enable-metrics",
            "--tool-call-parser",
            "auto",
            "--enable-cache-report",
        ]
    );
    assert_eq!(
        render_env(&profile, &spec()).unwrap(),
        [
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "1".to_string()),
        ]
    );
}

#[test]
fn maya_golden_argv_and_env() {
    let profile = builtin("maya").unwrap();
    // argv[0] is `maya`: a launcher on PATH running the checkout's venv
    // python on maya.py (the schema has no cwd). --gpus is one of the few
    // flags a start of an installed config applies (maya.py:8259-8260,
    // 8317-8322) and takes nvidia-smi numbers (maya.py:1463-1467). No --extra.
    assert_eq!(
        render_argv(&profile, &spec()).unwrap(),
        [
            "maya",
            "--gpus",
            "1",
            "--config",
            "/m/x.gguf",
            "--host",
            "127.0.0.1",
            "--port",
            "18123",
        ]
    );
    assert_eq!(render_env(&profile, &spec()).unwrap(), []);
}

#[test]
fn llama_server_multi_card_golden() {
    let profile = builtin("llama_server").unwrap();
    let s = multi_spec().with_save_dir(Some("/srv/flowtilla/slot-saves/a".to_string()));
    // shares [] renders one equal share per card: --tensor-split's parser
    // fills devices the list does not reach with 0.0f (llama.cpp
    // common/arg.cpp:2831-2833), so each card needs its own word and "" is
    // never rendered.
    assert_eq!(
        render_argv(&profile, &s).unwrap(),
        [
            "llama-server",
            "--model",
            "/m/x.gguf",
            "--port",
            "18123",
            "--alias",
            "a",
            "--host",
            "127.0.0.1",
            "--slots",
            "--metrics",
            "--no-webui",
            "--slot-save-path",
            "/srv/flowtilla/slot-saves/a",
            "--tensor-split",
            "1,1",
        ]
    );
    assert_eq!(
        render_env(&profile, &s).unwrap(),
        [
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "1,3".to_string()),
        ]
    );
}

#[test]
fn vllm_multi_card_golden() {
    let profile = builtin("vllm").unwrap();
    assert_eq!(
        render_argv(&profile, &multi_spec()).unwrap(),
        [
            "vllm",
            "serve",
            "/m/x.gguf",
            "--port",
            "18123",
            "--served-model-name",
            "a",
            "--host",
            "127.0.0.1",
            "--tensor-parallel-size",
            "2",
            "--enable-sleep-mode",
            "--enable-prompt-tokens-details",
        ]
    );
    assert_eq!(
        render_env(&profile, &multi_spec()).unwrap(),
        [
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("VLLM_SERVER_DEV_MODE".to_string(), "1".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "1,3".to_string()),
        ]
    );
}

#[test]
fn sglang_multi_card_golden() {
    let profile = builtin("sglang").unwrap();
    assert_eq!(
        render_argv(&profile, &multi_spec()).unwrap(),
        [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            "/m/x.gguf",
            "--port",
            "18123",
            "--served-model-name",
            "a",
            "--host",
            "127.0.0.1",
            "--tp-size",
            "2",
            "--enable-metrics",
            "--tool-call-parser",
            "auto",
            "--enable-cache-report",
        ]
    );
    assert_eq!(
        render_env(&profile, &multi_spec()).unwrap(),
        [
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "1,3".to_string()),
        ]
    );
}

#[test]
fn a_word_with_two_placeholders_and_text_around_them_renders_wholly() {
    let profile = profile_with(&["pre-{port}-{alias}-post"]);
    assert_eq!(render_argv(&profile, &spec()).unwrap(), ["pre-18123-a-post"]);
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
    let no_port = LaunchSpec::new("m", "/m/x.gguf")
        .with_alias(Some("a".to_string()))
        .with_cards(vec![1]);
    let err = render_argv(&profile, &no_port).unwrap_err();
    assert!(err.contains("{port}"), "the refusal must name the placeholder: {err}");
}

#[test]
fn a_missing_alias_refuses_naming_it() {
    let profile = builtin("llama_server").unwrap();
    let no_alias = LaunchSpec::new("m", "/m/x.gguf").with_port(Some(18123));
    let err = render_argv(&profile, &no_alias).unwrap_err();
    assert!(err.contains("{alias}"), "the refusal must name the placeholder: {err}");
}

#[test]
fn the_router_model_entry_flags_never_reach_the_rendered_argv() {
    // spec.flags are the router's model-entry words (--alias, --gpu,
    // --gpu-share, --max-running, --temperature — flowtilla-config's
    // schema.rs:751), which no engine's parser accepts; render_argv returns
    // the rendered template only.
    let profile = profile_with(&["engine", "--keep", "{port}"]);
    let with_flags = LaunchSpec::new("m", "/m/x.gguf")
        .with_port(Some(1))
        .with_flags(vec!["--flag-a".to_string(), "{port}".to_string()]);
    let argv = render_argv(&profile, &with_flags).unwrap();
    assert_eq!(argv, ["engine", "--keep", "1"]);
    assert!(
        !argv.iter().any(|w| w.contains("--flag-a") || w.contains("--alias")),
        "the router's words must not leak into argv: {argv:?}"
    );
}

/// The model's own engine words (`LaunchSpec::engine_words`: shared words then
/// the entry's own, `config.py:350-390`) go on the child's argv last and
/// verbatim — so where a flag repeats, the model's word wins (llama.cpp keeps
/// the last occurrence of a repeated flag: `common/arg.cpp:827-841`).
#[test]
fn engine_words_are_appended_last_and_unrendered() {
    let profile = profile_with(&["engine", "--keep", "{port}"]);
    let s = LaunchSpec::new("m", "/m/x.gguf")
        .with_port(Some(1))
        .with_flags(vec!["--flag-a".to_string()])
        .with_engine_words(vec!["--ctx-size".to_string(), "8192".to_string(), "{port}".to_string()]);
    let argv = render_argv(&profile, &s).unwrap();
    // the profile's {port} renders, the engine word "{port}" stays literal
    // (engine words are rendered by nobody), and both sit after every template
    // word. The trailing "{port}" is engine-word text no engine would accept:
    // render_argv appends verbatim, the engine refuses it at its own parser.
    assert_eq!(argv, ["engine", "--keep", "1", "--ctx-size", "8192", "{port}"]);
    assert!(
        !argv.iter().any(|w| w.contains("--flag-a")),
        "the router's words must not leak into argv: {argv:?}"
    );
}

/// The one golden carrying `engine_words`: the `llama_server` template, byte for
/// byte as `llama_server_golden_argv_and_env` has it, then the model's words.
#[test]
fn engine_words_golden() {
    let profile = builtin("llama_server").unwrap();
    let s = spec()
        .with_engine_words(vec!["--ctx-size".to_string(), "8192".to_string()])
        .with_save_dir(Some("/srv/flowtilla/slot-saves/a".to_string()));
    assert_eq!(
        render_argv(&profile, &s).unwrap(),
        [
            "llama-server",
            "--model",
            "/m/x.gguf",
            "--port",
            "18123",
            "--alias",
            "a",
            "--host",
            "127.0.0.1",
            "--slots",
            "--metrics",
            "--no-webui",
            "--slot-save-path",
            "/srv/flowtilla/slot-saves/a",
            "--tensor-split",
            "1",
            "--ctx-size",
            "8192",
        ]
    );
}

#[test]
fn the_builtin_llama_server_saves_by_default() {
    let save = builtin("llama_server").unwrap().save.unwrap();
    assert_eq!(save.save_path, "/slots/{slot}?action=save");
    assert_eq!(save.restore_path, "/slots/{slot}?action=restore");
    assert_eq!(save.bound_s, 60);
    assert_eq!(save.min_tokens, 1024);
}

#[test]
fn launch_cwd_is_the_profiles_path_or_none() {
    // Some: the path as written — no rendering (P0b refuses a {…} span in a
    // cwd, so there is nothing to render).
    let profile = profile_with_cwd(&["python3", "-m", "sglang.launch_server"], "/opt/sglang");
    assert_eq!(launch_cwd(&profile), Some(std::path::PathBuf::from("/opt/sglang")));
    // None: the profile names no cwd, the child inherits the router's.
    assert_eq!(launch_cwd(&profile_with(&["engine"])), None);
    for profile in builtins() {
        assert_eq!(launch_cwd(&profile), None, "{} writes no cwd", profile.name);
    }
}

#[test]
fn a_launch_with_no_cards_refuses_both_card_placeholders() {
    // An empty CUDA_VISIBLE_DEVICES hides every GPU and
    // --tensor-parallel-size 0 is refused: the router assigns the cards
    // before it renders.
    for word in ["{cards}", "{n_cards}"] {
        let profile = profile_with(&[word]);
        let err = render_argv(&profile, &LaunchSpec::new("m", "/m/x.gguf")).unwrap_err();
        assert_eq!(err, NO_CARDS, "{word} must refuse a cardless launch");
    }
    let cardless = LaunchSpec::new("m", "/m/x.gguf")
        .with_port(Some(18123))
        .with_alias(Some("a".to_string()));
    assert_eq!(render_argv(&builtin("vllm").unwrap(), &cardless).unwrap_err(), NO_CARDS);
    assert_eq!(
        render_env(&builtin("llama_server").unwrap(), &cardless).unwrap_err(),
        NO_CARDS
    );
}

#[test]
fn empty_shares_render_one_equal_share_per_card() {
    let profile = profile_with(&["s={shares}"]);
    let no_shares = LaunchSpec::new("m", "/m/x.gguf").with_cards(vec![1, 3]);
    assert_eq!(render_argv(&profile, &no_shares).unwrap(), ["s=1,1"]);
}

#[test]
fn shares_with_a_count_other_than_the_cards_refuse_naming_both_counts() {
    let profile = profile_with(&["s={shares}"]);
    let mismatched = LaunchSpec::new("m", "/m/x.gguf")
        .with_cards(vec![1, 3])
        .with_shares(vec![0.5]);
    let err = render_argv(&profile, &mismatched).unwrap_err();
    assert_eq!(
        err,
        "{shares}: 1 shares for 2 cards: the router gives one share per card, or none"
    );
}

#[test]
fn a_profile_with_no_env_renders_no_env() {
    let profile = profile_with(&["engine"]);
    assert_eq!(render_env(&profile, &spec()).unwrap(), []);
}

#[test]
fn builtin_health_sections_are_the_ones_the_module_doc_cites() {
    // llama.cpp: 503 while loading (server-http.cpp:395-411), 200 ready
    // (server-context.cpp:5778-5780).
    let llama = builtin("llama_server").unwrap();
    assert_eq!(llama.health.path, "/health");
    assert_eq!(llama.health.loading_status, [503]);
    assert_eq!(llama.health.ready_status, 200);

    // SGLang: 503 while Starting (http_server.py:776-777), 200 ready (:762).
    let sglang = builtin("sglang").unwrap();
    assert_eq!(sglang.health.path, "/health");
    assert_eq!(sglang.health.loading_status, [503]);
    assert_eq!(sglang.health.ready_status, 200);

    // vLLM 0.33: its 503 answers only a dead engine (health.py:32-33) and it
    // does not listen while loading (entry.py:130-142), so a load never
    // answers 503 — no loading status; a 503 means the engine died.
    let vllm = builtin("vllm").unwrap();
    assert_eq!(vllm.health.path, "/health");
    assert!(
        vllm.health.loading_status.is_empty(),
        "vLLM never answers 503 while loading"
    );
    assert_eq!(vllm.health.ready_status, 200);

    // Maya: /health answers 200 also while reloading and unloaded — the
    // status rides in the body (serve/server.py:6178-6187) — readiness
    // unverified, no status code ever means loading.
    let maya = builtin("maya").unwrap();
    assert_eq!(maya.health.path, "/health");
    assert!(
        maya.health.loading_status.is_empty(),
        "no Maya status code means loading"
    );
    assert_eq!(maya.health.ready_status, 200);
}

// No "the four files parse" test here: `builtins()`/`builtin()` above already
// run every embedded file through the one parser (and through its
// `check_placeholders`) — a second parse-everything test would only repeat
// `the_four_builtins_parse_and_name_themselves_by_their_file_stems`.
