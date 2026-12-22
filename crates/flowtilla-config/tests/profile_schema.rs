//! The `"profiles"` section and the model entry's "backend"/"profile" keys: the
//! frozen schema (`docs/plan.md` §3, `docs/design.md` §5.6) and its refusals.
//!
//! Adapted, not ported: the Python reads no `"profiles"` section and drives
//! Basalt alone (`docs/plan.md` §4), so no `test_config.py` case covers any of
//! it. What is carried over is the shape of a refusal — the location first, then
//! what is wrong — which is what `serve/config.py` raises.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::needless_pass_by_value,
    clippy::unwrap_used
)]

use std::fs;
use std::path::PathBuf;

use flowtilla_config::profile::{self, BackendKind, CardIndexSpace, MultiCard, PayloadFormat, StopMethod};
use flowtilla_config::schema;
use serde_json::{json, Value};

fn tmp(tag: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("prof_{tag}.json"))
}

fn write(tag: &str, obj: &Value) -> PathBuf {
    let p = tmp(tag);
    fs::write(&p, obj.to_string()).expect("cannot write the test config");
    p
}

/// The file loaded with its profiles kept.
fn loaded(tag: &str, obj: &Value) -> schema::LoadedConfig {
    let p = write(tag, obj);
    schema::load_config_file_with_profiles(&p, 0).expect("the config must load")
}

/// The refusal text of a file that must not load.
fn err_of(tag: &str, obj: &Value) -> String {
    let p = write(tag, obj);
    schema::load_config_file_with_profiles(&p, 0).expect_err("the config must be refused")
}

/// The profile object of [`llama`], mutable, for a test to break on purpose.
fn break_profile(obj: &mut Value) -> &mut serde_json::Map<String, Value> {
    obj["profiles"][0].as_object_mut().expect("the profile is an object")
}

/// One `llama-server` profile carrying every setting, over one `openai_child`
/// model. The profile writes its own "name" once — the list has no outer key to
/// disagree with it — and that name is what a model entry's "profile" names.
fn llama() -> Value {
    json!({
        "version": 2,
        "profiles": [
            {
                "name": "llama",
                "argv": ["llama-server", "--model", "{model_path}", "--port", "{port}", "--alias", "{alias}"],
                "env": [["LLAMA_ARG_CTX", "8192"], ["CUDA_VISIBLE_DEVICES", "{cards}"],
                        ["LLAMA_ARG_NGL", "{free_vram_mib}"]],
                "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
                "slots": {"path": "/slots", "format": "llama_server_json"},
                "metrics": {"path": "/metrics", "format": "prometheus_text"},
                "stop": "quit_then_signals",
                "sleep": {"sleep_path": "/sleep", "wake_path": "/wake"},
                "caps": {"tools": true, "grammar": true, "logprobs": false, "vision": false,
                         "prompt_cache": true, "multi_card": "tensor_parallel"},
                "card_index": "cuda"
            }
        ],
        "models": [{"model": "m.basalt", "alias": "L", "backend": "openai_child", "profile": "llama"}]
    })
}

/// The one profile of [`llama`], by the name it writes inside itself.
fn profile_of(cfg: &schema::LoadedConfig) -> &profile::EngineProfile {
    cfg.profiles.get("llama").expect("the profile is named \"llama\"")
}

/// adapted: the schema freeze itself — every setting of a full profile reaches
/// the struct the generic adapter is driven by. Asserted field by field:
/// [`profile::EngineProfile`] is `#[non_exhaustive]`, so an outside crate cannot
/// build one to compare against.
#[test]
fn a_full_profile_reaches_the_struct() {
    let cfg = loaded("full", &llama());
    assert_eq!(cfg.profiles.len(), 1, "one profile, keyed by its own \"name\"");
    let p = profile_of(&cfg);
    assert_eq!(p.name, "llama");
    assert_eq!(
        p.argv,
        vec![
            "llama-server",
            "--model",
            "{model_path}",
            "--port",
            "{port}",
            "--alias",
            "{alias}"
        ]
    );
    assert_eq!(
        p.env,
        vec![
            ("LLAMA_ARG_CTX".to_string(), "8192".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "{cards}".to_string()),
            ("LLAMA_ARG_NGL".to_string(), "{free_vram_mib}".to_string()),
        ]
    );
    assert_eq!(p.health.path, "/health");
    assert_eq!(p.health.loading_status, vec![503]);
    assert_eq!(p.health.ready_status, 200);
    let slots = p.slots.as_ref().expect("the profile serves slot rows");
    assert_eq!(slots.path, "/slots");
    assert_eq!(slots.format, PayloadFormat::LlamaServerJson);
    let metrics = p.metrics.as_ref().expect("the profile serves metrics");
    assert_eq!(metrics.path, "/metrics");
    assert_eq!(metrics.format, PayloadFormat::PrometheusText);
    assert_eq!(p.stop, StopMethod::QuitThenSignals);
    let sleep = p.sleep.as_ref().expect("the profile has a sleep");
    assert_eq!(sleep.sleep_path, "/sleep");
    assert_eq!(sleep.wake_path, "/wake");
    assert!(p.caps.tools);
    assert!(p.caps.grammar);
    assert!(!p.caps.logprobs);
    assert!(!p.caps.vision);
    assert!(p.caps.prompt_cache);
    assert_eq!(p.caps.multi_card, MultiCard::TensorParallel);
    assert_eq!(p.card_index, CardIndexSpace::Cuda);
}

/// adapted: the model side of the same file — the engine, the profile that
/// drives it, the name `/v1/models` lists, and the launch words.
#[test]
fn the_model_names_its_engine_and_profile() {
    let cfg = loaded("model", &llama());
    assert_eq!(cfg.models.len(), 1);
    let spec = &cfg.models[0];
    assert_eq!(spec.backend, BackendKind::OpenAiChild);
    assert_eq!(spec.profile.as_ref(), Some(profile_of(&cfg)));
    assert_eq!(spec.name, "L", "the alias is the model's name");
    assert_eq!(spec.card_index, CardIndexSpace::Cuda, "the profile's numbering");
    assert_eq!(spec.launch.flags, spec.entry.argv, "today's LaunchSpec flags");
    assert!(
        spec.entry.argv.windows(2).any(|w| w[0] == "--alias" && w[1] == "L"),
        "the entry's own words: {:?}",
        spec.entry.argv
    );
    assert!(
        spec.entry.path.ends_with("m.basalt"),
        "the model file: {}",
        spec.entry.path
    );
}

/// adapted: a profile with no "slots", no "metrics", no "sleep" and no
/// "card_index" — the defaults of the four optional settings.
#[test]
fn the_optional_settings_default_to_none() {
    let mut obj = llama();
    for key in ["slots", "metrics", "sleep", "card_index"] {
        break_profile(&mut obj).remove(key);
    }
    let cfg = loaded("optional", &obj);
    let p = profile_of(&cfg);
    assert!(p.slots.is_none());
    assert!(p.metrics.is_none());
    assert!(p.sleep.is_none());
    assert_eq!(p.card_index, CardIndexSpace::Nvml, "the router's hardware layer");
    assert_eq!(cfg.models[0].card_index, CardIndexSpace::Nvml);
}

/// adapted: a profile that names a working directory — the child starts in it
/// (Maya runs `python maya.py` from its checkout, `docs/design.md` §5.6). The
/// path reaches the struct as written; a profile that writes none carries `None`.
#[test]
fn a_profile_with_a_cwd_parses() {
    let mut obj = llama();
    break_profile(&mut obj).insert("cwd".into(), json!("/opt/llama.cpp"));
    let cfg = loaded("cwd", &obj);
    assert_eq!(profile_of(&cfg).cwd.as_deref(), Some("/opt/llama.cpp"));

    let cfg = loaded("cwd_none", &llama());
    assert_eq!(profile_of(&cfg).cwd, None, "a profile with no \"cwd\" carries none");
}

#[test]
fn a_profile_with_a_service_path_parses() {
    let mut obj = llama();
    break_profile(&mut obj).insert("service_path".into(), json!("/inference"));
    let cfg = loaded("service_path", &obj);
    assert_eq!(profile_of(&cfg).service_path.as_deref(), Some("/inference"));

    let cfg = loaded("service_path_none", &llama());
    assert_eq!(
        profile_of(&cfg).service_path,
        None,
        "a profile with no \"service_path\" carries none"
    );
}

#[test]
fn a_relative_service_path_is_refused() {
    let mut obj = llama();
    break_profile(&mut obj).insert("service_path".into(), json!("inference"));
    let err = err_of("service_path_relative", &obj);
    assert_eq!(
        err,
        r#"profiles[0].service_path: an absolute path such as "/inference""#
    );
}

#[test]
fn a_service_timeout_defaults_to_600_and_takes_a_value() {
    let cfg = loaded("service_timeout_default", &llama());
    assert_eq!(profile_of(&cfg).service_timeout_s, 600);

    let mut obj = llama();
    break_profile(&mut obj).insert("service_timeout_s".into(), json!(1800));
    let cfg = loaded("service_timeout_given", &obj);
    assert_eq!(profile_of(&cfg).service_timeout_s, 1800);
}

#[test]
fn a_service_timeout_out_of_range_is_refused() {
    let mut zero = llama();
    break_profile(&mut zero).insert("service_timeout_s".into(), json!(0));
    let err = err_of("service_timeout_zero", &zero);
    assert_eq!(err, "profiles[0].service_timeout_s: whole seconds from 1 to 86400");

    let mut high = llama();
    break_profile(&mut high).insert("service_timeout_s".into(), json!(86401));
    let err = err_of("service_timeout_high", &high);
    assert_eq!(err, "profiles[0].service_timeout_s: whole seconds from 1 to 86400");
}

/// adapted: a cwd is a path and takes no placeholders — a `{...}` span in it is
/// refused naming the key, where the same span in an `argv` word is the unknown
/// placeholder refusal above.
#[test]
fn a_cwd_with_a_placeholder_is_refused() {
    let mut obj = llama();
    break_profile(&mut obj).insert("cwd".into(), json!("/opt/{foo}"));
    let err = err_of("cwd_placeholder", &obj);
    assert!(
        err.contains("profiles[0].cwd: unknown placeholder '{foo}' (a path takes no placeholders)"),
        "got: {err}"
    );
}

#[test]
fn a_profile_with_a_save_block_parses() {
    let mut obj = llama();
    break_profile(&mut obj).insert(
        "save".into(),
        json!({
            "save_path": "/slots/{slot}?action=save",
            "restore_path": "/slots/{slot}?action=restore"
        }),
    );
    let cfg = loaded("save_default", &obj);
    let save = profile_of(&cfg).save.as_ref().expect("the profile has a save block");
    assert_eq!(save.save_path, "/slots/{slot}?action=save");
    assert_eq!(save.restore_path, "/slots/{slot}?action=restore");
    assert_eq!(save.bound_s, 60);
    assert_eq!(save.min_tokens, 1024);

    let mut obj = llama();
    break_profile(&mut obj).insert(
        "save".into(),
        json!({
            "save_path": "/slots/{slot}?action=save",
            "restore_path": "/slots/{slot}?action=restore",
            "bound_s": 30,
            "min_tokens": 0
        }),
    );
    let cfg = loaded("save_values", &obj);
    let save = profile_of(&cfg).save.as_ref().expect("the profile has a save block");
    assert_eq!(save.bound_s, 30);
    assert_eq!(save.min_tokens, 0);

    let cfg = loaded("save_none", &llama());
    assert_eq!(profile_of(&cfg).save, None);
}

#[test]
fn a_save_block_is_refused_when_malformed() {
    let save_path = "/slots/{slot}?action=save";
    let restore_path = "/slots/{slot}?action=restore";
    let block = |save_path: &str, restore_path: &str| {
        json!({
            "save_path": save_path,
            "restore_path": restore_path
        })
    };

    let mut obj = llama();
    break_profile(&mut obj).insert("save".into(), block("/slots?action=save", restore_path));
    let err = err_of("save_missing_slot", &obj);
    assert_eq!(
        err,
        r#"profiles[0].save.save_path: a path such as "/slots/{slot}?action=save" (it names the slot with {slot})"#
    );

    let mut obj = llama();
    break_profile(&mut obj).insert("save".into(), block(save_path, "slots/{slot}?action=restore"));
    let err = err_of("save_restore_relative", &obj);
    assert_eq!(
        err,
        r#"profiles[0].save.restore_path: a path such as "/slots/{slot}?action=restore" (it names the slot with {slot})"#
    );

    let mut obj = llama();
    break_profile(&mut obj).insert("save".into(), block("/slots/{id}?action=save", restore_path));
    let err = err_of("save_unknown_placeholder", &obj);
    assert_eq!(
        err,
        r"profiles[0].save.save_path: unknown placeholder '{id}' (only {slot})"
    );

    let mut obj = llama();
    let mut save = block(save_path, restore_path);
    save["bound_s"] = json!(0);
    break_profile(&mut obj).insert("save".into(), save);
    let err = err_of("save_bound_zero", &obj);
    assert_eq!(err, "profiles[0].save.bound_s: whole seconds from 1 to 3600");

    let mut obj = llama();
    let mut save = block(save_path, restore_path);
    save["bound_s"] = json!(3601);
    break_profile(&mut obj).insert("save".into(), save);
    let err = err_of("save_bound_high", &obj);
    assert_eq!(err, "profiles[0].save.bound_s: whole seconds from 1 to 3600");

    let mut obj = llama();
    let mut save = block(save_path, restore_path);
    save["min_tokens"] = json!(-1);
    break_profile(&mut obj).insert("save".into(), save);
    let err = err_of("save_min_tokens_negative", &obj);
    assert_eq!(err, "profiles[0].save.min_tokens: a whole number of tokens (0 or more)");

    let mut obj = llama();
    let mut save = block(save_path, restore_path);
    save["x"] = json!(true);
    break_profile(&mut obj).insert("save".into(), save);
    let err = err_of("save_unknown_key", &obj);
    assert_eq!(
        err,
        "profiles[0].save.x: not a save call setting (save_path, restore_path, bound_s, min_tokens)"
    );

    let mut obj = llama();
    break_profile(&mut obj).insert("save".into(), block(save_path, restore_path));
    let _ = break_profile(&mut obj).remove("slots");
    let err = err_of("save_without_slots", &obj);
    assert_eq!(
        err,
        r#"profiles[0].save: needs "slots" (the slot ids to save come from the slot table)"#
    );
}

/// adapted: the three refusals of a profile object — a key that is not a profile
/// setting, a placeholder that is not one of [`profile::PLACEHOLDERS`], and an
/// `argv` with no command in it.
#[test]
fn a_profile_object_is_refused() {
    let mut obj = llama();
    break_profile(&mut obj).insert("bogus".into(), json!(true));
    let err = err_of("bad_key", &obj);
    assert!(
        err.contains(
            "profiles[0].bogus: not a profile setting \
                      (name, argv, env, cwd, health, slots, metrics, stop, sleep, caps, card_index, service_path, service_timeout_s, save)"
        ),
        "got: {err}"
    );

    let mut obj = llama();
    obj["profiles"][0]["argv"][1] = json!("{foo}");
    let err = err_of("bad_placeholder", &obj);
    assert!(
        err.contains(
            "profiles[0].argv[1]: unknown placeholder '{foo}' \
                      (expected {model_path}, {port}, {alias}, {cards}, {free_vram_mib}, {n_cards}, {shares}, {save_dir})"
        ),
        "got: {err}"
    );

    let mut obj = llama();
    obj["profiles"][0]["argv"] = json!([]);
    let err = err_of("empty_argv", &obj);
    assert!(
        err.contains("profiles[0].argv: a profile needs a command to launch"),
        "got: {err}"
    );
}

/// adapted: a `"profiles"` that is not a list — the object shape this replaced,
/// keys as mere locators, is exactly what this refuses.
#[test]
fn a_profiles_that_is_not_a_list_is_refused() {
    let mut obj = llama();
    obj["profiles"] = json!({"llama": {"name": "llama"}});
    let err = err_of("not_a_list", &obj);
    assert!(err.contains("\"profiles\": expected a list of profiles"), "got: {err}");
}

/// adapted: a `{` with no `}` after it is a brace, not a placeholder, and is left
/// alone; a well-formed span that is not one of the seven is refused wherever it
/// sits, in an `argv` word or an `env` value.
#[test]
fn only_wellformed_spans_are_placeholders() {
    let mut obj = llama();
    obj["profiles"][0]["argv"] = json!(["llama-server", "--tmp", "{", "}", "a}b{c"]);
    let cfg = loaded("brace", &obj);
    assert_eq!(
        cfg.profiles.len(),
        1,
        "a brace with no closing one is not a placeholder"
    );

    let mut obj = llama();
    obj["profiles"][0]["env"] = json!([["CUDA_VISIBLE_DEVICES", "{gpu}"]]);
    let err = err_of("env_placeholder", &obj);
    assert!(
        err.contains("profiles[0].env[0][1]: unknown placeholder '{gpu}'"),
        "got: {err}"
    );
}

/// adapted: `{n_cards}` and `{shares}` are placeholders like the other five — a
/// `vLLM` profile's `--tensor-parallel-size {n_cards}` and a `llama-server`
/// profile's `--tensor-split {shares}` parse, and the words reach the templates
/// exactly as written. What they are filled with is the adapter's business
/// (LB1, engine side), so nothing here renders them.
#[test]
fn the_multi_card_placeholders_parse() {
    let obj = json!({
        "version": 2,
        "profiles": [
            {
                "name": "vllm",
                "argv": ["vllm", "serve", "{model_path}", "--port", "{port}",
                         "--served-model-name", "{alias}", "--tensor-parallel-size", "{n_cards}"],
                "env": [],
                "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
                "stop": "signals",
                "caps": {"tools": false, "grammar": false, "logprobs": true, "vision": false,
                         "prompt_cache": true, "multi_card": "tensor_parallel"}
            },
            {
                "name": "llama",
                "argv": ["llama-server", "--model", "{model_path}", "--port", "{port}",
                         "--tensor-split", "{shares}"],
                "env": [["CUDA_VISIBLE_DEVICES", "{cards}"], ["N_CARDS", "{n_cards}"]],
                "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
                "stop": "quit_then_signals",
                "caps": {"tools": true, "grammar": true, "logprobs": false, "vision": false,
                         "prompt_cache": true, "multi_card": "tensor_parallel"}
            }
        ],
        "models": [
            {"model": "v.basalt", "alias": "V", "backend": "openai_child", "profile": "vllm"},
            {"model": "l.basalt", "alias": "L", "backend": "openai_child", "profile": "llama"}
        ]
    });
    let cfg = loaded("multi_card", &obj);
    assert_eq!(cfg.profiles.len(), 2, "both profiles parse");

    let vllm = cfg.profiles.get("vllm").expect("the profile is named \"vllm\"");
    assert!(
        vllm.argv
            .windows(2)
            .any(|w| w[0] == "--tensor-parallel-size" && w[1] == "{n_cards}"),
        "the card count reaches the template as written: {:?}",
        vllm.argv
    );

    let llama = cfg.profiles.get("llama").expect("the profile is named \"llama\"");
    assert!(
        llama
            .argv
            .windows(2)
            .any(|w| w[0] == "--tensor-split" && w[1] == "{shares}"),
        "the per-card shares reach the template as written: {:?}",
        llama.argv
    );
    assert_eq!(
        llama.env,
        vec![
            ("CUDA_VISIBLE_DEVICES".to_string(), "{cards}".to_string()),
            ("N_CARDS".to_string(), "{n_cards}".to_string()),
        ],
        "the two reach an `env` value as they reach an `argv` word"
    );
}

/// adapted: two profiles with one name. Each profile carries its own "name",
/// and the list lets two of them be the same, so the refusal names the name
/// they share, as the duplicate-alias refusal names the alias.
#[test]
fn two_profiles_with_one_name_are_refused() {
    let mut obj = llama();
    let first = obj["profiles"][0].clone();
    obj["profiles"]
        .as_array_mut()
        .expect("the profiles are a list")
        .push(first);
    let err = err_of("duplicate", &obj);
    assert!(
        err.contains("profiles: 'llama' names two profiles: give each its own name"),
        "got: {err}"
    );
}

/// adapted: the refusals of a model entry's "backend" and "profile" — a word that
/// names no engine, an `openai_child` with no profile, and a profile on a model
/// that runs no engine which needs one.
#[test]
fn a_model_entry_is_refused() {
    let mut obj = llama();
    obj["models"][0]["backend"] = json!("llama");
    let err = err_of("bad_backend", &obj);
    assert!(
        err.contains("models[0]: \"backend\": 'llama' is not one of basalt, openai_child"),
        "got: {err}"
    );

    let mut obj = llama();
    obj["models"][0].as_object_mut().expect("the entry").remove("profile");
    let err = err_of("no_profile", &obj);
    assert!(
        err.contains("models[0]: \"backend\": \"openai_child\" needs a \"profile\""),
        "got: {err}"
    );

    let mut obj = llama();
    obj["models"][0].as_object_mut().expect("the entry").remove("backend");
    let err = err_of("no_backend", &obj);
    assert!(
        err.contains(
            "models[0]: \"profile\": 'llama' needs \"backend\": \"openai_child\"; \
                      a Basalt model has no profile"
        ),
        "got: {err}"
    );
}

/// adapted: a "profile" that names none in the section.
#[test]
fn a_profile_that_names_none_is_refused() {
    let mut obj = llama();
    obj["models"][0]["profile"] = json!("nothing");
    let err = err_of("unknown_profile", &obj);
    assert!(
        err.contains("models[0]: \"profile\": 'nothing' names no profile in \"profiles\""),
        "got: {err}"
    );
}

/// flowtilla-only: the four built-in profiles parse in their declared order.
#[test]
fn the_four_builtins_parse() {
    let builtins = profile::builtins();
    let names: Vec<_> = builtins.iter().map(|p| p.name.as_str()).collect();
    assert_eq!(names, vec!["llama_server", "vllm", "sglang", "maya"]);
}

/// flowtilla-only: an openai_child model can name a built-in without a profiles section.
#[test]
fn a_builtin_is_named_without_a_profiles_section() {
    let mut vllm_cfg = None;
    for name in ["llama_server", "vllm", "sglang", "maya"] {
        let obj = json!({
            "version": 2,
            "models": [{"model": "m.basalt", "alias": "V", "backend": "openai_child", "profile": name}]
        });
        let cfg = loaded(&format!("builtin_{name}"), &obj);
        assert!(cfg.profiles.is_empty());
        assert_eq!(cfg.models[0].profile, profile::builtin(name));
        let it = cfg.models[0].profile.as_ref().expect("the built-in profile");
        assert_eq!(it.name, name, "wrong built-in profile name for {name}");
        if name == "vllm" {
            vllm_cfg = Some(cfg);
        }
    }
    let cfg = vllm_cfg.expect("the vllm built-in case");
    let it = cfg.models[0].profile.as_ref().expect("the built-in profile");
    assert_eq!(it.argv[0], "vllm");
    assert_eq!(cfg.models[0].card_index, CardIndexSpace::Nvml);
}

/// flowtilla-only: a file-defined profile overrides a built-in of the same name.
#[test]
fn the_files_own_profile_beats_a_builtin() {
    let mut obj = llama();
    obj["profiles"][0]["name"] = json!("vllm");
    obj["models"][0]["profile"] = json!("vllm");
    let cfg = loaded("own_profile_beats_builtin", &obj);
    let it = cfg.models[0].profile.as_ref().expect("the file's profile");
    assert_eq!(it.argv[0], "llama-server");
    assert_ne!(cfg.models[0].profile, profile::builtin("vllm"));
    assert_eq!(cfg.models[0].card_index, CardIndexSpace::Cuda);
}

/// flowtilla-only: a file with its own "profiles" section still reaches a built-in it does not define.
#[test]
fn a_builtin_is_reached_beside_the_files_own_profiles() {
    let mut obj = llama();
    obj["models"]
        .as_array_mut()
        .expect("the model list")
        .push(json!({"model": "s.basalt", "alias": "S", "backend": "openai_child", "profile": "sglang"}));
    let cfg = loaded("builtin_beside_own_profiles", &obj);
    assert_eq!(cfg.profiles.len(), 1);
    assert!(cfg.profiles.contains_key("llama"));
    let it = cfg.models[0].profile.as_ref().expect("the file's profile");
    assert_eq!(it.argv[0], "llama-server");
    assert_eq!(cfg.models[1].profile, profile::builtin("sglang"));
}

/// flowtilla-only: an unknown name is refused when no profiles section exists.
#[test]
fn an_unknown_name_with_no_profiles_section_is_refused() {
    let obj = json!({
        "version": 2,
        "models": [{"model": "m.basalt", "alias": "V", "backend": "openai_child", "profile": "nothing"}]
    });
    let err = err_of("unknown_without_profiles", &obj);
    assert!(
        err.contains("models[0]: \"profile\": 'nothing' names no profile in \"profiles\""),
        "got: {err}"
    );
}

/// flowtilla-only: a Basalt model cannot select a built-in profile.
#[test]
fn a_builtin_on_a_basalt_model_is_refused() {
    let obj = json!({
        "version": 2,
        "models": [{"model": "m.basalt", "profile": "vllm"}]
    });
    let err = err_of("builtin_on_basalt", &obj);
    assert!(
        err.contains(
            "models[0]: \"profile\": 'vllm' needs \"backend\": \"openai_child\"; a Basalt model has no profile"
        ),
        "got: {err}"
    );
}

/// adapted: a Basalt v2 file — no `"profiles"` section, no "backend", no
/// "profile" — loads exactly as it did before profiles existed, and every model
/// resolves to the code adapter with no profile.
#[test]
fn a_basalt_v2_file_is_unchanged() {
    let obj = json!({
        "version": 2,
        "server": {"co-resident": true},
        "engine": {"max-context": 8192},
        "models": [
            {"model": "a.basalt", "alias": "A", "gpu": "0,1", "gpu-mode": "split", "vision": "cpu"},
            {"model": "b.basalt"}
        ]
    });
    let p = write("basalt", &obj);
    let before = schema::load_config_file(&p).expect("the file loads as it did");
    let after = schema::load_config_file_with_profiles(&p, 0).expect("the file loads with profiles");
    assert_eq!(after.file.server_argv, before.server_argv);
    assert_eq!(after.file.server_argv, vec!["--co-resident".to_string()]);
    assert_eq!(after.file.models.len(), before.models.len());
    assert_eq!(after.profiles.len(), 0, "no \"profiles\" section, no profiles");
    for (spec, entry) in after.models.iter().zip(&before.models) {
        assert_eq!(spec.entry.argv, entry.argv);
        assert_eq!(spec.entry.path, entry.path);
        assert_eq!(spec.entry.shared_words, entry.shared_words);
        assert_eq!(spec.entry.own_words, entry.own_words);
        assert_eq!(spec.backend, BackendKind::Basalt, "the default engine");
        assert_eq!(spec.profile, None, "Basalt is driven in code, so it has no profile");
    }
}

/// adapted: the model's name with no alias is its model file's name, and the
/// launch words carry the per-card settings the entry gave.
#[test]
fn the_name_and_launch_words_come_from_the_entry() {
    let obj = json!({
        "version": 2,
        "models": [{"model": "deepseek.basalt", "gpu-mode": "tensor", "gpu-share": [0.5, 0.5],
                    "vision": "dynamic", "temperature": 0.7}]
    });
    let cfg = loaded("name", &obj);
    let spec = &cfg.models[0];
    assert_eq!(spec.name, "deepseek.basalt", "the model file's name");
    assert_eq!(spec.launch.gpu_mode.as_deref(), Some("tensor"));
    assert_eq!(spec.launch.shares, vec![0.5, 0.5]);
    assert_eq!(spec.launch.vision.as_deref(), Some("dynamic"));
    assert!(
        spec.launch
            .flags
            .windows(2)
            .any(|w| w[0] == "--temperature" && w[1] == "0.7"),
        "the entry's own words are the flags: {:?}",
        spec.launch.flags
    );

    let obj = json!({"version": 2, "models": [{"model": "m.basalt", "alias": "  "}]});
    let cfg = loaded("alias_blank", &obj);
    assert_eq!(cfg.models[0].name, "m.basalt", "a blank alias is no alias");
}
