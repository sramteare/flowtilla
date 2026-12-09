//! Tests of the `LaunchSpec` fields the profile schema needs
//! (`docs/design.md` §5.6 "What P0a must add to `LaunchSpec`"): what a
//! config-resolved model carries into a launch through
//! [`LaunchSpec::from_model_spec`], and what a launch starts with before the
//! router fills in the cards, the port, the alias and the free MiB.
//!
//! Python: no counterpart as a group — `serve/` drives Basalt alone and in
//! code, so it reads no `"profiles"` section (`docs/design.md` §5.6). Every
//! word a field carries is the model entry's own (`serve/config.py`), cited per
//! test.

// A test may expect: the config it writes is its own, and a config that will
// not load is a bug in the test, not a case to answer for.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::Path;

use flowtilla_config::profile::{BackendKind, CardIndexSpace};
use flowtilla_config::schema::{self, ModelSpec};
use flowtilla_engine::backend::LaunchSpec;

/// A Basalt model: no `"backend"` (Basalt is the default,
/// `docs/design.md` §5.6) and every entry word the spec has a field for —
/// `--gpu-mode`, `--gpu-share`, `--vision` — beside an ordinary engine word
/// (`serve/config.py:25`, `MODEL_OPTIONS`; `--vision` is `off|dynamic|cpu|GPU`,
/// `serve/config.py:745`).
const BASALT: &str = r#"{
  "version": 2,
  "models": [{"model": "deepseek.basalt", "alias": "DS", "gpu-mode": "tensor",
              "gpu-share": [0.5, 0.5], "vision": "dynamic", "temperature": 0.7}]
}"#;

/// An `openai_child` model over a profile that names its card numbering
/// (`"card_index": "cuda"`, `docs/design.md` §5.6), with the same three entry
/// words: the profile drives the launch, the entry still carries the words.
const OPENAI_CHILD: &str = r#"{
  "version": 2,
  "profiles": [{"name": "llama",
    "argv": ["llama-server", "--model", "{model_path}", "--port", "{port}", "--alias", "{alias}"],
    "env": [["CUDA_VISIBLE_DEVICES", "{cards}"], ["LLAMA_ARG_NGL", "{free_vram_mib}"]],
    "health": {"path": "/health", "loading_status": [503], "ready_status": 200},
    "stop": "quit_then_signals",
    "caps": {"tools": true, "grammar": true, "logprobs": false, "vision": false,
             "prompt_cache": true, "multi_card": "tensor_parallel"},
    "card_index": "cuda"}],
  "models": [{"model": "m.basalt", "alias": "L", "backend": "openai_child", "profile": "llama",
              "gpu-mode": "tensor", "gpu-share": [1, 1], "vision": "cpu"}]
}"#;

/// The one model of a config text, read the way the router reads it:
/// `ModelSpec` is `#[non_exhaustive]`, so a test cannot build one to compare
/// against — it loads the file the config crate's own reader does (written
/// under the target's tmp dir, as the config crate's tests write theirs).
fn model_of(tag: &str, text: &str) -> ModelSpec {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("launch_spec_{tag}.json"));
    fs::write(&path, text).expect("the test config is written");
    let cfg = schema::load_config_file_with_profiles(&path, 0).expect("the config must load");
    cfg.models.into_iter().next().expect("the config names one model")
}

/// adapted: a Basalt model's spec carries every field the entry gave — its name
/// (`--alias`, `serve/config.py:730`), its pack, its engine words as flags,
/// `--gpu-mode`, the per-card `--gpu-share` (`serve/config.py:771`) and the
/// `--vision` mode (`serve/config.py:745`) — and the numbering of a model with
/// no profile is the router's hardware layer's (`docs/design.md` §5.6: the
/// profile's `"card_index"` defaults to `"nvml"`). The four fields the router
/// owns stay empty or `None`: the placement picks the cards, the router assigns
/// the port and the alias, and the free MiB per card comes from its hardware
/// snapshot (`docs/design.md` §5.6, `docs/plan.md` §3).
#[test]
fn a_basalt_model_spec_carries_every_word_the_entry_gave() {
    let spec = model_of("basalt", BASALT);
    assert_eq!(spec.backend, BackendKind::Basalt, "no \"backend\" is Basalt");
    let launched = LaunchSpec::from_model_spec(&spec);
    assert_eq!(launched.model, "DS", "the alias is the model's name");
    assert!(
        launched.model_path.ends_with("deepseek.basalt"),
        "the model file: {}",
        launched.model_path
    );
    assert_eq!(launched.card_index, CardIndexSpace::Nvml);
    assert_eq!(launched.gpu_mode.as_deref(), Some("tensor"));
    assert_eq!(launched.shares, vec![0.5, 0.5]);
    assert_eq!(launched.vision.as_deref(), Some("dynamic"), "the mode, not a path");
    assert!(
        launched
            .flags
            .windows(2)
            .any(|w| w[0] == "--temperature" && w[1] == "0.7"),
        "the entry's own words are the flags: {:?}",
        launched.flags
    );
    assert!(launched.cards.is_empty(), "the placement picks the cards");
    assert_eq!(launched.port, None, "the router assigns the port");
    assert_eq!(launched.alias, None, "the router assigns the alias");
    assert!(launched.free_vram_mib.is_empty(), "the router hands the MiB in");
}

/// adapted: an `openai_child` model's spec carries the same fields plus the
/// numbering its profile named (`"card_index": "cuda"`), and the profile itself
/// is not the spec's business: the adapter renders it at launch
/// (`docs/design.md` §5.6).
#[test]
fn an_openai_child_model_spec_carries_its_profiles_card_index() {
    let spec = model_of("openai_child", OPENAI_CHILD);
    assert_eq!(spec.backend, BackendKind::OpenAiChild);
    assert!(spec.profile.is_some(), "the profile drives it");
    let launched = LaunchSpec::from_model_spec(&spec);
    assert_eq!(launched.model, "L");
    assert!(launched.model_path.ends_with("m.basalt"), "{}", launched.model_path);
    assert_eq!(launched.card_index, CardIndexSpace::Cuda, "the profile's numbering");
    assert_eq!(launched.gpu_mode.as_deref(), Some("tensor"));
    assert_eq!(launched.shares, vec![1.0, 1.0]);
    assert_eq!(launched.vision.as_deref(), Some("cpu"), "the mode, not a path");
    assert!(launched.cards.is_empty(), "the placement picks the cards");
    assert_eq!(launched.port, None, "the router assigns the port");
    assert_eq!(launched.alias, None, "the router assigns the alias");
    assert!(launched.free_vram_mib.is_empty(), "the router hands the MiB in");
}

/// A model entry carrying both engine word sources: the top-level `"engine"`
/// section's shared words and the entry's own. `from_model_spec` carries them
/// into `LaunchSpec::engine_words` in that order — the shared words first, then
/// the entry's own (`serve/config.py`'s `kept + entry.own_words`,
/// `model_settings`) — while `flags` stay the ROUTER's entry words and never
/// reach a child engine's command line (`docs/design.md` §5.6, LB1 review).
#[test]
fn from_model_spec_carries_engine_words_shared_then_own() {
    let spec = model_of(
        "engine_words",
        r#"{
  "version": 2,
  "engine": {"--kv": "int8"},
  "models": [{"model": "m.basalt", "alias": "M", "max-context": 32768}]
}"#,
    );
    assert_eq!(
        spec.entry.shared_words,
        vec!["--kv".to_string(), "int8".to_string()],
        "the shared engine words"
    );
    assert_eq!(
        spec.entry.own_words,
        vec!["--max-context".to_string(), "32768".to_string()],
        "the entry's own engine words"
    );
    let launched = LaunchSpec::from_model_spec(&spec);
    assert_eq!(
        launched.engine_words,
        vec![
            "--kv".to_string(),
            "int8".to_string(),
            "--max-context".to_string(),
            "32768".to_string()
        ],
        "the shared words then the own words, in order"
    );
}

/// The spec every launch starts from: the model and its pack, nothing else.
/// Each field the router or the profile fills in is empty or `None` here, and
/// the numbering is the default the router's hardware layer reports
/// (`docs/design.md` §5.6).
#[test]
fn a_new_spec_carries_the_model_and_nothing_else() {
    let launched = LaunchSpec::new("A", "/packs/A.basalt");
    assert_eq!(launched.model, "A");
    assert_eq!(launched.model_path, "/packs/A.basalt");
    assert!(launched.cards.is_empty(), "no cards yet");
    assert!(launched.flags.is_empty(), "no words yet");
    assert!(launched.engine_words.is_empty(), "no engine words yet");
    assert_eq!(launched.card_index, CardIndexSpace::Nvml);
    assert_eq!(launched.gpu_mode, None);
    assert!(launched.shares.is_empty(), "no shares yet");
    assert_eq!(launched.vision, None);
    assert_eq!(launched.port, None);
    assert_eq!(launched.alias, None);
    assert!(launched.free_vram_mib.is_empty(), "no MiB yet");
}

/// The `with_*` setters set their own field and leave the others alone: the
/// router builds a launch by chaining them over [`LaunchSpec::new`], so a
/// setter that dropped a field would lose it silently.
#[test]
fn each_setter_sets_its_own_field() {
    let launched = LaunchSpec::new("A", "/packs/A.basalt")
        .with_cards(vec![0, 1])
        .with_flags(vec!["--max-context".to_string(), "8192".to_string()])
        .with_engine_words(vec!["--ctx-size".to_string(), "4096".to_string()])
        .with_card_index(CardIndexSpace::Cuda)
        .with_gpu_mode(Some("tensor".to_string()))
        .with_shares(vec![0.5, 0.5])
        .with_vision(Some("dynamic".to_string()))
        .with_port(Some(8080))
        .with_alias(Some("L".to_string()))
        .with_free_vram_mib(vec![1000, 2000]);
    assert_eq!(launched.cards, vec![0, 1]);
    assert_eq!(launched.flags, vec!["--max-context".to_string(), "8192".to_string()]);
    assert_eq!(
        launched.engine_words,
        vec!["--ctx-size".to_string(), "4096".to_string()]
    );
    assert_eq!(launched.card_index, CardIndexSpace::Cuda);
    assert_eq!(launched.gpu_mode.as_deref(), Some("tensor"));
    assert_eq!(launched.shares, vec![0.5, 0.5]);
    assert_eq!(launched.vision.as_deref(), Some("dynamic"));
    assert_eq!(launched.port, Some(8080));
    assert_eq!(launched.alias.as_deref(), Some("L"));
    assert_eq!(launched.free_vram_mib, vec![1000, 2000]);
    assert_eq!(launched.model, "A", "the setter kept the model");
    assert_eq!(launched.model_path, "/packs/A.basalt", "and the pack");
}
