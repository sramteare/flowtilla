//! Tests of the Basalt engine's argv and environment builders
//! (`flowtilla_engine::basalt::argv`).
//!
//! Python: `serve/tests/test_config.py:604-607` (`flag_value`),
//! `serve/tests/test_grammar.py:339-341` (`grammar_words`),
//! `serve/tests/test_server.py:4033-4040` (`debug_gap_words`),
//! `serve/tests/test_server.py:4047-4054` (`debug_trace_words`) and
//! `serve/tests/test_server.py:1195-1201, 1262-1268` (`child_env`), beside the
//! code they assert on (`serve/engine/flags.py:4-12`,
//! `serve/engine/modelfile.py:35-41, 94-135`, `serve/server.py:168-185,
//! 296-305, 455-480`, `serve/engine/process.py:353`,
//! `serve/engine/vision.py:810-816`).
//!
//! The other `flag_value` assertions the grep finds
//! (`serve/tests/test_config.py:126-133, 153-157, 164, 224, 309, 335-336, 561,
//! 715, 761-766`) run on words the config file and the command line built, so
//! they assert on that machinery, not on `flag_value`; the config reader is not
//! this module's, so they are not ported here.

// A test may expect: its own tables and fixtures are bugs, not outcomes.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use flowtilla_engine::backend::LaunchSpec;
use flowtilla_engine::basalt::argv::{self, BasaltOptions, EngineArgv, Vision};

fn words(items: &[&str]) -> Vec<String> {
    items.iter().map(|word| (*word).to_string()).collect()
}

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|word| (*word).to_string()).collect()
}

// --- flags.py:4-12 -------------------------------------------------------

/// `serve/tests/test_config.py:605`: a later `--spec` wins.
#[test]
fn flag_value_takes_the_last_occurrence() {
    let w = words(&["--spec", "3", "--kv", "x", "--spec", "5"]);
    assert_eq!(argv::flag_value(&w, "--spec"), Some("5"));
    assert_eq!(argv::flag_index(&w, "--spec"), Some(4));
}

/// `serve/tests/test_config.py:606`: a flag with no word after it has no value.
#[test]
fn flag_value_without_a_word_after_it_is_none() {
    let w = words(&["--spec"]);
    assert_eq!(argv::flag_value(&w, "--spec"), None);
    assert_eq!(argv::flag_index(&w, "--spec"), Some(0));
}

/// `serve/tests/test_config.py:607`: an absent flag has no value.
#[test]
fn flag_value_of_no_words_is_none() {
    assert_eq!(argv::flag_value(&[], "--spec"), None);
    assert_eq!(argv::flag_value(&words(&["--kv", "int8"]), "--spec"), None);
}

/// flags.py:4-6: the index of the last equal word, never of a `--flag=` word.
#[test]
fn flag_index_finds_the_last_exact_word() {
    let w = words(&["--max-context", "8192", "--kv", "--max-context", "262144"]);
    assert_eq!(argv::flag_index(&w, "--max-context"), Some(3));
    assert_eq!(argv::flag_index(&w, "--kv"), Some(2));
    assert_eq!(argv::flag_value(&w, "--kv"), Some("--max-context"));
    assert_eq!(argv::flag_index(&words(&["--max-context=8192"]), "--max-context"), None);
}

// --- modelfile.py:35-41 --------------------------------------------------

/// modelfile.py:39-40: a budget above zero and no named directory adds the
/// default one inside the model's cache folder.
#[test]
fn conversation_dir_gets_its_default() {
    let w = words(&["--conversation-cache-disk-mib", "32768"]);
    assert_eq!(
        argv::with_conversation_dir(&w, Path::new("/cache/ab12cd34")),
        words(&[
            "--conversation-cache-disk-mib",
            "32768",
            "--conversation-cache-dir",
            "/cache/ab12cd34/conversations"
        ])
    );
}

/// modelfile.py:39: a zero budget adds nothing (`int("0") > 0` is false, and so
/// is `int("0000")` - digits, but all zeroes).
#[test]
fn conversation_dir_stays_absent_for_a_zero_budget() {
    for budget in ["0", "0000"] {
        let w = words(&["--conversation-cache-disk-mib", budget]);
        assert_eq!(
            argv::with_conversation_dir(&w, Path::new("/cache/x")),
            w,
            "budget {budget:?}"
        );
    }
}

/// modelfile.py:39: a budget of non-ASCII digits is above zero - Python's
/// `isdigit` and `int()` read them (`int("１００") == 100`, and mixed scripts
/// too: `int("１00") == 100`), so the default directory is added. The expected
/// answers are the `pydigits` golden's (Python 3.14.4).
#[test]
fn conversation_dir_gets_its_default_for_a_non_ascii_digit_budget() {
    for budget in ["１００", "１０", "１00"] {
        let w = words(&["--conversation-cache-disk-mib", budget]);
        assert_eq!(
            argv::with_conversation_dir(&w, Path::new("/cache/x")),
            words(&[
                "--conversation-cache-disk-mib",
                budget,
                "--conversation-cache-dir",
                "/cache/x/conversations"
            ]),
            "budget {budget:?}"
        );
    }
}

/// modelfile.py:39: `"²"` is a Unicode digit but not a decimal one - Python's
/// `int("²")` raises `ValueError`, so the word never reaches the comparison. Here
/// the helper's `None` answers "not above zero" instead of the panic: a declared
/// difference, not a crash (the `pydigits` docs).
#[test]
fn conversation_dir_stays_absent_for_a_superscript_budget() {
    let w = words(&["--conversation-cache-disk-mib", "²"]);
    assert_eq!(argv::with_conversation_dir(&w, Path::new("/cache/x")), w);
}

/// modelfile.py:39: no budget at all adds nothing.
#[test]
fn conversation_dir_stays_absent_without_a_budget() {
    let w = words(&["--max-context", "8192"]);
    assert_eq!(argv::with_conversation_dir(&w, Path::new("/cache/x")), w);
}

/// modelfile.py:39: a budget that is not digits adds nothing.
#[test]
fn conversation_dir_stays_absent_for_a_non_digit_budget() {
    for budget in ["8G", "-512", "12.5", "", "0x10"] {
        let w = words(&["--conversation-cache-disk-mib", budget]);
        assert_eq!(
            argv::with_conversation_dir(&w, Path::new("/cache/x")),
            w,
            "budget {budget:?}"
        );
    }
}

/// modelfile.py:39: a directory the words already name is left alone.
#[test]
fn conversation_dir_already_named_is_kept() {
    let w = words(&[
        "--conversation-cache-disk-mib",
        "32768",
        "--conversation-cache-dir",
        "/elsewhere/talk",
    ]);
    assert_eq!(argv::with_conversation_dir(&w, Path::new("/cache/x")), w);
}

// --- modelfile.py:104-131 ------------------------------------------------

/// modelfile.py:105-106: the model comes first and the words follow it.
#[test]
fn model_args_start_with_the_model() {
    assert_eq!(
        argv::model_args("/packs/A.basalt", &words(&["--max-context", "8192"]), Vision::Off),
        words(&["--model", "/packs/A.basalt", "--max-context", "8192"])
    );
    assert_eq!(
        argv::model_args("/packs/A.basalt", &[], Vision::Off),
        words(&["--model", "/packs/A.basalt"])
    );
}

/// modelfile.py:118 and :130-131: in-engine vision adds `--vision`.
#[test]
fn model_args_add_the_in_engine_vision_word() {
    assert_eq!(
        argv::model_args("/packs/A.basalt", &["--kv".to_string()], Vision::InEngine),
        words(&["--model", "/packs/A.basalt", "--kv", "--vision"])
    );
}

/// modelfile.py:132-133: a sidecar adds `--vision-external`.
#[test]
fn model_args_add_the_sidecar_word() {
    assert_eq!(
        argv::model_args("/packs/A.basalt", &[], Vision::Sidecar),
        words(&["--model", "/packs/A.basalt", "--vision-external"])
    );
}

/// modelfile.py:130 and :132: a word the args already carry is not added
/// twice.
#[test]
fn model_args_never_repeat_the_vision_word() {
    assert_eq!(
        argv::model_args(
            "/packs/A.basalt",
            &words(&["--vision", "--max-context", "8192"]),
            Vision::InEngine
        ),
        words(&["--model", "/packs/A.basalt", "--vision", "--max-context", "8192"])
    );
    assert_eq!(
        argv::model_args("/packs/A.basalt", &words(&["--vision-external"]), Vision::Sidecar),
        words(&["--model", "/packs/A.basalt", "--vision-external"])
    );
}

// --- server.py:296-305 ---------------------------------------------------

/// server.py:300-304: no cards name no gpu, and no settings add no words.
#[test]
fn plan_args_without_cards_or_settings_add_nothing() {
    let a = words(&["--model", "/packs/A.basalt"]);
    assert_eq!(argv::plan_args(&a, 0, "", ""), a);
}

/// server.py:301: one card is `--gpu 0`: the engine sees only the cards it was
/// given, so they renumber from 0.
#[test]
fn plan_args_of_one_card_names_it_zero() {
    assert_eq!(
        argv::plan_args(&words(&["--model", "/packs/A.basalt"]), 1, "", ""),
        words(&["--model", "/packs/A.basalt", "--gpu", "0"])
    );
}

/// server.py:301-304: three cards renumber to `0,1,2`, then mode and share.
#[test]
fn plan_args_of_three_cards_renumbers_and_adds_the_settings() {
    assert_eq!(
        argv::plan_args(&words(&["--model", "/packs/A.basalt"]), 3, "split", "3,1"),
        words(&[
            "--model",
            "/packs/A.basalt",
            "--gpu",
            "0,1,2",
            "--gpu-mode",
            "split",
            "--gpu-share",
            "3,1"
        ])
    );
}

/// server.py:302-304: a setting with empty text is skipped, one with text is
/// added even without cards.
#[test]
fn plan_args_adds_a_setting_alone() {
    assert_eq!(argv::plan_args(&[], 0, "peer", ""), words(&["--gpu-mode", "peer"]));
    assert_eq!(
        argv::plan_args(&[], 2, "", "1,1"),
        words(&["--gpu", "0,1", "--gpu-share", "1,1"])
    );
}

// --- server.py:168-185 ---------------------------------------------------

/// server.py:177-178: a pool replica takes `--gpu 0` for its own CUDA view.
#[test]
fn replica_args_without_a_conversation_dir() {
    let a = words(&["--model", "/packs/A.basalt", "--gpu", "0,1"]);
    assert_eq!(
        argv::replica_args(&a, "gpu-0"),
        words(&["--model", "/packs/A.basalt", "--gpu", "0,1", "--gpu", "0"])
    );
}

/// server.py:179-181: and its own conversation directory under the shared one.
#[test]
fn replica_args_give_their_own_conversation_dir() {
    let a = words(&[
        "--model",
        "/packs/A.basalt",
        "--conversation-cache-dir",
        "/cache/ab12/conversations",
    ]);
    assert_eq!(
        argv::replica_args(&a, "gpu-3"),
        words(&[
            "--model",
            "/packs/A.basalt",
            "--conversation-cache-dir",
            "/cache/ab12/conversations",
            "--gpu",
            "0",
            "--conversation-cache-dir",
            "/cache/ab12/conversations/gpu-3"
        ])
    );
}

// --- config.py:57-60 -----------------------------------------------------

/// serve/tests/test_grammar.py:339-341: `--grammar on` only for an engine that
/// has the flag, and nothing for an engine we could not ask.
#[test]
fn grammar_words_need_the_engine_to_know_the_flag() {
    assert_eq!(argv::grammar_words(Some(&set(&["--kv"]))), Vec::<String>::new());
    assert_eq!(argv::grammar_words(None), Vec::<String>::new());
    assert_eq!(
        argv::grammar_words(Some(&set(&["--grammar"]))),
        words(&["--grammar", "on"])
    );
}

// --- server.py:403-416 ---------------------------------------------------

/// serve/tests/test_server.py:4035-4040: `--gap-warnings` only with `--debug`,
/// only when the engine knows the flag, and never beside the model's own.
#[test]
fn debug_gap_words_follow_the_python_table() {
    let gap = set(&["--gap-warnings", "--grammar"]);
    let only_grammar = set(&["--grammar"]);
    assert_eq!(argv::debug_gap_words(true, Some(&gap), &[]), words(&["--gap-warnings"]));
    assert_eq!(argv::debug_gap_words(false, Some(&gap), &[]), Vec::<String>::new());
    assert_eq!(
        argv::debug_gap_words(true, Some(&gap), &words(&["--gap-warnings", "10"])),
        Vec::<String>::new()
    );
    assert_eq!(
        argv::debug_gap_words(true, Some(&gap), &words(&["--gap-warnings=10"])),
        Vec::<String>::new()
    );
    assert_eq!(
        argv::debug_gap_words(true, Some(&only_grammar), &[]),
        Vec::<String>::new()
    );
    assert_eq!(argv::debug_gap_words(true, None, &[]), Vec::<String>::new());
}

/// serve/tests/test_server.py:4049-4054: the same table for `--trace-ring`.
#[test]
fn debug_trace_words_follow_the_python_table() {
    let ring = set(&["--trace-ring", "--grammar"]);
    let only_grammar = set(&["--grammar"]);
    assert_eq!(
        argv::debug_trace_words(true, Some(&ring), &[]),
        words(&["--trace-ring"])
    );
    assert_eq!(argv::debug_trace_words(false, Some(&ring), &[]), Vec::<String>::new());
    assert_eq!(
        argv::debug_trace_words(true, Some(&ring), &words(&["--trace-ring", "5"])),
        Vec::<String>::new()
    );
    assert_eq!(
        argv::debug_trace_words(true, Some(&ring), &words(&["--trace-ring=5"])),
        Vec::<String>::new()
    );
    assert_eq!(
        argv::debug_trace_words(true, Some(&only_grammar), &[]),
        Vec::<String>::new()
    );
    assert_eq!(argv::debug_trace_words(true, None, &[]), Vec::<String>::new());
}

// --- server.py:455-480 and process.py:353 --------------------------------

/// The `engine_argv` and `launch` tests' [`BasaltOptions`]: `engine_argv`
/// reads only the four switches, never the vision kind or the cache folder.
fn all_switches_on() -> BasaltOptions {
    BasaltOptions {
        grammar: true,
        more_samplers: true,
        gbnf_grammar: true,
        debug: true,
        vision: Vision::Off,
        cache_dir: PathBuf::from("/cache/x"),
    }
}

fn debug_only() -> BasaltOptions {
    BasaltOptions {
        debug: true,
        ..all_switches_off()
    }
}

fn more_samplers_only() -> BasaltOptions {
    BasaltOptions {
        more_samplers: true,
        ..all_switches_off()
    }
}

fn grammar_only() -> BasaltOptions {
    BasaltOptions {
        grammar: true,
        ..all_switches_off()
    }
}

fn all_switches_off() -> BasaltOptions {
    BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision: Vision::Off,
        cache_dir: PathBuf::from("/cache/x"),
    }
}

/// server.py:457-458, 463-466, 470-471 with `known is None`: every warning
/// prints, in the Python's order, and no engine word is added.
#[test]
fn engine_argv_of_an_engine_we_could_not_ask() {
    let margs = words(&["--model", "/packs/A.basalt"]);
    let got = argv::engine_argv("/usr/bin/basalt", &margs, None, &all_switches_on());
    assert_eq!(
        got,
        EngineArgv {
            argv: words(&["/usr/bin/basalt", "--serve", "--model", "/packs/A.basalt"]),
            warnings: words(&[
                "grammar is on but this engine has no --grammar; requests go without one",
                "--more-samplers is on but this engine has no --more-samplers; a request that sets one is refused",
                "--gbnf-grammar is on but this engine has no --grammar; a grammar request gets a 400",
            ]),
        }
    );
}

/// server.py:459-471 with an engine that knows every flag: the model's own
/// words first, then the grammar words, then the debug words (server.py:480).
#[test]
fn engine_argv_puts_the_model_words_before_the_grammar_words() {
    let known = set(&["--grammar", "--more-samplers", "--gap-warnings", "--trace-ring"]);
    let margs = words(&["--model", "/packs/A.basalt", "--max-context", "8192"]);
    let got = argv::engine_argv("/usr/bin/basalt", &margs, Some(&known), &all_switches_on());
    assert_eq!(
        got.argv,
        words(&[
            "/usr/bin/basalt",
            "--serve",
            "--model",
            "/packs/A.basalt",
            "--max-context",
            "8192",
            "--grammar",
            "on",
            "--more-samplers",
            "on",
            "--gap-warnings",
            "--trace-ring"
        ])
    );
    assert_eq!(got.warnings, Vec::<String>::new());
}

/// server.py:407 and :414: a model that already names `--gap-warnings=5` gets
/// no second one; the flight recorder still comes.
#[test]
fn engine_argv_adds_no_second_gap_warnings() {
    let known = set(&["--gap-warnings", "--trace-ring"]);
    let margs = words(&["--model", "/packs/A.basalt", "--gap-warnings=5"]);
    let got = argv::engine_argv("/usr/bin/basalt", &margs, Some(&known), &debug_only());
    assert_eq!(
        got.argv,
        words(&[
            "/usr/bin/basalt",
            "--serve",
            "--model",
            "/packs/A.basalt",
            "--gap-warnings=5",
            "--trace-ring"
        ])
    );
}

/// server.py:463-467: `--more-samplers` asked of an engine without the flag
/// warns and adds no word.
#[test]
fn engine_argv_refuses_more_samplers_the_engine_lacks() {
    let known = set(&["--grammar"]);
    let got = argv::engine_argv("/usr/bin/basalt", &[], Some(&known), &more_samplers_only());
    assert_eq!(got.argv, words(&["/usr/bin/basalt", "--serve", "--grammar", "on"]));
    assert_eq!(
        got.warnings,
        words(&["--more-samplers is on but this engine has no --more-samplers; a request that sets one is refused"])
    );
}

// --- vision.py:810-816 ---------------------------------------------------

/// serve/tests/test_server.py:1196-1198 and 1263-1268: the chosen cards become
/// the engine's CUDA view, numbered as `nvidia-smi` numbers them.
#[test]
fn child_env_numbers_the_chosen_cards() {
    assert_eq!(
        argv::child_env(&words(&["1"])),
        vec![
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "1".to_string()),
        ]
    );
    assert_eq!(
        argv::child_env(&words(&["0", "1"])),
        vec![
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "0,1".to_string()),
        ]
    );
}

/// serve/tests/test_server.py:1199-1201: with no choice the environment stays
/// as it is, so nothing is added to it.
#[test]
fn child_env_adds_nothing_without_cards() {
    assert_eq!(argv::child_env(&[]), Vec::<(String, String)>::new());
}

// --- the composer for the adapter (LA4) ----------------------------------

fn options(vision: Vision) -> BasaltOptions {
    BasaltOptions {
        grammar: true,
        more_samplers: true,
        gbnf_grammar: false,
        debug: true,
        vision,
        cache_dir: PathBuf::from("/cache/ab12cd34"),
    }
}

/// Every step in the Python's own order: the model, its words, its default
/// conversation directory and vision word, the plan's renumbered cards and gpu
/// settings, then the grammar and debug words (modelfile.py:100-131,
/// server.py:300-304, :459-480, process.py:353).
#[test]
fn launch_writes_the_whole_argv_word_for_word() {
    let spec = LaunchSpec::new("A", "/packs/A.basalt")
        .with_cards(vec![7])
        .with_engine_words(words(&["--conversation-cache-disk-mib", "32768"]))
        .with_gpu_mode(Some("peer".to_string()));
    let known = set(&["--grammar", "--more-samplers", "--gap-warnings", "--trace-ring"]);
    let mut got = argv::launch(&spec, "/usr/bin/basalt", Some(&known), &options(Vision::InEngine));
    assert_eq!(got.len(), 1, "one engine outside pool mode");
    let got = got.remove(0);
    assert_eq!(
        got.argv,
        words(&[
            "/usr/bin/basalt",
            "--serve",
            "--model",
            "/packs/A.basalt",
            "--conversation-cache-disk-mib",
            "32768",
            "--conversation-cache-dir",
            "/cache/ab12cd34/conversations",
            "--vision",
            "--gpu",
            "0",
            "--gpu-mode",
            "peer",
            "--grammar",
            "on",
            "--more-samplers",
            "on",
            "--gap-warnings",
            "--trace-ring"
        ])
    );
    assert_eq!(got.warnings, Vec::<String>::new());
    assert_eq!(
        got.env,
        vec![
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "7".to_string()),
        ]
    );
}

/// Two cards of the plan reach the engine as `--gpu 0,1` with its shares, and
/// the child's environment pins both of them.
#[test]
fn launch_of_two_cards_renumbers_them_and_pins_its_environment() {
    let spec = LaunchSpec::new("A", "/packs/A.basalt")
        .with_cards(vec![2, 5])
        .with_gpu_mode(Some("split".to_string()))
        .with_shares(vec![3.0, 1.0]);
    let known = set(&["--grammar"]);
    let opts = BasaltOptions {
        grammar: true,
        more_samplers: false,
        gbnf_grammar: true,
        debug: false,
        vision: Vision::Sidecar,
        cache_dir: PathBuf::from("/cache/x"),
    };
    let mut got = argv::launch(&spec, "/usr/bin/basalt", Some(&known), &opts);
    assert_eq!(got.len(), 1, "one engine outside pool mode");
    let got = got.remove(0);
    assert_eq!(
        got.argv,
        words(&[
            "/usr/bin/basalt",
            "--serve",
            "--model",
            "/packs/A.basalt",
            "--vision-external",
            "--gpu",
            "0,1",
            "--gpu-mode",
            "split",
            "--gpu-share",
            "3,1",
            "--grammar",
            "on"
        ])
    );
    assert_eq!(got.warnings, Vec::<String>::new());
    assert_eq!(
        got.env,
        vec![
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), "2,5".to_string()),
        ]
    );
}

/// `PL1b`: the launch spec's vision mode is the launch's own - the mode text
/// the config wrote for THIS placement, read the way `build_model` reads it
/// (`serve/server.py:444-449 @ basalt 0db0a4faa`: `"dynamic"` is the in-engine
/// encoder, a mode of `"cpu"` or a card number a sidecar's): the spec's mode
/// wins over the model-wide kind in the options, and the options' kind stands
/// where the spec carries no mode (the lazy drop and a placement that writes
/// none both answer an explicit `"off"` server-side, `serve/server.py:369-375,
/// 443`).
#[test]
fn the_specs_vision_mode_wins_over_the_options_kind() {
    let opts = |vision: Vision| BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision,
        cache_dir: PathBuf::from("/cache/x"),
    };
    let dynamic = LaunchSpec::new("A", "/packs/A.basalt").with_vision(Some("dynamic".to_string()));
    let mut got = argv::launch(&dynamic, "/usr/bin/basalt", None, &opts(Vision::Off));
    assert_eq!(
        got.remove(0).argv,
        words(&["/usr/bin/basalt", "--serve", "--model", "/packs/A.basalt", "--vision"]),
        "the spec's dynamic is the in-engine word over an off option"
    );
    let sidecar = LaunchSpec::new("A", "/packs/A.basalt").with_vision(Some("1".to_string()));
    let mut got = argv::launch(&sidecar, "/usr/bin/basalt", None, &opts(Vision::Off));
    assert_eq!(
        got.remove(0).argv,
        words(&[
            "/usr/bin/basalt",
            "--serve",
            "--model",
            "/packs/A.basalt",
            "--vision-external"
        ]),
        "the spec's card number is a sidecar over an off option"
    );
    let off = LaunchSpec::new("A", "/packs/A.basalt").with_vision(Some("off".to_string()));
    let mut got = argv::launch(&off, "/usr/bin/basalt", None, &opts(Vision::Sidecar));
    assert_eq!(
        got.remove(0).argv,
        words(&["/usr/bin/basalt", "--serve", "--model", "/packs/A.basalt"]),
        "the spec's off stands over a sidecar option"
    );
    let none = LaunchSpec::new("A", "/packs/A.basalt");
    let mut got = argv::launch(&none, "/usr/bin/basalt", None, &opts(Vision::InEngine));
    assert_eq!(
        got.remove(0).argv,
        words(&["/usr/bin/basalt", "--serve", "--model", "/packs/A.basalt", "--vision"]),
        "the model-wide kind stands where the spec carries no mode"
    );
}

/// `PL1b` r3 review (MEDIUM): the config reads a `--vision` mode
/// case-insensitively and keeps the raw word in the placement's words, so the
/// engine's own reading normalizes case too: `"OFF"` is off (no vision word,
/// over a sidecar option) and `"Dynamic"` is the in-engine encoder (over an
/// off option).
#[test]
fn mixed_case_modes_read_as_their_lowercase_selves() {
    let opts = |vision: Vision| BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision,
        cache_dir: PathBuf::from("/cache/x"),
    };
    let upper = LaunchSpec::new("A", "/packs/A.basalt").with_vision(Some("OFF".to_string()));
    let mut got = argv::launch(&upper, "/usr/bin/basalt", None, &opts(Vision::Sidecar));
    assert_eq!(
        got.remove(0).argv,
        words(&["/usr/bin/basalt", "--serve", "--model", "/packs/A.basalt"]),
        "the spec's OFF is off over a sidecar option"
    );
    let mixed = LaunchSpec::new("A", "/packs/A.basalt").with_vision(Some("Dynamic".to_string()));
    let mut got = argv::launch(&mixed, "/usr/bin/basalt", None, &opts(Vision::Off));
    assert_eq!(
        got.remove(0).argv,
        words(&["/usr/bin/basalt", "--serve", "--model", "/packs/A.basalt", "--vision"]),
        "the spec's Dynamic is the in-engine word over an off option"
    );
}

/// No cards: no `--gpu` word (server.py:301 with an empty plan names nothing
/// the engine should renumber) and no environment additions at all
/// (vision.py:813).
#[test]
fn launch_of_no_cards_names_no_gpu_and_adds_no_environment() {
    let spec = LaunchSpec::new("A", "/packs/A.basalt");
    let opts = BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision: Vision::Off,
        cache_dir: PathBuf::from("/cache/x"),
    };
    let mut got = argv::launch(&spec, "/usr/bin/basalt", None, &opts);
    assert_eq!(got.len(), 1, "one engine outside pool mode");
    let got = got.remove(0);
    assert_eq!(
        got.argv,
        words(&["/usr/bin/basalt", "--serve", "--model", "/packs/A.basalt"])
    );
    assert_eq!(got.env, Vec::<(String, String)>::new());
    assert_eq!(got.warnings, Vec::<String>::new());
}

/// server.py:168-185 `replica_configs`: pool mode starts one engine per card,
/// each with `--gpu 0` in its own one-card CUDA view and its own
/// `<dir>/gpu-<card>` conversation folder; the plan's words are skipped, so
/// `--gpu-mode` never reaches the engine (server.py:300-304). The mode text
/// is trimmed on its way (vision.py:747 `gpu_text`).
#[test]
fn launch_of_a_pool_gives_one_entry_per_card() {
    let spec = LaunchSpec::new("A", "/packs/A.basalt")
        .with_cards(vec![2, 5])
        .with_gpu_mode(Some(" pool ".to_string()))
        .with_engine_words(words(&["--conversation-cache-disk-mib", "32768"]));
    let known = set(&["--grammar"]);
    let opts = grammar_only();
    let got = argv::launch(&spec, "/usr/bin/basalt", Some(&known), &opts);
    assert_eq!(got.len(), 2, "one engine per pool card");
    assert_eq!(
        got[0].argv,
        words(&[
            "/usr/bin/basalt",
            "--serve",
            "--model",
            "/packs/A.basalt",
            "--conversation-cache-disk-mib",
            "32768",
            "--conversation-cache-dir",
            "/cache/x/conversations",
            "--gpu",
            "0",
            "--conversation-cache-dir",
            "/cache/x/conversations/gpu-2",
            "--grammar",
            "on",
        ])
    );
    assert_eq!(
        got[1].argv,
        words(&[
            "/usr/bin/basalt",
            "--serve",
            "--model",
            "/packs/A.basalt",
            "--conversation-cache-disk-mib",
            "32768",
            "--conversation-cache-dir",
            "/cache/x/conversations",
            "--gpu",
            "0",
            "--conversation-cache-dir",
            "/cache/x/conversations/gpu-5",
            "--grammar",
            "on",
        ])
    );
    for word in ["--gpu-mode", "--gpu-share", "pool"] {
        assert!(
            !got.iter().any(|entry| entry.argv.iter().any(|w| w == word)),
            "{word} must never reach a pool engine"
        );
    }
    let one = |card: &str| {
        vec![
            ("CUDA_DEVICE_ORDER".to_string(), "PCI_BUS_ID".to_string()),
            ("CUDA_VISIBLE_DEVICES".to_string(), card.to_string()),
        ]
    };
    assert_eq!(got[0].env, one("2"));
    assert_eq!(got[1].env, one("5"));
    assert_eq!(
        got[0].warnings, got[1].warnings,
        "the warnings are the same for each entry"
    );
}

/// backend.rs: `LaunchSpec::flags` are the router's own entry words and never
/// reach the engine; its words are `engine_words` (shared, then own,
/// config.py:350-390).
#[test]
fn launch_never_passes_the_routers_entry_words() {
    let spec = LaunchSpec::new("A", "/packs/A.basalt")
        .with_flags(words(&["--alias", "x", "--max-running", "4"]))
        .with_engine_words(words(&["--max-context", "8192"]));
    let opts = all_switches_off();
    let got = argv::launch(&spec, "/usr/bin/basalt", None, &opts);
    let argv = &got[0].argv;
    for word in ["--alias", "x", "--max-running", "4"] {
        assert!(
            !argv.iter().any(|w| w == word),
            "{word} is a router word, not an engine word"
        );
    }
    assert_eq!(
        *argv,
        words(&[
            "/usr/bin/basalt",
            "--serve",
            "--model",
            "/packs/A.basalt",
            "--max-context",
            "8192"
        ])
    );
}

/// The share text is Python's `%g` per card (`flowtilla_models::pyfmt::g`):
/// a share that needs an exponent prints the Python's way, not `f64`'s plain
/// decimal.
#[test]
fn launch_formats_the_shares_like_python_g() {
    let spec = LaunchSpec::new("A", "/packs/A.basalt")
        .with_cards(vec![0, 1])
        .with_gpu_mode(Some("peer".to_string()))
        .with_shares(vec![3.0, 0.00001]);
    let opts = all_switches_off();
    let got = argv::launch(&spec, "/usr/bin/basalt", None, &opts);
    let argv = &got[0].argv;
    let at = argv::flag_index(argv, "--gpu-share").expect("the shares are named");
    assert_eq!(argv[at + 1], "3,1e-05");
}

/// modelfile.py:101: the model path reaches the engine through
/// `os.path.abspath` — no filesystem access; an already absolute path is
/// unchanged.
#[test]
fn launch_sends_the_model_path_absolute() {
    let opts = all_switches_off();
    let got = argv::launch(&LaunchSpec::new("A", "packs/A.basalt"), "/usr/bin/basalt", None, &opts);
    let argv = &got[0].argv;
    let at = argv::flag_index(argv, "--model").expect("the model is named");
    assert!(
        Path::new(&argv[at + 1]).is_absolute(),
        "{} is not absolute",
        argv[at + 1]
    );
    assert!(argv[at + 1].ends_with("packs/A.basalt"));
    let same = argv::launch(&LaunchSpec::new("A", "/packs/A.basalt"), "/usr/bin/basalt", None, &opts);
    let same = &same[0].argv;
    let at = argv::flag_index(same, "--model").expect("the model is named");
    assert_eq!(same[at + 1], "/packs/A.basalt");
}

/// EU3: the engine argv of a model whose config entry names its own
/// `engine-bin` - built from the model's config the way the server builds
/// it: the merge reads the model's binary (`ModelSettings::get`), the
/// spec carries the entry's words (`LaunchSpec::from_model_spec`).
/// `argv[0]` is THAT model's binary, and the entry's `--engine-bin` word -
/// a router flag (`LaunchSpec::flags`), never an engine word - does not
/// reach the engine's argv.
#[test]
fn the_model_s_own_engine_bin_argv_starts_with_the_model_s_binary() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join("eu3a_engine_bin.json");
    std::fs::write(
        &path,
        r#"{"models": [{"model": "packs/A.basalt", "engine-bin": "/opt/engine-a/basalt"}]}"#,
    )
    .expect("the config writes");
    let loaded = flowtilla_config::schema::load_config_file_with_profiles(&path, 0).expect("the config loads");
    let words = vec!["--config".to_string(), path.display().to_string()];
    let cli = flowtilla_config::cli::parse_server_cli(&words).expect("the command line parses");
    let settings = flowtilla_config::cli::model_settings(&loaded.file, &cli).expect("the merge stands");
    let engine_bin = settings[0].get("--engine-bin").expect("the model's engine-bin");
    assert_eq!(
        engine_bin, "/opt/engine-a/basalt",
        "the merged value is the literal the config entry set, not a derived one"
    );
    let want = engine_bin.to_string();
    let spec = LaunchSpec::from_model_spec(&loaded.models[0]);
    let got = argv::launch(&spec, engine_bin, None, &all_switches_off());
    let launch_argv = &got[0].argv;
    assert_eq!(
        launch_argv.first(),
        Some(&want),
        "argv[0] is the model's binary: {launch_argv:?}"
    );
    assert!(
        !launch_argv.iter().any(|word| word == "--engine-bin"),
        "the entry's --engine-bin word never reaches the engine: {launch_argv:?}"
    );
}
