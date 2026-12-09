//! The ported tests of the Python reference's `serve/tests/test_config.py` classes `Placements` and `Shapes`, read
//! through [`flowtilla_config::placements::parse_placements`]: a model entry's "placements" as typed values, over
//! whatever card count the server has.
//!
//! Every test names the reference test it ports. `clippy::doc_markdown` is allowed for this file so those lines
//! keep the reference's own spelling, and `unwrap_used`/`expect_used` because a test that cannot fail loudly is no
//! test at all.

#![allow(clippy::doc_markdown, clippy::expect_used, clippy::unwrap_used)]

use flowtilla_config::placements::{parse_placements, GpuMode, Placement, PlacementError, Vision};
use serde_json::{json, Value};

/// The `where` the Python names a model entry's "placements" with.
const AT: &str = "models[0]";

fn parse(value: &Value, cards: u32) -> Result<Vec<Placement>, PlacementError> {
    parse_placements(AT, value, cards)
}

fn ok(value: &Value, cards: u32) -> Vec<Placement> {
    parse(value, cards).unwrap_or_else(|e| panic!("expected the placements to parse, got: {}", e.message))
}

fn refused(value: &Value, cards: u32) -> String {
    match parse(value, cards) {
        Ok(parsed) => panic!("expected a refusal, got {parsed:?}"),
        Err(e) => e.message,
    }
}

/// The option words of a placement that names only its cards ("" for one
/// that names none: the engine chooses).
fn gpu_words(cards: &[u32]) -> Vec<String> {
    if cards.is_empty() {
        return Vec::new();
    }
    let shown = cards.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
    vec!["--gpu".to_string(), shown]
}

/// A placement as written out: no shape, no mode, no shares, no vision.
fn written(group: usize, cards: &[u32]) -> Placement {
    Placement {
        group,
        cards: cards.to_vec(),
        gpu_mode: None,
        gpu_share: None,
        vision: None,
        from_shape: false,
        words: gpu_words(cards),
    }
}

/// The same row, from a shape.
fn stood(group: usize, cards: &[u32]) -> Placement {
    Placement {
        from_shape: true,
        ..written(group, cards)
    }
}

/// The rows of `[{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": "1"}]`, written
/// as they stand or as a shape ("all") stands for the first of them.
fn split_rows(from_shape: bool) -> Vec<Placement> {
    vec![
        Placement {
            gpu_mode: Some(GpuMode::Split),
            words: vec![
                "--gpu".to_string(),
                "0,1".to_string(),
                "--gpu-mode".to_string(),
                "split".to_string(),
            ],
            from_shape,
            ..written(0, &[0, 1])
        },
        written(1, &[1]),
    ]
}

fn groups(placements: &[Placement]) -> Vec<usize> {
    placements.iter().map(|p| p.group).collect()
}

/// Python: tests/test_config.py::Placements::test_the_shape
/// adapted: the Python compares the command-line words; the typed placements carry the same cards and mode.
#[test]
fn the_shape() {
    let parsed = ok(&json!([{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": "1"}]), 2);
    assert_eq!(parsed, split_rows(false));
}

/// Python: tests/test_config.py::Placements::test_the_expansion_is_one_checked_cfg_per_placement
/// adapted: `server.placement_variants` and `server.check_model` are the router's and the engine's; here one
/// placement per written entry, in written order, each with its own cards, mode and vision (None: the engine's "off").
#[test]
fn the_expansion_is_one_checked_cfg_per_placement() {
    let parsed = ok(&json!([{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": "1"}]), 2);
    assert_eq!(groups(&parsed), vec![0, 1]);
    assert_eq!(
        parsed
            .iter()
            .map(|p| (p.cards.clone(), p.gpu_mode, p.gpu_share.clone(), p.vision))
            .collect::<Vec<_>>(),
        vec![
            (vec![0_u32, 1], Some(GpuMode::Split), None, None),
            (vec![1_u32], None, None, None)
        ]
    );
}

/// Python: tests/test_config.py::Placements::test_a_placement_keeps_the_entrys_other_options
/// adapted: the entry's other options (alias, idle-sleep, max-context) are schema.rs's; here a placement keeps its
/// own vision beside the entry's, and the entry's cannot reach it.
#[test]
fn a_placement_keeps_the_entries_other_options() {
    let entry = json!({"alias": "DeepSeek", "idle-sleep": 300, "max-context": 8192, "vision": "dynamic",
                       "placements": [{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": "1", "vision": "2"}]});
    let parsed = ok(&entry["placements"], 2);
    assert_eq!(parsed[0].vision, None);
    assert_eq!(parsed[1].vision, Some(Vision::Card(2)));
    assert_eq!(parsed[1].cards, vec![1]);
    assert_eq!(groups(&parsed), vec![0, 1]);
}

/// Python: tests/test_config.py::Placements::test_the_command_line_wins_over_a_placements_vision
/// adapted: the `--vision` override is cli.rs/schema.rs's; parse_placements is given the placements value alone, so
/// the vision it returns is the one written in the placement and no entry-level one can win over it.
#[test]
fn the_command_line_wins_over_a_placements_vision() {
    let entry = json!({"vision": "cpu",
    "placements": [
        {"gpu": "0,1", "gpu-mode": "split", "vision": "dynamic"},
        {"gpu": "1", "vision": "2"}
    ]});
    let parsed = ok(&entry["placements"], 2);
    assert_eq!(
        (parsed[0].vision, parsed[1].vision),
        (Some(Vision::Dynamic), Some(Vision::Card(2)))
    );
}

/// Python: tests/test_config.py::Placements::test_it_needs_co_resident
/// adapted: the "co-resident" gate is a model-entry rule (schema.rs) and the server section never reaches
/// parse_placements, so this pins that the function does not grow a second gate of its own.
#[test]
fn it_needs_co_resident() {
    let parsed = ok(&json!([{"gpu": "0"}, {"gpu": "1"}]), 2);
    assert_eq!(parsed, vec![written(0, &[0]), written(1, &[1])]);
}

/// Python: tests/test_config.py::Placements::test_the_command_line_can_set_co_resident
/// adapted: as `it_needs_co_resident`, the `--co-resident` flag is cli.rs/schema.rs's; what parses is the same two.
#[test]
fn the_command_line_can_set_co_resident() {
    let parsed = ok(&json!([{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": "1"}]), 2);
    assert_eq!(parsed.len(), 2);
}

/// Python: tests/test_config.py::Placements::test_the_cards_are_not_given_at_the_top_level_too
/// adapted: refusing "gpu"/"gpu-mode"/"gpu-share" beside "placements" in one entry is schema.rs's; here the cards
/// come from the placement objects alone, so the entry's own keys cannot reach them.
#[test]
fn the_cards_are_not_given_at_the_top_level_too() {
    let entry = json!({"gpu": "1", "gpu-mode": "split", "gpu-share": "1",
                       "placements": [{"gpu": "0"}, {"gpu": "1"}]});
    let parsed = ok(&entry["placements"], 2);
    assert_eq!(parsed, vec![written(0, &[0]), written(1, &[1])]);
}

/// Python: tests/test_config.py::Placements::test_the_engine_section_does_not_give_the_cards_either
/// adapted: the "engine" section is schema.rs's; parse_placements is given one placement list and nothing else, so
/// an engine-section "gpu": "all" or "gpu-mode": "pool" cannot reach it (a placement with no gpu names no card).
#[test]
fn the_engine_section_does_not_give_the_cards_either() {
    let entry = json!({"engine": {"gpu": "all", "gpu-mode": "pool"},
                       "placements": [{"vision": "dynamic"}, {"vision": 2}]});
    let parsed = ok(&entry["placements"], 2);
    assert_eq!(
        parsed,
        vec![
            Placement {
                vision: Some(Vision::Dynamic),
                words: vec!["--vision".to_string(), "dynamic".to_string()],
                ..written(0, &[])
            },
            Placement {
                vision: Some(Vision::Card(2)),
                words: vec!["--vision".to_string(), "2".to_string()],
                ..written(1, &[])
            },
        ]
    );
}

/// Python: tests/test_config.py::Placements::test_the_command_line_does_not_give_the_cards_either
/// adapted: `--gpu`/`--gpu-mode`/`--gpu-share` on the command line are cli.rs/schema.rs's; parse_placements takes no
/// command line, so every card and mode it returns is one the config wrote.
#[test]
fn the_command_line_does_not_give_the_cards_either() {
    let parsed = ok(&json!([{"gpu": "1"}, {"gpu": "0,1", "gpu-mode": "split"}]), 2);
    assert_eq!(
        parsed,
        vec![
            written(0, &[1]),
            Placement {
                gpu_mode: Some(GpuMode::Split),
                words: vec![
                    "--gpu".to_string(),
                    "0,1".to_string(),
                    "--gpu-mode".to_string(),
                    "split".to_string()
                ],
                ..written(1, &[0, 1])
            }
        ]
    );
}

/// Python: tests/test_config.py::Placements::test_a_pool_is_not_a_placement
#[test]
fn a_pool_is_not_a_placement() {
    assert_eq!(
        refused(
            &json!([{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": "1", "gpu-mode": "pool"}]),
            2
        ),
        "models[0].placements[1].gpu-mode: pool is not a placement, one model loads one set of cards at a time"
    );
    assert_eq!(
        refused(&json!([{"gpu": "any", "gpu-mode": "pool"}, {"gpu": "1"}]), 2),
        "models[0].placements[0].gpu-mode: pool is not a placement, one model loads one set of cards at a time"
    );
}

/// Python: tests/test_config.py::Placements::test_at_least_two_placements
#[test]
fn at_least_two_placements() {
    let expected = r#"models[0]: "placements" is a list of at least two placements, in the order of preference"#;
    for value in [
        json!([]),
        json!([{"gpu": "0"}]),
        json!("0,1"),
        json!({"gpu": "0"}),
        Value::Null,
    ] {
        assert_eq!(refused(&value, 2), expected);
    }
    assert_eq!(
        refused(&json!([{"gpu": "0"}, null]), 2),
        "models[0].placements[1]: a placement is an object of gpu, gpu-mode, gpu-share, vision"
    );
}

/// Python: tests/test_config.py::Placements::test_only_the_four_settings
#[test]
fn only_the_four_settings() {
    assert_eq!(
        refused(
            &json!([{"gpu": "0,1", "gpu-mode": "split", "max-running": 2}, {"gpu": "1"}]),
            2
        ),
        "models[0].placements[0].max-running: not a placement setting (gpu, gpu-mode, gpu-share, vision)"
    );
}

/// Python: tests/test_config.py::Placements::test_a_placement_is_checked_like_an_entry
#[test]
fn a_placement_is_checked_like_an_entry() {
    assert_eq!(
        refused(&json!([{"gpu": "0,1"}, {"gpu": "1"}]), 2),
        "models[0].placements[0]: gpu 0,1 names 2 cards: set gpu-mode to peer, split or tensor; \
         see docs/configuration/gpus.md"
    );
    assert_eq!(
        refused(&json!([{"gpu": "1", "gpu-mode": "split"}, {"gpu": "0"}]), 2),
        r#"models[0].placements[0]: gpu-mode split: gpu names one card (gpu "1"); a mode needs two or more"#
    );
    assert_eq!(
        refused(
            &json!([{"gpu": "0,1", "gpu-mode": "split", "gpu-share": "3"}, {"gpu": "1"}]),
            2
        ),
        r#"models[0].placements[0]: gpu-share "3": expected one positive number per card of gpu (2 cards), like 3,1"#
    );
}

/// adapted: `config_name` is part of `placement_words`; no Placements/Shapes test writes a key in another case.
#[test]
fn a_key_is_read_in_any_case_and_with_underscores() {
    let parsed = ok(&json!([{"GPU": "0,1", "Gpu_Mode": "split"}, {"gpu": "1"}]), 2);
    assert_eq!(parsed, split_rows(false));
    assert_eq!(
        refused(&json!([{"max_running": 2}, {"gpu": "1"}]), 2),
        "models[0].placements[0].max_running: not a placement setting (gpu, gpu-mode, gpu-share, vision)"
    );
}

/// adapted: the values `placement_words` hands to `option_words` and `check_gpu`; no Placements/Shapes test writes
/// one of them, and the typed rows below are what the rest of the config reads.
#[test]
fn the_written_value_is_parsed_as_typed_values() {
    let parsed = ok(
        &json!([{"gpu": " 0 , 1 ", "gpu-mode": "tensor", "gpu-share": [1, 2.5], "vision": "OFF"},
               {"gpu": 3, "vision": "cpu"}]),
        2,
    );
    assert_eq!(
        parsed,
        vec![
            Placement {
                group: 0,
                cards: vec![0, 1],
                gpu_mode: Some(GpuMode::Tensor),
                gpu_share: Some(vec![1.0, 2.5]),
                vision: Some(Vision::Off),
                from_shape: false,
                words: vec![
                    "--gpu".to_string(),
                    "0 , 1".to_string(),
                    "--gpu-mode".to_string(),
                    "tensor".to_string(),
                    "--gpu-share".to_string(),
                    "1,2.5".to_string(),
                    "--vision".to_string(),
                    "OFF".to_string(),
                ],
            },
            Placement {
                group: 1,
                cards: vec![3],
                gpu_mode: None,
                gpu_share: None,
                vision: Some(Vision::Cpu),
                from_shape: false,
                words: vec![
                    "--gpu".to_string(),
                    "3".to_string(),
                    "--vision".to_string(),
                    "cpu".to_string()
                ],
            },
        ]
    );
}

/// adapted: the refusals `option_words` and `check_gpu` make of a value that is not one of the settings; the Python
/// reaches them through the same `placement_words` call, and their text is the engine's.
#[test]
fn a_value_outside_the_settings_is_refused() {
    assert_eq!(
        refused(&json!([{"gpu": "0", "gpu-mode": true}, {"gpu": "1"}]), 2),
        "models[0].placements[0].gpu-mode: expected a string or number, not True"
    );
    assert_eq!(
        refused(&json!([{"gpu": "0", "gpu-mode": ["split"]}, {"gpu": "1"}]), 2),
        "models[0].placements[0].gpu-mode: one value, not a list"
    );
    assert_eq!(
        refused(&json!([{"gpu": ["0", "1"], "gpu-mode": "split"}, {"gpu": "1"}]), 2),
        "models[0].placements[0].gpu: a number, a list of numbers or a string"
    );
    assert_eq!(
        refused(&json!([{"gpu": "any", "vision": "cuda"}, {"gpu": "1"}]), 2),
        "models[0].placements[0].vision: vision: use one of off, dynamic, cpu or a GPU number, as nvidia-smi \
         numbers them (got 'cuda')"
    );
    assert_eq!(
        refused(&json!([{"gpu": "abc"}, {"gpu": "1"}]), 2),
        "models[0].placements[0]: gpu \"abc\": expected a card number like 0, a list like 0,1 (the first is the \
         main card), or all; see docs/configuration/gpus.md"
    );
    assert_eq!(
        refused(&json!([{"gpu": "0", "gpu-mode": "weird"}, {"gpu": "1"}]), 2),
        "models[0].placements[0]: gpu-mode \"weird\": expected peer, split, tensor or pool; \
         see docs/configuration/gpus.md"
    );
    assert_eq!(
        refused(&json!([{"gpu": "0", "gpu-share": "1"}, {"gpu": "1"}]), 2),
        r#"models[0].placements[0]: gpu-share: gpu names one card (gpu "0"); shares need two or more"#
    );
}

/// adapted: `check_gpu` refuses a gpu that names one card twice, howsoever it is written; no Placements/Shapes test
/// writes one, and the typed cards are what the router chooses over.
#[test]
fn a_card_named_twice_is_refused() {
    assert_eq!(
        refused(&json!([{"gpu": "0,0", "gpu-mode": "split"}, {"gpu": "1"}]), 2),
        "models[0].placements[0]: gpu \"0,0\": expected a card number like 0, a list like 0,1 (the first is the \
         main card), or all; see docs/configuration/gpus.md"
    );
    assert_eq!(
        refused(&json!([{"gpu": "01,1", "gpu-mode": "split"}, {"gpu": "1"}]), 2),
        "models[0].placements[0]: gpu \"01,1\": expected a card number like 0, a list like 0,1 (the first is the \
         main card), or all; see docs/configuration/gpus.md"
    );
}

/// Python: tests/test_config.py::Shapes::test_any_is_one_placement_per_card_in_card_order
/// adapted: `server.placement_variants` is the router's; the cards and the group of every expansion are here.
#[test]
fn any_is_one_placement_per_card_in_card_order() {
    let parsed = ok(&json!([{"gpu": "any"}]), 2);
    assert_eq!(parsed, vec![stood(0, &[0]), stood(0, &[1])]);
    assert_eq!(groups(&parsed), vec![0, 0]);
}

/// Python: tests/test_config.py::Shapes::test_a_shape_keeps_its_group_beside_an_explicit_placement
#[test]
fn a_shape_keeps_its_group_beside_an_explicit_placement() {
    let parsed = ok(&json!([{"gpu": "any"}, {"gpu": "1"}]), 2);
    assert_eq!(parsed, vec![stood(0, &[0]), stood(0, &[1]), written(1, &[1])]);
    assert_eq!(groups(&parsed), vec![0, 0, 1]);
}

/// Python: tests/test_config.py::Shapes::test_all_is_one_placement_on_every_card
#[test]
fn all_is_one_placement_on_every_card() {
    let parsed = ok(&json!([{"gpu": "all", "gpu-mode": "split"}, {"gpu": "1"}]), 2);
    assert_eq!(parsed, split_rows(true));
    assert_eq!(groups(&parsed), vec![0, 1]);
}

/// Python: tests/test_config.py::Shapes::test_all_on_one_card_is_that_card_without_a_gpu_mode
#[test]
fn all_on_one_card_is_that_card_without_a_gpu_mode() {
    let parsed = ok(&json!([{"gpu": "all", "gpu-mode": "split"}]), 1);
    assert_eq!(parsed, vec![stood(0, &[0])]);
    assert_eq!(groups(&parsed), vec![0]);
}

/// Python: tests/test_config.py::Shapes::test_all_needs_split_over_several_cards
#[test]
fn all_needs_split_over_several_cards() {
    assert_eq!(
        refused(&json!([{"gpu": "all"}, {"gpu": "1"}]), 2),
        r#"models[0].placements[0]: "gpu": "all" over 2 cards needs "gpu-mode": "split""#
    );
    assert_eq!(
        refused(&json!([{"gpu": "all", "gpu-mode": "peer"}, {"gpu": "1"}]), 2),
        r#"models[0].placements[0]: "gpu": "all" over 2 cards needs "gpu-mode": "split", not "peer""#
    );
}

/// Python: tests/test_config.py::Shapes::test_an_explicit_list_still_needs_two
#[test]
fn an_explicit_list_still_needs_two() {
    assert_eq!(
        refused(&json!([{"gpu": "0"}]), 2),
        r#"models[0]: "placements" is a list of at least two placements, in the order of preference"#
    );
}

/// Python: tests/test_config.py::Shapes::test_a_shape_refuses_a_vision_card
#[test]
fn a_shape_refuses_a_vision_card() {
    for (shape, given) in [("any", json!("2")), ("all", json!(2))] {
        assert_eq!(
            refused(&json!([{"gpu": shape, "vision": given}, {"gpu": "1"}]), 2),
            format!(
                "models[0].placements[0]: \"vision\": GPU 2 would pin the encoder to one card, and a \"gpu\" shape (\"\
                 {shape}\") leaves the encoder to the model"
            )
        );
    }
}

/// Python: tests/test_config.py::Shapes::test_a_shape_keeps_a_vision_mode
#[test]
fn a_shape_keeps_a_vision_mode() {
    let parsed = ok(&json!([{"gpu": "any", "vision": "dynamic"}]), 2);
    assert_eq!(
        parsed,
        vec![
            Placement {
                vision: Some(Vision::Dynamic),
                words: vec![
                    "--gpu".to_string(),
                    "0".to_string(),
                    "--vision".to_string(),
                    "dynamic".to_string(),
                ],
                ..stood(0, &[0])
            },
            Placement {
                vision: Some(Vision::Dynamic),
                words: vec![
                    "--gpu".to_string(),
                    "1".to_string(),
                    "--vision".to_string(),
                    "dynamic".to_string(),
                ],
                ..stood(0, &[1])
            },
        ]
    );
}

/// Python: tests/test_config.py::Shapes::test_a_shape_refuses_a_gpu_share
#[test]
fn a_shape_refuses_a_gpu_share() {
    assert_eq!(
        refused(&json!([{"gpu": "any", "gpu-share": "1"}, {"gpu": "1"}]), 2),
        r#"models[0].placements[0]: "gpu-share" shares cards of its own; a "gpu" shape ("any") does not take one"#
    );
    assert_eq!(
        refused(
            &json!([{"gpu": "all", "gpu-mode": "split", "gpu-share": "1"}, {"gpu": "1"}]),
            2
        ),
        r#"models[0].placements[0]: "gpu-share" shares cards of its own; a "gpu" shape ("all") does not take one"#
    );
}

/// Python: tests/test_config.py::Shapes::test_a_shape_refuses_a_gpu_mode_on_one_card
#[test]
fn a_shape_refuses_a_gpu_mode_on_one_card() {
    assert_eq!(
        refused(&json!([{"gpu": "any", "gpu-mode": "split"}, {"gpu": "1"}]), 2),
        r#"models[0].placements[0]: gpu-mode split: gpu names one card (gpu "0"); a mode needs two or more"#
    );
}

/// Python: tests/test_config.py::Shapes::test_a_shape_needs_a_card_of_this_server
#[test]
fn a_shape_needs_a_card_of_this_server() {
    assert_eq!(
        refused(&json!([{"gpu": "any"}, {"gpu": "1"}]), 0),
        r#"models[0].placements[0]: "gpu": "any" needs a card of this server, and NVML found none"#
    );
    assert_eq!(
        refused(&json!([{"gpu": "all", "gpu-mode": "split"}]), 0),
        r#"models[0].placements[0]: "gpu": "all" needs a card of this server, and NVML found none"#
    );
}

/// Python: tests/test_config.py::Shapes::test_the_expanded_placements_carry_the_entrys_other_options
/// adapted: the entry's own options and `server.check_model`'s plan are schema.rs's and the engine's; here every
/// card a shape stands for keeps the group of the placement it came from, with the options written in it.
#[test]
fn the_expanded_placements_carry_the_entries_other_options() {
    let parsed = ok(&json!([{"gpu": "any", "vision": "dynamic"}]), 2);
    assert_eq!(
        parsed
            .iter()
            .map(|p| (p.cards.clone(), p.group, p.vision, p.from_shape))
            .collect::<Vec<_>>(),
        vec![
            (vec![0_u32], 0, Some(Vision::Dynamic), true),
            (vec![1_u32], 0, Some(Vision::Dynamic), true)
        ]
    );
}

/// Python: tests/test_config.py::Shapes::test_a_written_out_model_keeps_written_order_without_placement_group
/// adapted: `server.placement_records` is the router's; here a written-out model keeps its written order and every
/// placement its own index as the group, so two written placements stay two groups.
#[test]
fn a_written_out_model_keeps_written_order() {
    let parsed = ok(&json!([{"gpu": "0,1", "gpu-mode": "split"}, {"gpu": "1"}]), 2);
    assert_eq!(groups(&parsed), vec![0, 1]);
    assert!(parsed.iter().all(|p| !p.from_shape));
    assert_eq!(
        parsed.iter().map(|p| p.cards.clone()).collect::<Vec<Vec<u32>>>(),
        vec![vec![0, 1], vec![1]]
    );
}

/// adapted: the card count is an argument, so "any" stands for one placement per card of whatever count the server
/// has; the Python's Shapes class injects 2 and 1 only (`CARDS = 2`, `n=1`).
#[test]
fn any_over_three_cards() {
    let parsed = ok(&json!([{"gpu": "any"}, {"gpu": "1"}]), 3);
    assert_eq!(
        parsed,
        vec![stood(0, &[0]), stood(0, &[1]), stood(0, &[2]), written(1, &[1])]
    );
    assert_eq!(groups(&parsed), vec![0, 0, 0, 1]);
}

/// adapted: as `any_over_three_cards`, for "all": one placement over every card, in card order.
#[test]
fn all_over_three_cards() {
    let parsed = ok(&json!([{"gpu": "all", "gpu-mode": "split"}, {"gpu": "1"}]), 3);
    assert_eq!(
        parsed,
        vec![
            Placement {
                gpu_mode: Some(GpuMode::Split),
                words: vec![
                    "--gpu".to_string(),
                    "0,1,2".to_string(),
                    "--gpu-mode".to_string(),
                    "split".to_string()
                ],
                ..stood(0, &[0, 1, 2])
            },
            written(1, &[1])
        ]
    );
}

/// adapted: as `any_over_three_cards`, for one card: "any" is that one card, and keeps its group.
#[test]
fn any_over_one_card() {
    let parsed = ok(&json!([{"gpu": "any"}, {"gpu": "0"}]), 1);
    assert_eq!(parsed, vec![stood(0, &[0]), written(1, &[0])]);
    assert_eq!(groups(&parsed), vec![0, 1]);
}

/// Python: `serve.engine.vision.check_gpu`: a share is a positive number, and
/// `float("inf")` is not one (`n > 0 and n != float("inf")`).
/// adapted: the Python tests the same check through `check_model`; here it is
/// the placements parser's own card check.
#[test]
fn test_a_share_of_infinity_is_not_a_share() {
    for text in ["inf", "inf,1", "1,inf", "infinity"] {
        let got = refused(
            &json!([{"gpu": "0,1", "gpu-mode": "split", "gpu-share": text}, {"gpu": "0"}]),
            2,
        );
        assert!(
            got.contains(&format!("gpu-share \"{text}\": expected one positive number per card")),
            "{text}: got {got}"
        );
    }
}
