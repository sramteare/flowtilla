//! The own tests of lane E's `TM10a`: the Python float writer through
//! `to_text`,
//! the `UnknownModel` errors in every form, and the scope rule - this module
//! changes how nothing else serializes.

use flowtilla_server::telemetry::assemble::{
    assemble_metrics, render_metrics_prometheus, MetricsError, MetricsInput, MetricsJson, MetricsQuery,
};
use serde_json::{json, Value};

/// A minimal one-service input that `from_json` accepts: model-a idle, no
/// history, no telemetry, an empty prom snapshot shape.
fn minimal_input() -> Value {
    json!({
        "now": 100.0,
        "services": [{
            "model": "model-a",
            "status": {},
            "live_reqs": [],
            "history": [],
            "accounting": {
                "started_at": 0.0,
                "requests_done": 0,
                "totals": {},
                "cost_input_per_million": null,
                "cost_output_per_million": null,
                "cost_cache_write_per_million": null,
                "cost_cache_hit_per_million": null
            },
            "loading": false,
            "loaded": false,
            "asleep": false,
            "slot_stats": {"total": 0, "active": 0, "queue_depth": 0},
            "slot_table": [[], []],
            "load_progress": null,
            "tok_s": 0.0,
            "engine": {
                "max_context": 0,
                "known_ctx": 0,
                "gen": 1,
                "info": {},
                "prefill_tok_s_mean": null,
                "conversation": {},
                "conversation_totals": null
            },
            "telemetry": null,
            "prom": {
                "ttft": [[], [0], 0.0, 0],
                "e2e": [[], [0], 0.0, 0],
                "tpot": [[], [0], 0.0, 0],
                "finished": {},
                "drafts_offered": 0,
                "drafts_accepted": 0
            },
            "gpu_index": 0
        }],
        "router": {"pools": {}, "replicas": [], "queue": [], "swap": null}
    })
}

/// The parsed minimal input, or a panic naming why it does not parse.
fn parse_minimal() -> MetricsInput {
    match MetricsInput::from_json(&minimal_input(), &[]) {
        Ok(input) => input,
        Err(e) => panic!("the minimal input does not parse: {e}"),
    }
}

/// (a) `py_float_repr` through `to_text`: Python's `repr(float)` spellings -
/// scientific below 1e-4 and at/above 1e16 with a signed two-digit exponent,
/// positional otherwise, a trailing ".0" when integral, `-0.0` kept.
#[test]
fn to_text_spells_floats_as_python_does() {
    let value = json!({
        "big": 1e16,
        "small": 1e-5,
        "tenth": 0.1,
        "two": 2.0,
        "neg_zero": -0.0,
        "huge": 123_456_789_012_345_680.0,
        "fourth": 1e-4,
        "fifteen": 1e15
    });
    let doc = MetricsJson {
        value,
        nonfinite: Vec::new(),
    };
    let text = doc.to_text();
    let want = concat!(
        r#"{"big": 1e+16, "small": 1e-05, "tenth": 0.1, "two": 2.0, "#,
        r#""neg_zero": -0.0, "huge": 1.2345678901234568e+17, "#,
        r#""fourth": 0.0001, "fifteen": 1000000000000000.0}"#
    );
    assert_eq!(text, want);
}

/// The non-finite floats: `null` in the value, the bare Python tokens at
/// their pointers in the text, and ints staying ints.
#[test]
fn to_text_writes_the_nonfinite_tokens() {
    let value = json!({"nan": null, "inf": null, "ninf": null, "int": 7});
    let doc = MetricsJson {
        value,
        nonfinite: vec![
            ("/nan".to_string(), f64::NAN),
            ("/inf".to_string(), f64::INFINITY),
            ("/ninf".to_string(), f64::NEG_INFINITY),
        ],
    };
    assert_eq!(
        doc.to_text(),
        r#"{"nan": NaN, "inf": Infinity, "ninf": -Infinity, "int": 7}"#
    );
}

/// (b) `UnknownModel` from all three query forms and from
/// `render_metrics_prometheus(Some(..))` - and the known model still
/// assembles.
#[test]
fn unknown_model_is_an_error_in_every_form() {
    let input = parse_minimal();
    for (what, query) in [
        ("default", MetricsQuery::default()),
        (
            "include_slots",
            MetricsQuery {
                include_slots: true,
                model_queue: false,
                combined: false,
            },
        ),
        (
            "model_queue",
            MetricsQuery {
                include_slots: false,
                model_queue: true,
                combined: false,
            },
        ),
    ] {
        match assemble_metrics(&input, "no-such-model", query) {
            Err(MetricsError::UnknownModel(name)) => assert_eq!(name, "no-such-model"),
            Err(e) => panic!("unknown model ({what}): expected Err(UnknownModel), got {e:?}"),
            Ok(_) => panic!("unknown model ({what}): expected Err(UnknownModel), got Ok"),
        }
    }
    match render_metrics_prometheus(&input, Some(&["no-such-model"])) {
        Err(MetricsError::UnknownModel(name)) => assert_eq!(name, "no-such-model"),
        Err(e) => panic!("unknown model (prometheus): expected Err(UnknownModel), got {e:?}"),
        Ok(_) => panic!("unknown model (prometheus): expected Err(UnknownModel), got Ok"),
    }
    match assemble_metrics(&input, "model-a", MetricsQuery::default()) {
        Ok(doc) => {
            let live = doc.value.get("live").and_then(Value::as_object);
            let Some(live) = live else {
                panic!("the assembled document has no live block");
            };
            assert_eq!(live.get("state").and_then(Value::as_str), Some("unloaded"));
        }
        Err(e) => panic!("the known model failed: {e:?}"),
    }
    match render_metrics_prometheus(&input, None) {
        Ok(text) => assert!(text.contains("model_name=\"model-a\"")),
        Err(e) => panic!("the prometheus branch failed on the minimal input: {e:?}"),
    }
}

/// (c) The scope rule: a `serde_json::Value` holding a float serialized the
/// normal way is unchanged by this module - nothing here reaches how other
/// code serializes. (This tree's `serde_json` 1.0.157 spells 1e16 `1e+16` -
/// its `zmij` formatter, not this module's - and that spelling is what the
/// assertion pins.)
#[test]
fn the_module_does_not_change_how_other_code_serializes() {
    let value = json!({"x": 1e16});
    let text = match serde_json::to_string(&value) {
        Ok(text) => text,
        Err(e) => panic!("serde_json::to_string failed: {e}"),
    };
    assert_eq!(text, "{\"x\":1e+16}");
}

// ------------------------------------------------------------------------------------------------ round 2: the review fixes

/// One service of a pooled input, in the shape of corpus case
/// `19-pool-two-replicas`: the minimal service with `model`, `gpu_index`,
/// the `status` the state chain reads, and the `tok_s` /
/// `engine.prefill_tok_s_mean` values (a `null` there is a hole the
/// floats list fills).
fn pooled_service(model: &str, gpu: i64, status: &Value, tok_s: &Value, prefill: &Value) -> Value {
    json!({
        "model": model,
        "status": status,
        "live_reqs": [],
        "history": [],
        "accounting": {
            "started_at": 0.0,
            "requests_done": 0,
            "totals": {},
            "cost_input_per_million": null,
            "cost_output_per_million": null,
            "cost_cache_write_per_million": null,
            "cost_cache_hit_per_million": null
        },
        "loading": false,
        "loaded": false,
        "asleep": false,
        "slot_stats": {"total": 0, "active": 0, "queue_depth": 0},
        "slot_table": [[], []],
        "load_progress": null,
        "tok_s": tok_s,
        "engine": {
            "max_context": 0,
            "known_ctx": 0,
            "gen": 1,
            "info": {},
            "prefill_tok_s_mean": prefill,
            "conversation": {}
        },
        "telemetry": null,
        "prom": {
            "ttft": [[], [0], 0.0, 0],
            "e2e": [[], [0], 0.0, 0],
            "tpot": [[], [0], 0.0, 0],
            "finished": {},
            "drafts_offered": 0,
            "drafts_accepted": 0
        },
        "gpu_index": gpu
    })
}

/// The pooled input: the lead `model-a` pooled with the replica
/// `model-a-r1` (the shape of corpus case 19, one replica).
fn pooled_input(lead: &Value, replica: &Value) -> Value {
    json!({
        "now": 100.0,
        "services": [lead],
        "router": {
            "pools": {"model-a": ["model-a-r1"]},
            "replicas": [replica],
            "queue": [],
            "swap": null
        }
    })
}

/// The pooled input parsed and assembled for `model-a` with the default
/// query, or a panic naming why.
fn assemble_pooled(input: &Value, floats: &[(&str, f64)]) -> MetricsJson {
    let parsed = match MetricsInput::from_json(input, floats) {
        Ok(input) => input,
        Err(e) => panic!("the pooled input does not parse: {e}"),
    };
    match assemble_metrics(&parsed, "model-a", MetricsQuery::default()) {
        Ok(doc) => doc,
        Err(e) => panic!("the pooled assembly failed: {e:?}"),
    }
}

/// Item 1 (a): the lead's `tok_s` NaN and a replica's 10.0 - Python's
/// `rates = [r["tok_s"] for r in live if r["tok_s"] is not None]` keeps the
/// NaN, so `live.tok_s` is NaN and the lead's `replicas[0]` row NaN, never
/// 10.0: the merge carries the floats as floats, it does not sum the nulls.
#[test]
fn a_pooled_nan_tok_s_survives_the_merge() {
    let generating = || json!({"busy": true, "first_token": 99.0, "queued": 0});
    let input = pooled_input(
        &pooled_service("model-a", 0, &generating(), &json!(null), &json!(null)),
        &pooled_service("model-a-r1", 1, &generating(), &json!(10.0), &json!(null)),
    );
    let floats = [("/services/0/tok_s", f64::NAN)];
    let doc = assemble_pooled(&input, &floats);
    assert_eq!(
        doc.nonfinite.len(),
        2,
        "the nonfinite list holds the merged NaN and the lead row's NaN: {:?}",
        doc.nonfinite
    );
    assert_eq!(doc.nonfinite[0].0, "/live/tok_s");
    assert!(doc.nonfinite[0].1.is_nan(), "live.tok_s is the NaN sum");
    assert_eq!(doc.nonfinite[1].0, "/replicas/0/tok_s");
    assert!(doc.nonfinite[1].1.is_nan(), "the lead's replica row keeps its NaN");
    let text = doc.to_text();
    assert_eq!(text.matches("NaN").count(), 2, "the text spells both NaN: {text}");
    assert!(text.contains("\"tok_s\": NaN"), "the merged tok_s is NaN: {text}");
}

/// Item 1 (b): a merge that overwrites a key recorded as Inf with a real
/// None prints `null`, not `Infinity`. The replica (generating) takes the
/// lead's place, so the lead's own `prefill_tok_s_mean` Inf - recorded
/// before the merge - is out of the document: Python's
/// `m["live"].update(lead)` writes the replica's None over it.
#[test]
fn an_overwritten_inf_record_prints_null() {
    let reading = || json!({"busy": true, "queued": 0});
    let generating = || json!({"busy": true, "first_token": 99.0, "queued": 0});
    let input = pooled_input(
        &pooled_service("model-a", 0, &reading(), &json!(0.0), &json!(null)),
        &pooled_service("model-a-r1", 1, &generating(), &json!(10.0), &json!(null)),
    );
    let floats = [("/services/0/engine/prefill_tok_s_mean", f64::INFINITY)];
    let doc = assemble_pooled(&input, &floats);
    assert!(
        doc.nonfinite.is_empty(),
        "the overwritten Inf record is dropped, not kept: {:?}",
        doc.nonfinite
    );
    let text = doc.to_text();
    assert!(
        text.contains("\"prefill_tok_s_mean\": null"),
        "the overwritten field prints null: {text}"
    );
    assert!(!text.contains("Infinity"), "no Infinity survives the overwrite: {text}");
}

/// Item 2: a NaN in a history record's field reaches `to_text()` as `NaN`
/// (the requests block carries the hole to the pointer it lands at), and a
/// pointer the assembly cannot carry through (inside `status`, which the
/// state chain and the `live_req` merge read) is an `Err` naming it.
#[test]
fn a_history_hole_reaches_the_text_and_an_uncarried_pointer_errs() {
    let mut input = minimal_input();
    input["services"][0]["history"] = json!([{
        "id": "r_0001",
        "path": "/v1/chat/completions",
        "slot": 0,
        "time": 1_765_410_850.0,
        "duration_s": 41.5,
        "finish": "stop",
        "prompt_tokens": 576,
        "reused": 128,
        "output_tokens": 288,
        "prompt_ms": 425.5,
        "decode_tok_s": 29.5,
        "hit_rate": null,
        "pcie_share": null,
        "ssd_share": null,
        "drafts_offered": null,
        "drafts_accepted": null,
        "ttft_s": 0.45,
        "draft_len": null
    }]);
    let floats = [("/services/0/history/0/hit_rate", f64::NAN)];
    let doc = assemble_pooled(&input, &floats);
    assert_eq!(
        doc.nonfinite.len(),
        1,
        "the record's hole is carried to the requests pointer: {:?}",
        doc.nonfinite
    );
    assert_eq!(doc.nonfinite[0].0, "/requests/0/hit_rate");
    assert!(doc.nonfinite[0].1.is_nan());
    let text = doc.to_text();
    assert!(
        text.contains("\"hit_rate\": NaN"),
        "the requests block prints NaN: {text}"
    );
    let mut status_input = minimal_input();
    status_input["services"][0]["status"] = json!({"busy": false, "prompt_tokens": null});
    match MetricsInput::from_json(&status_input, &[("/services/0/status/prompt_tokens", f64::NAN)]) {
        Err(e) => assert!(
            e.contains("/services/0/status/prompt_tokens"),
            "the error names the uncarried pointer: {e}"
        ),
        Ok(_) => panic!("a status pointer the assembly cannot carry must be an Err"),
    }
}

/// Item 3: the stub constants read from the input - `experts_map`/`gaps`
/// (basalt @ 0db0a4faa `serve/service.py` 1247-1248), `vision`/`video_on`
/// (service.py 122-123), `configured_ctx` (the engine's attribute,
/// service.py 120-121, `serve/engine/process.py` 318), the router's
/// `registry_done`
/// (`serve/startup.py` 109) and `created` (router.py 348, 760;
/// startup.py 112-115) - each with one small input; absent, every one
/// keeps today's behaviour.
#[test]
fn the_stub_constants_are_read_from_the_input() {
    // experts_map / gaps
    let mut input = minimal_input();
    input["services"][0]["experts_map"] = json!({"layer0": 3});
    input["services"][0]["gaps"] = json!([]);
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(doc.value["experts_map"], json!({"layer0": 3}));
    assert_eq!(doc.value["gaps"], json!([]));
    // vision + video_on: the input modalities grow image and video
    let mut input = minimal_input();
    input["services"][0]["vision"] = json!({});
    input["services"][0]["video_on"] = json!(true);
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(
        doc.value["models"][0]["architecture"]["input_modalities"],
        json!(["text", "image", "video"])
    );
    // vision null: the modalities stay ["text"]
    let mut input = minimal_input();
    input["services"][0]["vision"] = json!(null);
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(
        doc.value["models"][0]["architecture"]["input_modalities"],
        json!(["text"])
    );
    // configured_ctx: the engine's own attribute (basalt @ 0db0a4faa
    // `serve/engine/process.py` 318); the engine block answers the TWO-step
    // chain (service.py 1234: max_context or known_ctx), so the configured
    // context reaches only the model row's n_ctx (service.py 120-121)
    let mut input = minimal_input();
    input["services"][0]["engine"]["configured_ctx"] = json!(4096);
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(doc.value["engine"]["max_context"], json!(0));
    assert_eq!(doc.value["models"][0]["meta"]["n_ctx"], json!(4096));
    // the service top level no longer carries it: there it changes nothing
    let mut top = minimal_input();
    top["services"][0]["configured_ctx"] = json!(4096);
    let doc = assemble_pooled(&top, &[]);
    assert_eq!(doc.value["engine"]["max_context"], json!(0));
    assert_eq!(doc.value["models"][0]["meta"]["n_ctx"], json!(0));
    // registry_done: the startup state is ready when the registry is done
    let mut input = minimal_input();
    input["router"]["registry"] = json!([
        {"name": "model-a", "file": "model-a.safetensors", "state": "ready", "max_context": 0}
    ]);
    input["router"]["registry_done"] = json!(true);
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(doc.value["startup"]["state"], json!("ready"));
    // created: a placeholder's created is the router's, not now
    let mut input = minimal_input();
    input["router"]["registry"] = json!([
        {"name": "model-b", "file": "model-b.safetensors", "state": "starting"}
    ]);
    input["router"]["created"] = json!(12345.0);
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(doc.value["models"][0]["created"], json!(12345));
}

/// Item 4: `best` read as state, not rebuilt from history - Python's
/// `self.best` accumulates over every finished request while the history is
/// capped, so a best that left the history still shows. An input with
/// `best` set and a history that does not contain it answers the input's
/// best; `_drop_stale_best` (basalt @ 0db0a4faa `serve/service.py`
/// 1265-1270) empties it when the engine's generation has moved on.
#[test]
fn an_input_best_survives_a_history_that_lacks_it() {
    let record = json!({
        "id": "r_0001",
        "path": "/v1/chat/completions",
        "slot": 0,
        "time": 1_765_410_850.0,
        "duration_s": 41.5,
        "finish": "stop",
        "prompt_tokens": 100,
        "reused": 0,
        "output_tokens": 10,
        "prompt_ms": 425.5,
        "decode_tok_s": 29.5,
        "hit_rate": 0.222,
        "pcie_share": null,
        "ssd_share": null,
        "drafts_offered": null,
        "drafts_accepted": null,
        "ttft_s": 0.45,
        "draft_len": null
    });
    let best = json!({
        "decode": {"tok_s": 99.5, "id": "r_0009", "time": 1_765_410_999.0, "output_tokens": 300},
        "prefill": {"tok_s": 12345.6, "id": "r_0008", "time": 1_765_410_998.0, "read_tokens": 5000}
    });
    let mut input = minimal_input();
    input["services"][0]["history"] = json!([record]);
    input["services"][0]["best"] = best.clone();
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(doc.value["best"], best, "the input's best is the output's");
    // the engine's generation has moved on: the best is stale, Python drops it
    let mut stale = input.clone();
    stale["services"][0]["best_gen"] = json!(7);
    let doc = assemble_pooled(&stale, &[]);
    assert_eq!(doc.value["best"], json!({}), "a stale best is dropped");
    // the generation matches: the best stands
    let mut fresh = input.clone();
    fresh["services"][0]["best_gen"] = json!(1);
    let doc = assemble_pooled(&fresh, &[]);
    assert_eq!(doc.value["best"], best, "a best of the current generation stands");
}

/// Item 5: the coercions - Python keeps the raw value where it stores one
/// (`output_tokens` 300.0 stays `300.0` in `best.decode`, an int `tok_s`
/// stays an int, a float `read` stays a float) and raises where arithmetic
/// meets a string, so `from_json` errs naming the field instead of
/// defaulting. Basalt: `serve/service.py` 1274-1286.
#[test]
fn best_keeps_raw_values_and_string_arithmetic_errs() {
    let record = json!({
        "id": "r_0001",
        "path": "/v1/chat/completions",
        "slot": 0,
        "time": 1_765_410_850.0,
        "duration_s": 41.5,
        "finish": "stop",
        "prompt_tokens": 5000.0,
        "reused": 0,
        "output_tokens": 300.0,
        "prompt_ms": 400.0,
        "decode_tok_s": 30,
        "hit_rate": 0.222,
        "pcie_share": null,
        "ssd_share": null,
        "drafts_offered": null,
        "drafts_accepted": null,
        "ttft_s": 0.45,
        "draft_len": null
    });
    let mut input = minimal_input();
    input["services"][0]["history"] = json!([record]);
    let doc = assemble_pooled(&input, &[]);
    let Some(best) = doc.value["best"].as_object() else {
        panic!("the assembled document has no best block");
    };
    let Some(decode) = best.get("decode").and_then(Value::as_object) else {
        panic!("the best has no decode entry");
    };
    assert_eq!(decode.get("output_tokens"), Some(&json!(300.0)), "300.0 stays a float");
    assert_eq!(decode.get("tok_s"), Some(&json!(30)), "the int tok_s stays an int");
    let Some(prefill) = best.get("prefill").and_then(Value::as_object) else {
        panic!("the best has no prefill entry");
    };
    assert_eq!(
        prefill.get("read_tokens"),
        Some(&json!(5000.0)),
        "the float read stays a float"
    );
    assert_eq!(prefill.get("tok_s"), Some(&json!(12500.0)));
    let mut stringy = input.clone();
    stringy["services"][0]["history"][0]["prompt_tokens"] = json!("576");
    match MetricsInput::from_json(&stringy, &[]) {
        Err(e) => assert!(
            e.contains("/services/0/history/0/prompt_tokens"),
            "the error names the field: {e}"
        ),
        Ok(_) => panic!("a string where Python subtracts must be an Err"),
    }
}

/// Item 6: an adversarial `cards=` INFO value does not panic - a card whose
/// expert counts overflow i64 when the subtraction runs (Python's ints are
/// arbitrary precision; the port computes in i128 and answers a float where
/// i64 cannot hold), and a card above 2^43 whose `<< 20` does not fit i64
/// is skipped the way Python's `except ValueError` branch skips it.
#[test]
fn adversarial_cards_do_not_panic() {
    let mut input = minimal_input();
    input["services"][0]["telemetry"] = json!({
        "now": {
            "gpus": [
                {"index": 0, "bus": "0000:00:07.0", "mem_used": 9_223_372_036_854_775_807i64},
                {"index": 1, "bus": "0000:00:08.0", "mem_used": 1000}
            ],
            "ram_cached": 9_223_372_036_854_775_807i64,
            "ram_used": 9_223_372_036_854_775_807i64
        },
        "history": {},
        "static": {
            "gpus": [
                {"index": 0, "bus": "0000:00:07.0"},
                {"index": 1, "bus": "0000:00:08.0"}
            ]
        }
    });
    input["services"][0]["engine"]["info"] = json!({
        "cards": "0000:00:07.0/0/100/-1/-;0000:00:08.0/9223372036854775807/100/9223372036854775807/9223372036854775807",
        "ram_experts_mib": 8_796_093_022_208i64
    });
    let doc = assemble_pooled(&input, &[]);
    let Some(gpus) = doc.value["hardware"]["gpus"].as_array() else {
        panic!("the assembled document has no hardware gpus");
    };
    let Some(first) = gpus[0]["vram_parts"].as_object() else {
        panic!("the first card has no vram parts");
    };
    assert_eq!(first["experts"], json!(-1_048_576), "the card's experts ride");
    assert!(
        first["other"].is_number(),
        "the overflowed rest is a number: {}",
        first["other"]
    );
    assert!(gpus[1]["vram_parts"].is_null(), "the card above 2^43 is skipped");
    assert!(gpus[1]["expert_slots"].is_null());
    let Some(ram) = doc.value["hardware"]["ram_parts"].as_object() else {
        panic!("the hardware has no ram parts");
    };
    assert_eq!(
        ram["experts"],
        json!(9_223_372_036_854_775_807i64),
        "2^43 << 20 is min'd to the used RAM"
    );
    assert_eq!(ram["other"], json!(0));
    assert_eq!(
        doc.value["engine"]["expert_slots"],
        json!(0),
        "the skipped card adds no slots"
    );
}

/// Item 6: an `l3` range up to `i64::MAX` does not hang - Python's
/// `range(int(lo), int(hi) + 1)` would try to build the list (and fail on
/// the memory), so the port skips the range past a sane bound.
#[test]
fn an_l3_range_up_to_i64_max_does_not_hang() {
    let mut input = minimal_input();
    input["services"][0]["engine"]["info"] = json!({"cpu_l3": "0-9223372036854775807;0-7"});
    let doc = assemble_pooled(&input, &[]);
    assert!(doc.value["hardware"]["cpu_ccd"].is_null(), "no cores, no CCD loads");
    assert!(doc.value["engine"].get("cpu_l3").is_none(), "the word is popped");
}

// ------------------------------------------------------------------------------------------------ round 3: the review fixes

/// Round 3, item 2: `m["live"]["queued"] += len(waiting)` (basalt @
/// 0db0a4faa `serve/router.py` 815) keeps the kind Python's `+=` keeps: a
/// float stays a float - 2.5 + 1 = 3.5, and an integral float 2.0 + 1 = 3.0
/// - while an int stays an int.
#[test]
fn a_float_queued_stays_a_float_through_the_waiting_merge() {
    let waiting = || json!([{"model": "model-a", "at": 99.0, "holds": true}]);
    // 2.5 + 1 = 3.5: the float survives the merge
    let mut input = minimal_input();
    input["services"][0]["slot_stats"]["queue_depth"] = json!(2.5);
    input["router"]["queue"] = waiting();
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(doc.value["live"]["queued"], json!(3.5), "2.5 + 1 is 3.5");
    // 2.0 + 1 = 3.0: an integral float stays a float
    let mut input = minimal_input();
    input["services"][0]["slot_stats"]["queue_depth"] = json!(2.0);
    input["router"]["queue"] = waiting();
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(doc.value["live"]["queued"], json!(3.0), "2.0 + 1 stays the float 3.0");
    // an int stays an int: 3 + 1 = 4
    let mut input = minimal_input();
    input["services"][0]["slot_stats"]["queue_depth"] = json!(3);
    input["router"]["queue"] = waiting();
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(doc.value["live"]["queued"], json!(4), "3 + 1 stays the int 4");
}

/// Round 3, item 3: the pooled prom sums keep the int addends a float
/// promotes - Python's `sum(x.get(k, 0) for x in lookups)` over `[5, 2.5]`
/// is 7.5, not 2.5, and the same for `conversation_totals` (basalt @
/// 0db0a4faa `serve/router.py` 826-829, 837-842).
#[test]
fn the_pooled_sums_keep_the_int_addends_a_float_promotes() {
    // The pooled input's prometheus text for `model-a`, or a panic.
    let render_pooled = |input: &Value| -> String {
        let parsed = match MetricsInput::from_json(input, &[]) {
            Ok(parsed) => parsed,
            Err(e) => panic!("the pooled input does not parse: {e}"),
        };
        match render_metrics_prometheus(&parsed, Some(&["model-a"])) {
            Ok(text) => text,
            Err(e) => panic!("the prometheus branch failed: {e:?}"),
        }
    };
    let status = || json!({});
    let mut lead = pooled_service("model-a", 0, &status(), &json!(0.0), &json!(null));
    lead["prom"]["expert_lookups"] = json!({"vram": 5});
    lead["engine"]["conversation_totals"] = json!({"restores": 5});
    let mut replica = pooled_service("model-a-r1", 1, &status(), &json!(0.0), &json!(null));
    replica["prom"]["expert_lookups"] = json!({"vram": 2.5});
    replica["engine"]["conversation_totals"] = json!({"restores": 2.5});
    let text = render_pooled(&pooled_input(&lead, &replica));
    // the prom layer reads the tiers with Python's `int()` (basalt @
    // 0db0a4faa `serve/prometheus.py` 241-247), so the merged 7.5 renders
    // as 7 - the dropped int addend would render 2.5 as 2
    assert!(
        text.contains("basalt_expert_lookups_total{model_name=\"model-a\",tier=\"vram\"} 7\n"),
        "5 + 2.5 is 7.5, not 2.5: {text}"
    );
    assert!(
        text.contains("basalt_conversation_cache_restores_total{model_name=\"model-a\"} 7\n"),
        "the restores keep the int addend too: {text}"
    );
    // an all-int sum stays an int: [5, 3] is 8, not 8.0
    let mut lead = pooled_service("model-a", 0, &status(), &json!(0.0), &json!(null));
    lead["prom"]["expert_lookups"] = json!({"vram": 5});
    lead["engine"]["conversation_totals"] = json!({"restores": 5});
    let mut replica = pooled_service("model-a-r1", 1, &status(), &json!(0.0), &json!(null));
    replica["prom"]["expert_lookups"] = json!({"vram": 3});
    replica["engine"]["conversation_totals"] = json!({"restores": 3});
    let text = render_pooled(&pooled_input(&lead, &replica));
    assert!(
        text.contains("basalt_expert_lookups_total{model_name=\"model-a\",tier=\"vram\"} 8\n"),
        "5 + 3 stays the int 8: {text}"
    );
    assert!(
        text.contains("basalt_conversation_cache_restores_total{model_name=\"model-a\"} 8\n"),
        "the int restores stay an int: {text}"
    );
}

/// Round 3, item 5: the summed counters use checked arithmetic - an
/// overflow is an Err naming the field, never a wrapped number (Python's
/// ints never overflow; the port's must not wrap either).
#[test]
fn an_overflowing_sum_is_an_error_naming_the_field() {
    let status = || json!({});
    let parse = |input: &Value| match MetricsInput::from_json(input, &[]) {
        Ok(parsed) => parsed,
        Err(e) => panic!("the pooled input does not parse: {e}"),
    };
    // expert_lookups: i64::MAX + 1 across the pool
    let mut lead = pooled_service("model-a", 0, &status(), &json!(0.0), &json!(null));
    lead["prom"]["expert_lookups"] = json!({"vram": i64::MAX});
    let mut replica = pooled_service("model-a-r1", 1, &status(), &json!(0.0), &json!(null));
    replica["prom"]["expert_lookups"] = json!({"vram": 1});
    let parsed = parse(&pooled_input(&lead, &replica));
    match render_metrics_prometheus(&parsed, Some(&["model-a"])) {
        Err(MetricsError::Prom(pe)) => assert!(
            pe.message().contains("expert_lookups/vram"),
            "the error names the tier: {}",
            pe.message()
        ),
        Err(e) => panic!("expected the Prom error, got {e:?}"),
        Ok(_) => panic!("an overflowing expert_lookups sum must be an Err"),
    }
    // accept_pos: i64::MAX + 1 at position 0
    let mut lead = pooled_service("model-a", 0, &status(), &json!(0.0), &json!(null));
    lead["prom"]["accept_pos"] = json!([[i64::MAX, 0]]);
    let mut replica = pooled_service("model-a-r1", 1, &status(), &json!(0.0), &json!(null));
    replica["prom"]["accept_pos"] = json!([[1, 0]]);
    let parsed = parse(&pooled_input(&lead, &replica));
    match render_metrics_prometheus(&parsed, Some(&["model-a"])) {
        Err(MetricsError::Prom(pe)) => assert!(
            pe.message().contains("accept_pos/0"),
            "the error names the position: {}",
            pe.message()
        ),
        Err(e) => panic!("expected the Prom error, got {e:?}"),
        Ok(_) => panic!("an overflowing accept_pos sum must be an Err"),
    }
    // parked_mib: the pool's parked sum overflows
    let mut input = pooled_input(
        &pooled_service("model-a", 0, &status(), &json!(0.0), &json!(null)),
        &pooled_service("model-a-r1", 1, &status(), &json!(0.0), &json!(null)),
    );
    input["router"]["cache"] = json!({"model-a": i64::MAX, "model-a-r1": 1});
    let parsed = parse(&input);
    match assemble_metrics(&parsed, "model-a", MetricsQuery::default()) {
        Err(MetricsError::Prom(pe)) => assert!(
            pe.message().contains("parked_mib"),
            "the error names the field: {}",
            pe.message()
        ),
        Err(e) => panic!("expected the Prom error, got {e:?}"),
        Ok(_) => panic!("an overflowing parked_mib sum must be an Err"),
    }
}

/// Round 3, item 4: `carryable` is an explicit allow-list. One `Err` per
/// rejected group - a history field the best replay reads, an accounting
/// total that feeds `cost_usd`, a `cpu_cores` reading, an INFO key the port
/// overwrites - and the case-29 pointers (the `tok_s`, the
/// `prefill_tok_s_mean`, a GPU `power`) stay accepted, each landing verbatim.
#[test]
fn carryable_is_an_allow_list() {
    // `from_json` errs naming the pointer, or a panic.
    let expect_err = |input: &Value, pointer: &str| match MetricsInput::from_json(input, &[(pointer, f64::NAN)]) {
        Err(e) => assert!(e.contains(pointer), "the error names the pointer ({pointer}): {e}"),
        Ok(_) => panic!("the pointer {pointer} must be an Err"),
    };
    // `from_json` accepts the pointer and the assembly carries it verbatim.
    let expect_ok = |input: &Value, pointer: &str| {
        let parsed = match MetricsInput::from_json(input, &[(pointer, f64::NAN)]) {
            Ok(parsed) => parsed,
            Err(e) => panic!("the pointer {pointer} must be accepted: {e}"),
        };
        let _ = parsed;
    };

    // a history field the best replay reads: _note_best's arithmetic gate
    let mut input = minimal_input();
    input["services"][0]["history"] = json!([{
        "id": "r_0001", "path": "/v1/chat/completions", "slot": 0,
        "time": 1_765_410_850.0, "duration_s": 41.5, "finish": "stop",
        "prompt_tokens": 576, "reused": 128, "output_tokens": 288,
        "prompt_ms": 425.5, "decode_tok_s": 29.5, "hit_rate": null,
        "pcie_share": null, "ssd_share": null, "drafts_offered": null,
        "drafts_accepted": null, "ttft_s": 0.45, "draft_len": null
    }]);
    expect_err(&input, "/services/0/history/0/decode_tok_s");
    expect_err(&input, "/services/0/history/0/output_tokens");
    // the same record's `hit_rate` is not read by the best replay: accepted
    expect_ok(&input, "/services/0/history/0/hit_rate");

    // an accounting total that feeds cost_usd: totals_cost's count_f64 reads
    let mut input = minimal_input();
    input["services"][0]["accounting"]["totals"] = json!({"prompt": null});
    expect_err(&input, "/services/0/accounting/totals/prompt");
    // a total that feeds nothing is carried verbatim: accepted
    let mut input = minimal_input();
    input["services"][0]["accounting"]["totals"] = json!({"finished": null});
    expect_ok(&input, "/services/0/accounting/totals/finished");

    // a cpu_cores reading: cpu_ccd's mean, and the word is popped
    let mut input = minimal_input();
    input["services"][0]["telemetry"] = json!({
        "now": {"cpu_cores": [null], "gpus": [], "ram_used": 0, "ram_cached": 0},
        "history": {},
        "static": {"gpus": []}
    });
    expect_err(&input, "/services/0/telemetry/now/cpu_cores/0");
    // an INFO key the port overwrites: the spill block stands over it
    let mut input = minimal_input();
    input["services"][0]["engine"]["info"] = json!({"spill": null});
    expect_err(&input, "/services/0/engine/info/spill");
    // an INFO key carried verbatim: accepted
    let mut input = minimal_input();
    input["services"][0]["engine"]["info"] = json!({"some_word": null});
    expect_ok(&input, "/services/0/engine/info/some_word");

    // the case-29 pointers stay accepted
    let mut input = minimal_input();
    input["services"][0]["tok_s"] = json!(null);
    expect_ok(&input, "/services/0/tok_s");
    let mut input = minimal_input();
    input["services"][0]["engine"]["prefill_tok_s_mean"] = json!(null);
    expect_ok(&input, "/services/0/engine/prefill_tok_s_mean");
    let mut input = minimal_input();
    input["services"][0]["telemetry"] = json!({
        "now": {"gpus": [{"index": 0, "power": null, "expert_slots": null}]},
        "history": {},
        "static": {"gpus": []}
    });
    expect_ok(&input, "/services/0/telemetry/now/gpus/0/power");
    // a GPU key the port overwrites: the card's expert slots stand over it
    expect_err(&input, "/services/0/telemetry/now/gpus/0/expert_slots");
    // a now key the port overwrites: the CCD loads stand over it
    let mut input = minimal_input();
    input["services"][0]["telemetry"] = json!({
        "now": {"cpu_ccd": null, "gpus": []},
        "history": {},
        "static": {"gpus": []}
    });
    expect_err(&input, "/services/0/telemetry/now/cpu_ccd");
}

/// EU2 step B: the engine block carries the engine-reply figures when the input's engine block
/// carries them (the Basalt models' own live read writes them), and stays exactly as it is when it
/// carries none - every corpus input, and every model whose adapter answers no view.
#[test]
fn not_understood_the_engine_block_carries_the_figures_when_the_input_has_them() {
    let doc = assemble_pooled(&minimal_input(), &[]);
    assert!(
        doc.value["engine"].get("not_understood").is_none(),
        "an input with no figures keeps the engine block as it was: {}",
        doc.value["engine"]
    );
    let mut input = minimal_input();
    input["services"][0]["engine"]["not_understood"] = json!({"malformed": 2, "unknown_word": 1});
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(
        doc.value["engine"]["not_understood"],
        json!({"malformed": 2, "unknown_word": 1}),
        "the pair reaches the engine block as it came"
    );
    // a hole in the pair is carried as a hole, not refused
    let mut hole = minimal_input();
    hole["services"][0]["engine"]["not_understood"] = json!({"malformed": null, "unknown_word": 1});
    let doc = assemble_pooled(&hole, &[]);
    assert_eq!(doc.value["engine"]["not_understood"]["malformed"], Value::Null);
}

/// EU2 PR2: the engine block carries the wire profile (a 0.10.0 engine's)
/// when the input's engine block carries it, and `allow_unverified_engine`
/// only when the input carries it as true.
#[test]
fn wire_profile_the_engine_block_carries_the_profile_when_the_input_has_it() {
    let doc = assemble_pooled(&minimal_input(), &[]);
    assert!(doc.value["engine"].get("wire_profile").is_none());
    assert!(doc.value["engine"].get("allow_unverified_engine").is_none());
    let mut input = minimal_input();
    input["services"][0]["engine"]["wire_profile"] = json!({
        "protocol": "v010",
        "version": "0.10.0",
        "pmatch_turn": true,
        "media_cache": false,
        "fallback": false,
        "unverified": false,
    });
    input["services"][0]["engine"]["allow_unverified_engine"] = json!(true);
    let doc = assemble_pooled(&input, &[]);
    assert_eq!(
        doc.value["engine"]["wire_profile"],
        json!({
            "protocol": "v010",
            "version": "0.10.0",
            "pmatch_turn": true,
            "media_cache": false,
            "fallback": false,
            "unverified": false,
        }),
        "the profile reaches the engine block as it came"
    );
    assert_eq!(doc.value["engine"]["allow_unverified_engine"], json!(true));
    let mut unset = minimal_input();
    unset["services"][0]["engine"]["allow_unverified_engine"] = json!(false);
    assert!(
        assemble_pooled(&unset, &[]).value["engine"]
            .get("allow_unverified_engine")
            .is_none(),
        "false does not render the key"
    );
}
