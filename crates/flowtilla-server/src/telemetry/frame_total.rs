//! The state stream's `total`: router-wide grand totals over every loaded
//! model (W5 of `docs/web-ui-design.md`); not part of `/metrics`.

use serde_json::{Map, Number, Value};

pub fn frame_total(frame: &serde_json::Map<String, serde_json::Value>) -> serde_json::Value {
    let live = frame.get("live").and_then(Value::as_object);
    let live_models = live.and_then(|live| live.get("models")).and_then(Value::as_array);

    let decode_tok_s: f64 = if let Some(models) = live_models {
        models
            .iter()
            .map(|model| num_f64(model.get("tok_s")).unwrap_or(0.0))
            .sum()
    } else {
        live.and_then(|live| num_f64(live.get("tok_s"))).unwrap_or(0.0)
    };

    let prefill_tok_s: f64 = if let Some(models) = live_models {
        models
            .iter()
            .filter_map(|model| num_f64(model.get("prefill_tok_s_mean")))
            .filter(|rate| *rate > 0.0)
            .sum()
    } else {
        live.and_then(|live| num_f64(live.get("prefill_tok_s_mean")))
            .filter(|rate| *rate > 0.0)
            .unwrap_or(0.0)
    };

    let slots = frame.get("slots").and_then(Value::as_array);
    let busy = slots.map_or(0, |slots| {
        slots
            .iter()
            .filter(|slot| slot.get("is_processing").and_then(Value::as_bool) == Some(true))
            .count()
    });
    let slot_count = slots.map_or(0, Vec::len);

    let queued_models: u64 = frame.get("models").and_then(Value::as_array).map_or(0, |models| {
        models
            .iter()
            .map(|model| model.get("queued").and_then(Value::as_u64).unwrap_or(0))
            .sum()
    });
    let queued_live = live
        .and_then(|live| live.get("queue"))
        .and_then(Value::as_array)
        .map_or(0, |queue| u64::try_from(queue.len()).unwrap_or(u64::MAX));
    let queued = queued_models.saturating_add(queued_live);

    let mut total = Map::new();
    total.insert(
        "decode_tok_s".to_string(),
        num_value(crate::telemetry::combined::py_round1(decode_tok_s)),
    );
    total.insert(
        "prefill_tok_s".to_string(),
        num_value(crate::telemetry::combined::py_round1(prefill_tok_s)),
    );
    total.insert("busy".to_string(), Value::from(busy));
    total.insert("slots".to_string(), Value::from(slot_count));
    total.insert("queued".to_string(), Value::from(queued));
    Value::Object(total)
}

fn num_f64(v: Option<&Value>) -> Option<f64> {
    match v {
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    }
}

fn num_value(x: f64) -> Value {
    match Number::from_f64(x) {
        Some(n) => Value::Number(n),
        None => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn render_total(frame: Value) -> Value {
        if let Value::Object(frame) = frame {
            frame_total(&frame)
        } else {
            Value::Null
        }
    }

    #[test]
    fn frame_total_sums_live_model_rates() {
        let frame = json!({
            "live": {
                "models": [
                    {"model": "A", "tok_s": 82.4, "prefill_tok_s_mean": null},
                    {"model": "B", "tok_s": 205.0, "prefill_tok_s_mean": 7600.5}
                ]
            }
        });
        let expected_sum = frame["live"]["models"].as_array().map_or(0.0, |models| {
            models
                .iter()
                .map(|model| model["tok_s"].as_f64().unwrap_or(0.0))
                .sum::<f64>()
        });
        let total = render_total(frame);
        assert_eq!(total["decode_tok_s"], json!(287.4));
        assert_eq!(total["prefill_tok_s"], json!(7600.5));
        assert_eq!(
            total["decode_tok_s"],
            json!(crate::telemetry::combined::py_round1(expected_sum))
        );
    }

    #[test]
    fn frame_total_uses_single_model_live_rates() {
        let total = render_total(json!({
            "live": {"tok_s": 147.5, "prefill_tok_s_mean": 3583.0}
        }));
        assert_eq!(total["decode_tok_s"], json!(147.5));
        assert_eq!(total["prefill_tok_s"], json!(3583.0));
    }

    #[test]
    fn frame_total_counts_busy_slots() {
        let total = render_total(json!({
            "slots": [
                {"is_processing": true},
                {"is_processing": false},
                {"is_processing": true}
            ]
        }));
        assert_eq!(total["busy"], json!(2));
        assert_eq!(total["slots"], json!(3));
    }

    #[test]
    fn frame_total_sums_model_and_live_queues() {
        let total = render_total(json!({
            "models": [{"queued": 2}, {"queued": 4}],
            "live": {"queue": [{"model": "A"}]}
        }));
        assert_eq!(total["queued"], json!(7));
    }

    #[test]
    fn frame_total_defaults_empty_frame() {
        assert_eq!(
            render_total(json!({})),
            json!({
                "decode_tok_s": 0.0,
                "prefill_tok_s": 0.0,
                "busy": 0,
                "slots": 0,
                "queued": 0
            })
        );
    }
}
