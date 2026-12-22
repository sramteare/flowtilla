use flowtilla_server::telemetry::prom::{render_prometheus, PromStatsInput};
use serde_json::{json, Value};

#[test]
fn prom_conversation_save_counters() {
    let render = |engine: Value| {
        let model = json!({
            "engine": engine,
            "live": {"state": "idle"},
            "totals": {},
            "conversation": {}
        });
        match render_prometheus(&[(model, PromStatsInput::default())]) {
            Ok(text) => text,
            Err(error) => panic!("render_prometheus failed: {error}"),
        }
    };
    let text = render(json!({
        "model": "M",
        "max_context": 4096,
        "conversation_saves": {"saved": 2, "failed": 1, "tokens": 5000, "seconds": 1.5}
    }));
    for line in [
        "flowtilla_conversation_saves_total{model_name=\"M\"} 2",
        "flowtilla_conversation_save_failures_total{model_name=\"M\"} 1",
        "flowtilla_conversation_saved_tokens_total{model_name=\"M\"} 5000",
        "flowtilla_conversation_save_seconds_total{model_name=\"M\"} 1.5",
        "# TYPE flowtilla_conversation_saves_total counter",
        "# TYPE flowtilla_conversation_save_failures_total counter",
        "# TYPE flowtilla_conversation_saved_tokens_total counter",
        "# TYPE flowtilla_conversation_save_seconds_total counter",
    ] {
        assert!(
            text.lines().any(|candidate| candidate == line),
            "missing exposition line: {line}"
        );
    }
    let without = render(json!({"model": "M", "max_context": 4096}));
    assert!(
        !without.contains("flowtilla_conversation_save"),
        "an engine block without conversation_saves adds no family"
    );
}
