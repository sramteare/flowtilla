//! Python: `serve/tests/test_prometheus.py::test_the_disk_tier_figures`
//! and `serve/prometheus.py::render_prometheus`.

use flowtilla_server::telemetry::prom::{render_prometheus, PromStatsInput};
use serde_json::{json, Value};

fn assert_valid_prometheus(text: &str) {
    assert!(text.ends_with('\n'), "exposition must end with a newline");
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# HELP ") {
            match rest.split_once(' ') {
                Some((name, help)) if !name.is_empty() && !help.is_empty() => {}
                _ => panic!("invalid HELP line: {line:?}"),
            }
        } else if let Some(rest) = line.strip_prefix("# TYPE ") {
            match rest.split_once(' ') {
                Some((name, kind)) if !name.is_empty() && matches!(kind, "counter" | "gauge" | "histogram") => {}
                _ => panic!("invalid TYPE line: {line:?}"),
            }
        } else {
            assert!(!line.starts_with('#'), "unknown directive: {line:?}");
            match line.rsplit_once(' ') {
                Some((sample, value)) if !sample.is_empty() => {
                    assert!(
                        matches!(value, "NaN" | "+Inf" | "-Inf") || value.parse::<f64>().is_ok(),
                        "invalid sample value in {line:?}"
                    );
                }
                _ => panic!("invalid sample line: {line:?}"),
            }
        }
    }
}

fn assert_line(text: &str, line: &str) {
    assert!(text.lines().any(|l| l == line), "missing exposition line: {line}");
}

fn assert_no_line_with_prefix(text: &str, prefix: &str) {
    assert!(
        !text.lines().any(|line| line.starts_with(prefix)),
        "unexpected exposition line with prefix: {prefix}"
    );
}

fn render(conversation: &Value) -> String {
    let m = json!({
        "engine": {"model": "M", "max_context": 4096},
        "live": {"state": "idle"},
        "totals": {},
        "conversation": conversation
    });
    match render_prometheus(&[(m, PromStatsInput::default())]) {
        Ok(text) => text,
        Err(e) => panic!("render_prometheus failed: {e}"),
    }
}

#[test]
fn prom_conversation_disk_tier_figures() {
    let text = render(&json!({
        "parked": 0, "bytes": 0, "evictions": 0, "refused": 0,
        "disk_files": 7, "disk_bytes": 3_082_856_832_i64, "disk_counted": 16_647_847_936_i64, "disk_budget": 68_719_476_736_i64,
        "disk_written": 11, "disk_written_bytes": 24_117_248_000_i64, "disk_whole_bytes": 26_018_865_152_i64,
        "disk_read_bytes": 4_692_988_416_i64, "disk_restored": 9, "disk_evicted": 2, "disk_dropped": 1,
        "disk_streamed": 6, "disk_streamed_bytes": 17_179_869_184_i64, "disk_kv_in_files": 5,
        "disk_refused_budget": 0, "disk_refused_volume": 3, "disk_refused_queue": 0
    }));
    assert_valid_prometheus(&text);
    for line in [
        "basalt_conversation_disk_conversations{model_name=\"M\"} 7",
        "basalt_conversation_disk_bytes{model_name=\"M\"} 3082856832",
        "basalt_conversation_disk_counted_bytes{model_name=\"M\"} 16647847936",
        "basalt_conversation_disk_budget_bytes{model_name=\"M\"} 68719476736",
        "basalt_conversation_disk_writes_total{model_name=\"M\"} 11",
        "basalt_conversation_disk_written_bytes_total{model_name=\"M\"} 24117248000",
        "basalt_conversation_disk_streamed_writes_total{model_name=\"M\"} 6",
        "basalt_conversation_disk_streamed_written_bytes_total{model_name=\"M\"} 17179869184",
        "basalt_conversation_disk_kv_in_files_reads_total{model_name=\"M\"} 5",
        "basalt_conversation_disk_refusals_total{model_name=\"M\",gate=\"volume\"} 3",
        "basalt_conversation_disk_refusals_total{model_name=\"M\",gate=\"budget\"} 0",
    ] {
        assert_line(&text, line);
    }
    for line in [
        "# HELP basalt_conversation_disk_budget_bytes The disk tier's byte budget (--conversation-cache-disk-mib).",
        "# TYPE basalt_conversation_disk_budget_bytes gauge",
        "# HELP basalt_conversation_disk_refusals_total Times a disk-tier gate refused a write before it began, by gate: the budget, the volume's free space, or the write queue.",
        "# TYPE basalt_conversation_disk_refusals_total counter",
    ] {
        assert_line(&text, line);
    }
    let refusals = text
        .lines()
        .filter(|line| line.starts_with("basalt_conversation_disk_refusals_total{"))
        .count();
    assert_eq!(refusals, 3);
}

#[test]
fn prom_conversation_parking_decisions_and_lock_bytes() {
    let text = render(&json!({
        "parked": 0, "bytes": 0, "evictions": 0, "refused": 0,
        "refused_guard": 2, "not_stored": 1, "locked_mib": 3, "lock_skipped_mib": 1
    }));
    assert_valid_prometheus(&text);
    for line in [
        "basalt_conversation_parking_decisions_total{model_name=\"M\",decision=\"refused_guard\"} 2",
        "basalt_conversation_parking_decisions_total{model_name=\"M\",decision=\"not_stored\"} 1",
        "basalt_conversation_cache_locked_bytes{model_name=\"M\"} 3145728",
        "basalt_conversation_cache_lock_skipped_bytes_total{model_name=\"M\"} 1048576",
    ] {
        assert_line(&text, line);
    }
}

#[test]
fn prom_conversation_disk_absent_for_cache_only_fields() {
    let text = render(&json!({
        "parked": 1, "bytes": 2, "evictions": 3, "refused": 4
    }));
    assert_valid_prometheus(&text);
    for prefix in [
        "basalt_conversation_disk_",
        "basalt_conversation_parking_decisions_total",
        "basalt_conversation_cache_locked_bytes",
        "basalt_conversation_cache_lock_skipped_bytes_total",
    ] {
        assert_no_line_with_prefix(&text, prefix);
    }
}

#[test]
fn prom_conversation_disk_bytes_require_disk_files() {
    let text = render(&json!({"disk_bytes": 3_082_856_832_i64}));
    assert_valid_prometheus(&text);
    assert_no_line_with_prefix(&text, "basalt_conversation_disk_conversations");
    assert_no_line_with_prefix(&text, "basalt_conversation_disk_bytes");
}

#[test]
fn prom_conversation_disk_budget_only() {
    let text = render(&json!({"disk_budget": 68_719_476_736_i64}));
    assert_valid_prometheus(&text);
    assert_line(
        &text,
        "basalt_conversation_disk_budget_bytes{model_name=\"M\"} 68719476736",
    );
    for line in text
        .lines()
        .filter(|line| line.starts_with("basalt_conversation_disk_"))
    {
        assert!(
            line.starts_with("basalt_conversation_disk_budget_bytes{"),
            "unexpected disk family line: {line}"
        );
    }

    let without_budget = render(&json!({}));
    assert_valid_prometheus(&without_budget);
    assert_no_line_with_prefix(&without_budget, "basalt_conversation_disk_budget_bytes");
}
