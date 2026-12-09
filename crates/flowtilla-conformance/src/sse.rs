use serde_json::Value;

pub fn parse(body: &str) -> Vec<Value> {
    let mut events = Vec::new();
    let mut event: Option<String> = None;
    let mut id: Option<String> = None;
    let mut retry: Option<String> = None;
    let mut data: Option<String> = None;
    let mut data_seen = false;

    for line in lines(body) {
        if line.is_empty() {
            if data_seen || event.is_some() || id.is_some() || retry.is_some() {
                events.push(event_value(event.take(), id.take(), retry.take(), data.take()));
            }
            event = None;
            id = None;
            retry = None;
            data = None;
            data_seen = false;
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "event" => event = Some(value.to_string()),
            "id" => id = Some(value.to_string()),
            "retry" => retry = Some(value.to_string()),
            "data" => {
                data_seen = true;
                match data.take() {
                    Some(mut d) => {
                        d.push('\n');
                        d.push_str(value);
                        data = Some(d);
                    }
                    None => data = Some(value.to_string()),
                }
            }
            _ => {}
        }
    }

    if data_seen || event.is_some() || id.is_some() || retry.is_some() {
        events.push(event_value(event, id, retry, data));
    }
    events
}

fn event_value(event: Option<String>, id: Option<String>, retry: Option<String>, data: Option<String>) -> Value {
    let parsed = match data {
        Some(d) => serde_json::from_str::<Value>(&d).unwrap_or(Value::String(d)),
        None => Value::Null,
    };
    let mut out = serde_json::Map::new();
    out.insert("event".to_string(), event.map_or(Value::Null, Value::String));
    if let Some(id) = id {
        out.insert("id".to_string(), Value::String(id));
    }
    if let Some(retry) = retry {
        out.insert("retry".to_string(), Value::String(retry));
    }
    out.insert("data".to_string(), parsed);
    Value::Object(out)
}

fn lines(body: &str) -> Vec<&str> {
    let bytes = body.as_bytes();
    let mut out = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\n' || bytes[i] == b'\r' {
            out.push(&body[start..i]);
            if bytes[i] == b'\r' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                i += 1;
            }
            start = i + 1;
        }
        i += 1;
    }
    if start < body.len() {
        out.push(&body[start..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_event_and_data_frames_with_crlf_and_drops_comments() {
        let body = ": keep-alive\r\n\r\nevent: message\r\ndata: {\"id\": \"chatcmpl-1\"}\r\n\r\n: ping\r\ndata: [DONE]\r\n\r\n";
        let events = parse(body);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], json!({"event": "message", "data": {"id": "chatcmpl-1"}}));
        assert_eq!(events[1], json!({"event": null, "data": "[DONE]"}));
    }

    #[test]
    fn data_only_frames_get_a_null_event() {
        let body = "data: {\"n\": 2}\n\ndata: {\"n\": 3}\n\n";
        let events = parse(body);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], json!({"event": null, "data": {"n": 2}}));
        assert_eq!(events[1], json!({"event": null, "data": {"n": 3}}));
    }

    #[test]
    fn joins_multiline_data_and_handles_a_missing_final_blank_line() {
        let body = "event: done\ndata: {\"a\":\ndata: 1}\n\ndata: tail";
        let events = parse(body);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0], json!({"event": "done", "data": {"a": 1}}));
        assert_eq!(events[1], json!({"event": null, "data": "tail"}));
    }

    #[test]
    fn records_id_and_retry_when_a_frame_has_them() {
        let events = parse("id: 7\nevent: message\nretry: 5000\ndata: {\"n\": 1}\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            json!({"event": "message", "id": "7", "retry": "5000", "data": {"n": 1}})
        );
        let events = parse("data: {\"n\": 2}\n\n");
        assert_eq!(events.len(), 1);
        assert!(events[0].get("id").is_none());
        assert!(events[0].get("retry").is_none());
    }

    #[test]
    fn a_retry_only_frame_is_kept() {
        let events = parse("retry: 3000\n\n");
        assert_eq!(events.len(), 1, "a retry-only frame must not vanish");
        assert_eq!(events[0], json!({"event": null, "retry": "3000", "data": null}));
        let keepalive = parse(": keepalive\nretry-note: x\n\n");
        assert_eq!(keepalive, Vec::<Value>::new(), "unknown fields alone flush nothing");
    }

    #[test]
    fn an_event_only_frame_flushes_with_null_data_and_comments_alone_flush_nothing() {
        let events = parse("event: ping\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0], json!({"event": "ping", "data": null}));
        let keepalive = parse(": keepalive\n\n");
        assert_eq!(keepalive, Vec::<Value>::new());
    }
}
