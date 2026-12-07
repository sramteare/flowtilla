use serde_json::Value;

pub fn parse(body: &str) -> Vec<Value> {
    let mut events = Vec::new();
    let mut event: Option<String> = None;
    let mut data: Option<String> = None;
    let mut data_seen = false;

    for line in lines(body) {
        if line.is_empty() {
            if data_seen {
                events.push(event_value(event.take(), data.take().unwrap_or_default()));
            }
            event = None;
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

    if data_seen {
        events.push(event_value(event, data.unwrap_or_default()));
    }
    events
}

fn event_value(event: Option<String>, data: String) -> Value {
    let parsed = serde_json::from_str::<Value>(&data).unwrap_or(Value::String(data));
    let event = event.map_or(Value::Null, Value::String);
    serde_json::json!({ "event": event, "data": parsed })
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
}
