/// Mirrors `serve/api/grammar.py::_as_function` in Basalt v0.10.0, with
/// `tests/data/grammar_open/cases.json` as the golden.
///
/// The ld1 and ld8 corpora predate that opening, and their generators cannot run
/// at v0.10.0 because they import the removed `serve.handler._checked_max_tokens`;
/// apply the same opening to their recorded specs before comparing them.
pub fn open_like_v010(spec: &mut serde_json::Map<String, serde_json::Value>) {
    let Some(tools) = spec.get_mut("tools").and_then(serde_json::Value::as_array_mut) else {
        return;
    };

    for tool in tools {
        let Some(function) = tool.get_mut("function").and_then(serde_json::Value::as_object_mut) else {
            continue;
        };
        if function.get("strict").and_then(serde_json::Value::as_bool) == Some(true) {
            continue;
        }
        if !function.contains_key("parameters") {
            function.insert(
                "parameters".to_string(),
                serde_json::json!({"additionalProperties": true}),
            );
        } else if let Some(parameters) = function
            .get_mut("parameters")
            .and_then(serde_json::Value::as_object_mut)
        {
            if !parameters.contains_key("additionalProperties") {
                parameters.insert("additionalProperties".to_string(), serde_json::Value::Bool(true));
            }
        }
    }
}
