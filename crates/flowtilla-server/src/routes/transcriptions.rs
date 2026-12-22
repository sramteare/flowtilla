use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::response::Response;
use serde_json::Value;

use super::body::{err_body, json_response};
use super::service::{forward_to_service, resolve_service, service_path, ServiceKind};
use super::turn;
use super::Shared;

/// Answers `POST /v1/audio/transcriptions` by forwarding to a booked asr service
/// (P6.10 slice 2b, beyond parity); Python answers 501 for every `/v1/audio` path
/// (`serve/handler.py::NOT_IMPLEMENTED_FAMILIES`) and without an asr service this
/// server keeps that answer.
pub(crate) async fn transcriptions(State(shared): State<Shared>, req: Request) -> Response {
    let content_type = req
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let Some(content_type) = content_type else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &err_body(
                "invalid_request_error",
                "POST /v1/audio/transcriptions needs a multipart/form-data body",
            ),
        );
    };
    let media_type = content_type.split(';').next().unwrap_or_default().trim();
    if !media_type.eq_ignore_ascii_case("multipart/form-data") {
        return json_response(
            StatusCode::BAD_REQUEST,
            &err_body(
                "invalid_request_error",
                "POST /v1/audio/transcriptions needs a multipart/form-data body",
            ),
        );
    }

    let bytes = match turn::chat_body_bytes(req, shared.cfg.audio_max, turn::HTTP_BODY_S).await {
        Ok(b) => b,
        Err(answer) => return answer,
    };
    let model = model_field(&bytes, &content_type).map_or(Value::Null, Value::String);
    let (model, name) = match resolve_service(&shared, model, ServiceKind::Asr).await {
        Ok(resolved) => resolved,
        Err(answer) => return answer,
    };

    forward_to_service(
        &shared,
        model,
        service_path(&shared, &name, ServiceKind::Asr),
        content_type,
        Vec::from(bytes),
        "speech-to-text",
    )
    .await
}

fn model_field(body: &[u8], content_type: &str) -> Option<String> {
    let boundary = boundary_parameter(content_type)?;
    if boundary.is_empty() {
        return None;
    }
    let mut delimiter = b"--".to_vec();
    delimiter.extend_from_slice(boundary.as_bytes());
    let mut next = b"\r\n".to_vec();
    next.extend_from_slice(&delimiter);

    let mut delimiter_at = if body.starts_with(&delimiter) && delimiter_suffix(body, delimiter.len()).is_some() {
        0
    } else {
        next_delimiter(body, 0, &next)?
    };
    let mut model = None;
    loop {
        let after = delimiter_at + delimiter.len();
        let part_start = match delimiter_suffix(body, after)? {
            DelimiterSuffix::Close => return model,
            DelimiterSuffix::Part(part_start) => part_start,
        };
        let next_at = next_delimiter(body, part_start, &next)?;
        let part_end = next_at - 2;
        if model.is_none() {
            model = part_model(&body[part_start..part_end]);
        }
        delimiter_at = next_at;
    }
}

enum DelimiterSuffix {
    Close,
    Part(usize),
}

fn delimiter_suffix(body: &[u8], after: usize) -> Option<DelimiterSuffix> {
    let rest = body.get(after..)?;
    if rest.starts_with(b"--") {
        return Some(DelimiterSuffix::Close);
    }
    let mut part_start = after;
    while let Some(&byte) = body.get(part_start) {
        if byte != b' ' && byte != b'\t' {
            break;
        }
        part_start += 1;
    }
    if body.get(part_start..)?.starts_with(b"\r\n") {
        Some(DelimiterSuffix::Part(part_start + 2))
    } else {
        None
    }
}

fn boundary_parameter(content_type: &str) -> Option<String> {
    content_type.split(';').skip(1).find_map(|parameter| {
        let (name, value) = parameter.split_once('=')?;
        if !name.trim().eq_ignore_ascii_case("boundary") {
            return None;
        }
        let value = value.trim();
        let value = value
            .strip_prefix('"')
            .and_then(|value| value.strip_suffix('"'))
            .unwrap_or(value);
        Some(value.to_string())
    })
}

fn next_delimiter(body: &[u8], from: usize, needle: &[u8]) -> Option<usize> {
    let mut from = from;
    while from < body.len() {
        let relative = find_bytes(&body[from..], needle)?;
        let crlf = from + relative;
        let delimiter_at = crlf + 2;
        let after = crlf + needle.len();
        if delimiter_suffix(body, after).is_some() {
            return Some(delimiter_at);
        }
        from = crlf + 1;
    }
    None
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|window| window == needle)
}

fn part_model(part: &[u8]) -> Option<String> {
    let header_end = find_bytes(part, b"\r\n\r\n")?;
    let headers = std::str::from_utf8(&part[..header_end]).ok()?;
    let body = &part[header_end + 4..];
    for line in headers.split("\r\n") {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if !name.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        let mut parameters = Vec::new();
        let mut parameter_start = 0;
        let mut in_quotes = false;
        let mut escaped = false;
        for (index, character) in value.char_indices() {
            if escaped {
                escaped = false;
                continue;
            }
            if in_quotes && character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_quotes = !in_quotes;
            } else if character == ';' && !in_quotes {
                parameters.push(&value[parameter_start..index]);
                parameter_start = index + 1;
            }
        }
        parameters.push(&value[parameter_start..]);
        for parameter in parameters {
            let Some((name, value)) = parameter.split_once('=') else {
                continue;
            };
            if !name.trim().eq_ignore_ascii_case("name") {
                continue;
            }
            let value = value.trim();
            let value = value
                .strip_prefix('"')
                .and_then(|value| value.strip_suffix('"'))
                .unwrap_or(value);
            if value != "model" {
                return None;
            }
            let value = std::str::from_utf8(body).ok()?;
            return Some(
                value
                    .trim_matches(|character: char| character.is_ascii_whitespace())
                    .to_string(),
            );
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::model_field;

    fn multipart(boundary: &str, parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (name, filename, data) in parts {
            body.extend_from_slice(
                format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"").as_bytes(),
            );
            if let Some(filename) = filename {
                body.extend_from_slice(format!("; filename=\"{filename}\"").as_bytes());
            }
            body.extend_from_slice(b"\r\n");
            if filename.is_some() {
                body.extend_from_slice(b"Content-Type: application/octet-stream\r\n");
            }
            body.extend_from_slice(b"\r\n");
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        body
    }

    #[test]
    fn model_first() {
        let body = multipart("XyZ", &[("model", None, b"asr"), ("file", Some("a.wav"), b"RIFF")]);
        assert_eq!(
            model_field(&body, "multipart/form-data; boundary=XyZ"),
            Some("asr".to_string())
        );
    }

    #[test]
    fn model_last_after_a_five_mib_file() {
        let mut file = vec![0xff; 5 * 1024 * 1024];
        file[..8].copy_from_slice(b"\0\xff\r\n--\0\xff");
        let body = multipart("XyZ", &[("file", Some("a.wav"), &file), ("model", None, b"asr")]);
        assert_eq!(
            model_field(&body, "multipart/form-data; boundary=XyZ"),
            Some("asr".to_string())
        );
    }

    #[test]
    fn quoted_boundary() {
        let body = multipart("a b", &[("model", None, b" asr \r\n")]);
        assert_eq!(
            model_field(&body, "multipart/form-data; boundary=\"a b\""),
            Some("asr".to_string())
        );
    }

    #[test]
    fn unquoted_boundary_before_another_parameter() {
        let body = multipart("XyZ", &[("model", None, b"asr")]);
        assert_eq!(
            model_field(&body, "multipart/form-data; boundary=XyZ; charset=x"),
            Some("asr".to_string())
        );
    }

    #[test]
    fn upper_case_header_and_boundary_parameter() {
        let body = multipart("XyZ", &[("model", None, b"asr")]);
        let Ok(body) = String::from_utf8(body) else {
            panic!("ASCII multipart body");
        };
        let body = body.replace("Content-Disposition", "CONTENT-DISPOSITION");
        assert_eq!(
            model_field(body.as_bytes(), "multipart/form-data; BOUNDARY=XyZ"),
            Some("asr".to_string())
        );
    }

    #[test]
    fn no_model_part() {
        let body = multipart("XyZ", &[("file", Some("a.wav"), b"RIFF")]);
        assert_eq!(model_field(&body, "multipart/form-data; boundary=XyZ"), None);
    }

    #[test]
    fn model_x_is_not_model() {
        let body = multipart("XyZ", &[("model_x", None, b"asr")]);
        assert_eq!(model_field(&body, "multipart/form-data; boundary=XyZ"), None);
    }

    #[test]
    fn filename_model_is_not_the_model_field() {
        let body = multipart("XyZ", &[("file", Some("model"), b"RIFF")]);
        assert_eq!(model_field(&body, "multipart/form-data; boundary=XyZ"), None);
    }

    #[test]
    fn no_boundary_parameter() {
        let body = multipart("XyZ", &[("model", None, b"asr")]);
        assert_eq!(model_field(&body, "multipart/form-data"), None);
    }

    #[test]
    fn truncated_after_the_model_part() {
        let mut body = multipart("XyZ", &[("model", None, b"asr")]);
        let closing = b"--XyZ--\r\n";
        body.truncate(body.len() - closing.len());
        assert_eq!(model_field(&body, "multipart/form-data; boundary=XyZ"), None);
    }

    #[test]
    fn non_utf8_model() {
        let body = multipart("XyZ", &[("model", None, b"\xff")]);
        assert_eq!(model_field(&body, "multipart/form-data; boundary=XyZ"), None);
    }

    #[test]
    fn a_name_inside_a_filename_is_not_the_model() {
        let body = b"--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a;name=model;b.wav\"\r\n\r\nasr\r\n--XyZ--\r\n";
        assert_eq!(model_field(&body[..], "multipart/form-data; boundary=XyZ"), None);
    }

    #[test]
    fn a_quoted_semicolon_does_not_split_the_name() {
        let body = multipart("XyZ", &[("x; name=model; y", None, b"wrong"), ("model", None, b"asr")]);
        assert_eq!(
            model_field(&body, "multipart/form-data; boundary=XyZ"),
            Some("asr".to_string())
        );
    }

    #[test]
    fn trailing_space_after_a_delimiter_is_allowed() {
        let body = b"--XyZ \r\nContent-Disposition: form-data; name=\"file\"\r\n\r\nRIFF\r\n--XyZ\t\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nasr\r\n--XyZ--\r\n";
        assert_eq!(
            model_field(&body[..], "multipart/form-data; boundary=XyZ"),
            Some("asr".to_string())
        );
    }

    #[test]
    fn a_preamble_line_that_starts_like_the_boundary_is_skipped() {
        let body = b"--BX\r\n--B\r\nContent-Disposition: form-data; name=model\r\n\r\nasr\r\n--B--\r\n";
        assert_eq!(
            model_field(&body[..], "multipart/form-data; boundary=B"),
            Some("asr".to_string())
        );
    }
}
