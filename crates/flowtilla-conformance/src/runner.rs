use std::net::TcpListener;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};
use ureq::{http, Agent};

use crate::normalize::{self, Normalizer};
use crate::scenario::{self, Loaded, Step};
use crate::sse;
use crate::target::{self, Target};

const TRACKED_HEADERS: [&str; 5] = [
    "content-type",
    "retry-after",
    "allow",
    "cache-control",
    "x-accel-buffering",
];
const RESERVED_PORTS: [u16; 2] = [8000, 8013];
const HEALTH_WAIT: Duration = Duration::from_secs(60);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(60);
const HEALTH_POLL: Duration = Duration::from_millis(100);
const STOP_WAIT: Duration = Duration::from_secs(5);
const STOP_POLL: Duration = Duration::from_millis(50);
const LOG_TAIL_LINES: usize = 20;

pub struct Options {
    pub target: String,
    pub out: PathBuf,
    pub scenarios_dir: PathBuf,
    pub targets: PathBuf,
    pub normalize: PathBuf,
    pub only: Vec<String>,
}

/// Runs every selected scenario against the named target and writes the raw and
/// normalized results under `out`. The exit code is the number of scenarios that
/// failed, clamped to 0 or 1.
///
/// # Errors
///
/// Returns an error when the targets file, the normalize rules or the scenarios
/// cannot be loaded, when the output directory cannot be created, or when a
/// result file cannot be written.
pub fn run(opts: &Options) -> Result<i32, String> {
    let targets = target::load(&opts.targets)?;
    let target = targets
        .get(&opts.target)
        .ok_or_else(|| format!("no such target: {}", opts.target))?;
    let rules = normalize::load_rules(&opts.normalize)?;
    let normalizer = Normalizer::new(&rules);
    let all = scenario::load_dir(&opts.scenarios_dir)?;
    let selected = scenario::select(&all, &opts.only)?;
    std::fs::create_dir_all(&opts.out).map_err(|e| format!("cannot create {}: {e}", opts.out.display()))?;

    let agent = agent();
    let mut failed = 0;
    for loaded in &selected {
        if !run_scenario(&agent, &normalizer, target, &opts.out, loaded)? {
            failed += 1;
        }
    }
    println!("{} scenarios, {} failed", selected.len(), failed);
    Ok(i32::from(failed != 0))
}

fn run_scenario(
    agent: &Agent,
    normalizer: &Normalizer,
    target: &Target,
    out: &Path,
    loaded: &Loaded,
) -> Result<bool, String> {
    let id = loaded.scenario.name.as_str();
    let port = free_port()?;
    println!("{id}: port {port}");
    let log_path = out.join(format!("{id}.server.log"));
    let mut child = match spawn(target, port, &loaded.scenario.server_args, &log_path) {
        Ok(child) => child,
        Err(e) => {
            println!("{id}: spawn failed: {e}");
            let value = json!({"error": format!("spawn failed: {e}")});
            write_results(out, id, &value, normalizer)?;
            return Ok(false);
        }
    };

    let (value, ok) = match wait_health(agent, port, &mut child, &log_path) {
        Ok(()) => {
            let steps = run_steps(agent, port, &loaded.scenario.steps);
            let ok = !steps.iter().any(|step| step.get("error").is_some());
            if ok {
                println!("{id}: ok ({} steps)", steps.len());
            }
            (json!({"steps": steps}), ok)
        }
        Err(e) => {
            println!("{id}: {e}");
            (json!({"error": e}), false)
        }
    };

    stop(&mut child);
    write_results(out, id, &value, normalizer)?;
    Ok(ok)
}

fn agent() -> Agent {
    let config = ureq::config::Config::builder()
        .http_status_as_error(false)
        .timeout_connect(Some(REQUEST_TIMEOUT))
        .timeout_recv_response(Some(REQUEST_TIMEOUT))
        .timeout_send_body(Some(REQUEST_TIMEOUT))
        .timeout_per_read(Some(REQUEST_TIMEOUT))
        .timeout_per_write(Some(REQUEST_TIMEOUT))
        .build();
    Agent::new_with_config(config)
}

fn free_port() -> Result<u16, String> {
    for _ in 0..100 {
        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("cannot bind a free port: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("cannot read the local address: {e}"))?
            .port();
        drop(listener);
        if !RESERVED_PORTS.contains(&port) {
            return Ok(port);
        }
    }
    Err("cannot find a free port".to_string())
}

fn spawn(target: &Target, port: u16, server_args: &[String], log_path: &Path) -> Result<Child, String> {
    let argv = target::expand(&target.cmd, port, server_args);
    let Some(program) = argv.first() else {
        return Err("target cmd is empty".to_string());
    };
    let log = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(log_path)
        .map_err(|e| format!("cannot create {}: {e}", log_path.display()))?;
    let stdout = log.try_clone().map_err(|e| format!("cannot clone the log file: {e}"))?;
    let stderr = log.try_clone().map_err(|e| format!("cannot clone the log file: {e}"))?;
    let cwd = if target.cwd.is_empty() {
        Path::new(".")
    } else {
        Path::new(&target.cwd)
    };
    let mut command = Command::new(program);
    command
        .args(&argv[1..])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(stdout))
        .stderr(Stdio::from(stderr))
        .process_group(0);
    for (key, value) in &target.env {
        command.env(key, value);
    }
    command.spawn().map_err(|e| format!("cannot start {program}: {e}"))
}

fn wait_health(agent: &Agent, port: u16, child: &mut Child, log_path: &Path) -> Result<(), String> {
    let url = format!("http://127.0.0.1:{port}/health");
    let deadline = Instant::now() + HEALTH_WAIT;
    loop {
        if let Some(status) = child
            .try_wait()
            .map_err(|e| format!("server did not start: cannot wait for the child: {e}"))?
        {
            return Err(format!(
                "server did not start: process exited with {status}{}",
                log_tail(log_path)
            ));
        }
        if let Ok(response) = agent.get(&url).call() {
            if response.status().as_u16() == 200 {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "server did not start: no 200 from {url} within {}s{}",
                HEALTH_WAIT.as_secs(),
                log_tail(log_path)
            ));
        }
        std::thread::sleep(HEALTH_POLL);
    }
}

fn log_tail(log_path: &Path) -> String {
    let Ok(text) = std::fs::read_to_string(log_path) else {
        return String::new();
    };
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return String::new();
    }
    let start = lines.len().saturating_sub(LOG_TAIL_LINES);
    format!(
        "\n--- last {} log lines ---\n{}",
        lines.len() - start,
        lines[start..].join("\n")
    )
}

fn run_steps(agent: &Agent, port: u16, steps: &[Step]) -> Vec<Value> {
    steps.iter().map(|step| run_step(agent, port, step)).collect()
}

fn run_step(agent: &Agent, port: u16, step: &Step) -> Value {
    let url = format!("http://127.0.0.1:{port}{}", step.path);
    let body: Option<Vec<u8>> = match (&step.body, &step.raw_body) {
        (Some(value), None) => match serde_json::to_vec(value) {
            Ok(bytes) => Some(bytes),
            Err(e) => return json!({"error": format!("cannot encode body: {e}")}),
        },
        (None, Some(raw)) => Some(raw.as_bytes().to_vec()),
        (None, None) => None,
        (Some(_), Some(_)) => {
            return json!({"error": "step has both body and raw_body"});
        }
    };

    let mut builder = http::Request::builder().method(step.method.as_str()).uri(&url);
    for (name, value) in &step.headers {
        builder = builder.header(name.as_str(), value.as_str());
    }
    let response = match body {
        Some(bytes) => match builder.body(bytes) {
            Ok(request) => agent.run(request),
            Err(e) => return json!({"error": format!("cannot build the request: {e}")}),
        },
        None => match builder.body(()) {
            Ok(request) => agent.run(request),
            Err(e) => return json!({"error": format!("cannot build the request: {e}")}),
        },
    };
    let response = match response {
        Ok(response) => response,
        Err(e) => return json!({"error": format!("request failed: {e}")}),
    };

    let status = response.status().as_u16();
    let headers = tracked_headers(response.headers());
    let content_type = headers
        .get("content-type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let text = match response.into_body().with_config().read_to_vec() {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(e) => {
            return json!({
                "status": status,
                "headers": Value::Object(headers),
                "error": format!("cannot read the body: {e}")
            })
        }
    };

    let body_value = if content_type.starts_with("text/event-stream") {
        Value::Array(sse::parse(&text))
    } else if content_type.starts_with("application/json") {
        serde_json::from_str(&text).unwrap_or_else(|_| json!({"text": text}))
    } else {
        json!({"text": text})
    };

    let mut recorded = Map::new();
    recorded.insert("status".to_string(), json!(status));
    if !headers.is_empty() {
        recorded.insert("headers".to_string(), Value::Object(headers));
    }
    recorded.insert("body".to_string(), body_value);
    Value::Object(recorded)
}

fn tracked_headers(headers: &http::HeaderMap) -> Map<String, Value> {
    let mut out = Map::new();
    for name in TRACKED_HEADERS {
        let values: Vec<&http::HeaderValue> = headers.get_all(name).iter().collect();
        if let Some(joined) = join_header_values(&values) {
            out.insert(name.to_string(), json!(joined));
        }
    }
    out
}

fn join_header_values(values: &[&http::HeaderValue]) -> Option<String> {
    if values.is_empty() {
        return None;
    }
    let parts: Vec<String> = values
        .iter()
        .map(|value| value.to_str().unwrap_or("<non-utf8>").to_string())
        .collect();
    Some(parts.join(", "))
}

fn stop(child: &mut Child) {
    // The child was started with `process_group(0)`, so its pid is also the id
    // of its own process group; signalling the group takes the whole tree down.
    // A child pid always fits in an `i32` and is positive, so both conversions
    // below succeed; if they ever did not there is no group to signal and we
    // just fall through to the waits.
    let Ok(pgid_raw) = i32::try_from(child.id()) else {
        return;
    };
    let Some(pgid) = rustix::process::Pid::from_raw(pgid_raw) else {
        return;
    };
    // The old `libc::killpg` call discarded its result, and a group that has
    // already exited is not an error here, so this keeps ignoring it the same way.
    let _ = rustix::process::kill_process_group(pgid, rustix::process::Signal::TERM);
    if wait_bounded(child, STOP_WAIT) {
        return;
    }
    let _ = rustix::process::kill_process_group(pgid, rustix::process::Signal::KILL);
    if !wait_bounded(child, STOP_WAIT) {
        eprintln!("warning: process {} did not exit", child.id());
    }
}

fn wait_bounded(child: &mut Child, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(None) => {}
            Ok(Some(_)) | Err(_) => return true,
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(STOP_POLL);
    }
}

fn write_results(out: &Path, id: &str, value: &Value, normalizer: &Normalizer) -> Result<(), String> {
    let raw_path = out.join(format!("{id}.raw.json"));
    let normalized_path = out.join(format!("{id}.json"));
    let raw = serde_json::to_string_pretty(value).map_err(|e| format!("cannot encode {}: {e}", raw_path.display()))?;
    std::fs::write(&raw_path, format!("{raw}\n")).map_err(|e| format!("cannot write {}: {e}", raw_path.display()))?;
    let norm = normalizer.normalize(value);
    let text =
        serde_json::to_string_pretty(&norm).map_err(|e| format!("cannot encode {}: {e}", normalized_path.display()))?;
    std::fs::write(&normalized_path, format!("{text}\n"))
        .map_err(|e| format!("cannot write {}: {e}", normalized_path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracked_headers_join_values_in_order_and_mark_non_utf8() -> Result<(), Box<dyn std::error::Error>> {
        let a = http::HeaderValue::from_str("a")?;
        let b = http::HeaderValue::from_str("b")?;
        assert_eq!(join_header_values(&[&a, &b]), Some("a, b".to_string()));
        let bad = http::HeaderValue::from_bytes(&[0xff])?;
        assert_eq!(join_header_values(&[&bad]), Some("<non-utf8>".to_string()));
        assert_eq!(join_header_values(&[]), None);

        let mut map = http::HeaderMap::new();
        map.append("content-type", http::HeaderValue::from_str("a")?);
        map.append("content-type", http::HeaderValue::from_str("b")?);
        map.append("allow", http::HeaderValue::from_bytes(&[0xff])?);
        let out = tracked_headers(&map);
        assert_eq!(out.get("content-type"), Some(&json!("a, b")));
        assert_eq!(out.get("allow"), Some(&json!("<non-utf8>")));
        assert!(out.get("retry-after").is_none());
        assert!(tracked_headers(&http::HeaderMap::new()).is_empty());
        Ok(())
    }
}
