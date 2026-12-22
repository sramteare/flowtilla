//! Graceful stop part 2: the first SIGTERM/SIGINT drains admitted streaming
//! turns (bounded by `--stop-drain-s`) before the router stop. Real binary,
//! fake engine via the tee, raw-socket HTTP, `kill` for signals - the
//! `basalt_s_binary.rs` harness. Long streams are long by prompt token count
//! (the fake's prompt read), never by a sleep in the test.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "support/graceful_boot.rs"]
pub mod graceful_boot;

use graceful_boot::proc_guard::{descendants, own_pid};
use graceful_boot::{scratch, Boot, ALIAS, BOOT_WAIT, READ_WAIT, STOP_WAIT, TEST_BUDGET};
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Command, ExitStatus};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// A prompt long by token count: `LONGREPLY` makes the fake answer its
/// 55-token long reply, and 12000 bytes of prompt read at 32 tokens / 10 ms
/// keeps the turn running several seconds.
fn long_prompt() -> String {
    format!("LONGREPLY {}", "x".repeat(12_000))
}

fn chat_body(prompt: &str) -> Value {
    json!({"model": ALIAS, "messages": [{"role": "user", "content": prompt}], "max_tokens": 55, "stream": true})
}

struct Reply {
    status: u16,
    body: Vec<u8>,
}

fn unchunk(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < body.len() {
        let stop = body[i..]
            .windows(2)
            .position(|window| window == b"\r\n")
            .map_or(body.len(), |n| i + n);
        let size = usize::from_str_radix(
            String::from_utf8_lossy(&body[i..stop]).split(';').next().unwrap_or(""),
            16,
        )
        .unwrap_or(0);
        if size == 0 {
            break;
        }
        i = (stop + 2).min(body.len());
        let end = (i + size).min(body.len());
        out.extend_from_slice(&body[i..end]);
        i = end;
        if body[i..].starts_with(b"\r\n") {
            i += 2;
        } else if body.get(i) == Some(&b'\n') {
            i += 1;
        }
    }
    out
}

fn wire(method: &str, path: &str, body: &[u8]) -> Vec<u8> {
    let length = if body.is_empty() {
        String::new()
    } else {
        format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len())
    };
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: graceful-stop\r\nAccept: */*\r\n{length}Connection: close\r\n\r\n"
    )
    .into_bytes();
    req.extend_from_slice(body);
    req
}

fn exchange(port: u16, req: &[u8], deadline: Instant) -> Reply {
    let left = || {
        let bound = deadline.saturating_duration_since(Instant::now()).min(READ_WAIT);
        (bound >= Duration::from_millis(1)).then_some(bound)
    };
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let Some(bound) = left() else {
        return Reply {
            status: 0,
            body: Vec::new(),
        };
    };
    let Ok(mut socket) = TcpStream::connect_timeout(&addr, bound) else {
        return Reply {
            status: 0,
            body: Vec::new(),
        };
    };
    if socket.write_all(req).is_err() {
        return Reply {
            status: 0,
            body: Vec::new(),
        };
    }
    let mut data: Vec<u8> = Vec::new();
    let mut buf = [0_u8; 8192];
    while let Some(bound) = left() {
        let _ = socket.set_read_timeout(Some(bound));
        match socket.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buf[..n]),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => break,
            Err(_) => break,
        }
    }
    let text = String::from_utf8_lossy(&data).into_owned();
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    let chunked = text.lines().any(|line| {
        line.to_ascii_lowercase().starts_with("transfer-encoding:") && line.to_ascii_lowercase().contains("chunked")
    });
    let payload = match data.windows(4).position(|window| window == b"\r\n\r\n") {
        Some(n) => data[n + 4..].to_vec(),
        None => Vec::new(),
    };
    Reply {
        status,
        body: if chunked { unchunk(&payload) } else { payload },
    }
}

fn wait_health(boot: &mut Boot, within: Duration) {
    let deadline = Instant::now() + within;
    loop {
        let exited = boot.child.try_wait().expect("try_wait the flowtilla child");
        assert!(
            exited.is_none(),
            "flowtilla exited with {exited:?} before /health was 200: {}",
            boot.tails()
        );
        if exchange(boot.port, &wire("GET", "/health", &[]), deadline).status == 200 {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "GET /health never answered 200: {}",
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

struct Rig {
    boot: Boot,
    deadline: Instant,
}

impl Rig {
    fn new(name: &str, engine_extra: &[String], cli_extra: &[String]) -> Self {
        let dir = scratch(name);
        let mut boot = Boot::start(&dir, engine_extra, cli_extra);
        wait_health(&mut boot, BOOT_WAIT);
        Self {
            boot,
            deadline: Instant::now() + TEST_BUDGET,
        }
    }

    /// A streaming chat request on its own thread; the answer lands when the
    /// stream ends (or the process exits and closes the socket).
    fn stream_chat(&self) -> std::thread::JoinHandle<Reply> {
        let port = self.boot.port;
        let deadline = self.deadline;
        let payload = serde_json::to_vec(&chat_body(&long_prompt())).expect("the body is JSON");
        std::thread::spawn(move || exchange(port, &wire("POST", "/v1/chat/completions", &payload), deadline))
    }

    /// Wait (bounded, polling `/slots`) until a row shows a running turn:
    /// the request is admitted and counted by the drain gate.
    fn wait_running(&self) {
        loop {
            let reply = exchange(self.boot.port, &wire("GET", "/slots", &[]), self.deadline);
            let rows: Value = serde_json::from_slice(&reply.body).unwrap_or(Value::Null);
            if rows
                .as_array()
                .is_some_and(|rows| rows.iter().any(|row| row["is_processing"] == json!(true)))
            {
                return;
            }
            assert!(
                Instant::now() < self.deadline,
                "/slots never showed a running turn: {}",
                self.boot.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn send_term(&self) {
        let mut kill = Command::new("kill")
            .args(["-TERM", &self.boot.child.id().to_string()])
            .spawn()
            .expect("kill -TERM on our own child");
        assert!(kill.wait().expect("kill waits").success(), "kill -TERM succeeded");
    }

    fn health(&self) -> Value {
        let reply = exchange(self.boot.port, &wire("GET", "/health", &[]), self.deadline);
        assert_eq!(
            reply.status,
            200,
            "health answers 200: {}",
            String::from_utf8_lossy(&reply.body)
        );
        serde_json::from_slice(&reply.body).expect("health is JSON")
    }

    /// Poll `/health` (bounded, on the draining flag) until it reports draining.
    fn wait_draining(&self) {
        loop {
            if self.health()["draining"] == json!(true) {
                return;
            }
            assert!(
                Instant::now() < self.deadline,
                "/health never reported draining: {}",
                self.boot.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// Wait for the stream thread, bounded by `within`.
    fn join_stream(&self, handle: std::thread::JoinHandle<Reply>, within: Duration) -> Reply {
        let deadline = Instant::now() + within;
        loop {
            if handle.is_finished() {
                return handle.join().expect("the stream thread ends");
            }
            assert!(
                Instant::now() < deadline,
                "the stream did not end within {} s: {}",
                within.as_secs(),
                self.boot.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn wait_exit(&mut self, within: Duration) -> ExitStatus {
        let deadline = Instant::now() + within;
        loop {
            if let Some(status) = self.boot.child.try_wait().expect("try_wait the flowtilla child") {
                return status;
            }
            assert!(
                Instant::now() < deadline,
                "flowtilla did not exit within {} s: {}",
                within.as_secs(),
                self.boot.tails()
            );
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    fn assert_exit_0(&mut self, within: Duration) {
        let status = self.wait_exit(within);
        assert_eq!(
            status.code(),
            Some(0),
            "flowtilla exits 0: {status:?}\n{}",
            self.boot.tails()
        );
    }
}

fn assert_normal_finish(reply: &Reply) {
    assert_eq!(reply.status, 200, "the stream answers 200");
    let text = String::from_utf8_lossy(&reply.body);
    assert!(text.contains("data: [DONE]"), "the stream ends on [DONE]: {text}");
    assert!(
        text.contains("\"finish_reason\": \"stop\""),
        "the stream ends with a normal finish_reason: {text}"
    );
    assert!(!text.contains("\"error\""), "the stream carries no error frame: {text}");
}

/// (1) A long streaming turn, SIGTERM mid-stream: the stream completes with
/// its full output and a normal finish_reason, and the process exits 0.
#[test]
fn first_signal_lets_a_streaming_turn_finish() {
    let mut rig = Rig::new("finish", &[], &[]);
    let stream = rig.stream_chat();
    rig.wait_running();
    rig.send_term();
    let reply = rig.join_stream(stream, Duration::from_secs(30));
    assert_normal_finish(&reply);
    rig.assert_exit_0(STOP_WAIT);
}

/// (2) While Settling holds a long stream open, a new POST gets 503
/// "the server is stopping" and /health reports draining.
#[test]
fn settling_refuses_new_turns_and_health_reports_draining() {
    let mut rig = Rig::new("refuse", &[], &[]);
    let stream = rig.stream_chat();
    rig.wait_running();
    rig.send_term();
    rig.wait_draining();
    let payload = serde_json::to_vec(&chat_body("hi")).expect("the body is JSON");
    let reply = exchange(
        rig.boot.port,
        &wire("POST", "/v1/chat/completions", &payload),
        rig.deadline,
    );
    assert_eq!(
        reply.status,
        503,
        "a new turn is refused while draining: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert!(
        String::from_utf8_lossy(&reply.body).contains("the server is stopping"),
        "the refusal names the stopping server: {}",
        String::from_utf8_lossy(&reply.body)
    );
    assert_eq!(rig.health()["draining"], json!(true), "health still reports draining");
    let reply = rig.join_stream(stream, Duration::from_secs(30));
    assert_normal_finish(&reply);
    rig.assert_exit_0(STOP_WAIT);
}

/// (3) The exit waits for the engine's end: `--quit-delay 3` through the
/// quit-delay wrapper (the verbatim fake engine never sees the flag), no
/// requests in flight, SIGTERM - the process does not exit before the delay.
#[test]
fn exit_waits_for_the_engine_quit_delay() {
    let mut rig = Rig::new("quit_delay", &["--quit-delay".to_string(), "3".to_string()], &[]);
    let began = Instant::now();
    rig.send_term();
    let status = rig.wait_exit(Duration::from_secs(20));
    let elapsed = began.elapsed();
    assert_eq!(
        status.code(),
        Some(0),
        "flowtilla exits 0: {status:?}\n{}",
        rig.boot.tails()
    );
    assert!(
        elapsed >= Duration::from_millis(2800),
        "exit waited for the engine's quit delay: {elapsed:?}"
    );
}

/// (4) The bound: `--stop-drain-s 2` with a much longer stream - the stream
/// is cut shortly after the bound and the process exits.
#[test]
fn drain_bound_cuts_the_stream() {
    let mut rig = Rig::new("bound", &[], &["--stop-drain-s".to_string(), "2".to_string()]);
    let stream = rig.stream_chat();
    rig.wait_running();
    let began = Instant::now();
    rig.send_term();
    let reply = rig.join_stream(stream, Duration::from_secs(20));
    let elapsed = began.elapsed();
    assert!(
        elapsed >= Duration::from_millis(1500),
        "the cut waited for the bound: {elapsed:?}"
    );
    let text = String::from_utf8_lossy(&reply.body);
    assert!(
        !text.contains("\"finish_reason\": \"stop\"") || text.contains("the server is stopping"),
        "the stream is cut, not finished normally: {text}"
    );
    rig.assert_exit_0(STOP_WAIT);
}

/// (5) A second SIGTERM during Settling skips the drain: the server stops
/// at once (the stream is cut) instead of waiting on the large bound.
#[test]
fn second_signal_skips_the_drain() {
    let mut rig = Rig::new("second", &[], &[]);
    let stream = rig.stream_chat();
    rig.wait_running();
    rig.send_term();
    rig.wait_draining();
    let began = Instant::now();
    rig.send_term();
    let status = rig.wait_exit(Duration::from_secs(15));
    let elapsed = began.elapsed();
    assert_eq!(
        status.code(),
        Some(0),
        "flowtilla exits 0: {status:?}\n{}",
        rig.boot.tails()
    );
    assert!(
        elapsed < Duration::from_secs(10),
        "the second signal stopped the server at once: {elapsed:?}"
    );
    let reply = rig.join_stream(stream, Duration::from_secs(10));
    let text = String::from_utf8_lossy(&reply.body);
    assert!(
        !text.contains("\"finish_reason\": \"stop\"") || text.contains("the server is stopping"),
        "the stream is cut by the forced stop, not finished normally: {text}"
    );
    // The live tree must be empty after the forced stop.
    let deadline = Instant::now() + Duration::from_secs(10);
    let left = loop {
        let left: Vec<u32> = descendants(own_pid())
            .into_iter()
            .filter(|pid| match fs::read_to_string(format!("/proc/{pid}/stat")) {
                Ok(stat) => stat
                    .rfind(')')
                    .and_then(|end| stat[end + 1..].split_whitespace().next())
                    .is_some_and(|state| state != "Z" && state != "X"),
                Err(_) => false,
            })
            .collect();
        if left.is_empty() || Instant::now() >= deadline {
            break left;
        }
        std::thread::sleep(Duration::from_millis(200));
    };
    assert!(left.is_empty(), "processes {left:?} still alive after the forced stop");
}
