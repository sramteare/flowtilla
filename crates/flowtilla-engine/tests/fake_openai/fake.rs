// The fake records requests through a plain std mutex; the workspace ban of
// `clippy.toml` targets the router's state ownership (plan §7.4).
#![allow(clippy::disallowed_types)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fmt::Write as _;
use std::fs;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

const ADDR: &str = "127.0.0.1:0";
const UNVERIFIED: &str = "# unverified: from docs/code";
const SOURCE: &str = "# source: ";

type SeenLog = Arc<Mutex<Vec<Seen>>>;
type ArcFlag = Arc<AtomicBool>;

#[derive(Clone)]
pub struct Resp {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

pub fn check_header(header: &str) -> Result<(), String> {
    let mut lines = header.lines();
    let first = lines.next().unwrap_or_default();
    let second = lines.next().unwrap_or_default();
    if first != UNVERIFIED {
        return Err(format!("first line must be {UNVERIFIED:?}, got {first:?}"));
    }
    if !second.starts_with(SOURCE) {
        return Err(format!("second line must start with {SOURCE:?}, got {second:?}"));
    }
    Ok(())
}

pub fn load(path: &Path) -> Resp {
    let name = path.display().to_string();
    let raw = fs::read(path).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut status: Option<u16> = None;
    let mut headers: Vec<(String, String)> = Vec::new();
    let mut head = String::new();
    let mut pos = 0usize;
    loop {
        let rest = &raw[pos..];
        let Some(nl) = rest.iter().position(|b| *b == b'\n') else {
            panic!("{name}: no blank line after headers");
        };
        let text = String::from_utf8_lossy(&rest[..nl]);
        let line = text.strip_suffix('\r').unwrap_or(&text);
        pos += nl + 1;
        if line.is_empty() {
            break;
        }
        head.push_str(line);
        head.push('\n');
        if line.starts_with('#') {
            continue;
        }
        if let Some(v) = line.strip_prefix("status: ") {
            let parsed: u16 = v
                .trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name}: bad status {line:?}"));
            status = Some(parsed);
        } else if let Some(v) = line.strip_prefix("header: ") {
            let pair = v
                .split_once(": ")
                .unwrap_or_else(|| panic!("{name}: bad header line {line:?}"));
            headers.push((pair.0.trim().to_owned(), pair.1.trim().to_owned()));
        } else {
            panic!("{name}: malformed header line {line:?}");
        }
    }
    check_header(&head).unwrap_or_else(|e| panic!("{name}: {e}"));
    let status = status.unwrap_or_else(|| panic!("{name}: no status line"));
    Resp {
        status,
        headers,
        body: raw[pos..].to_vec(),
    }
}

pub fn fixture(rel: &str) -> Resp {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests");
    p.push("data");
    p.push("openai_child");
    p.push(rel);
    load(&p)
}

#[derive(Clone)]
pub enum Step {
    Send(Resp),
    SseHead(u16),
    Chunk(Vec<u8>),
    Stall(Duration),
    Close,
}

pub fn sse_steps(resp: &Resp) -> Vec<Step> {
    let text = String::from_utf8_lossy(&resp.body).into_owned();
    let mut steps = vec![Step::SseHead(resp.status)];
    for ev in text.split("\n\n").filter(|e| !e.trim().is_empty()) {
        let mut data = ev.to_owned();
        if !data.ends_with('\n') {
            data.push('\n');
        }
        steps.push(Step::Chunk(format!("{data}\n").into_bytes()));
    }
    steps
}

pub struct Route {
    pub method: &'static str,
    pub path: &'static str,
    pub answers: Vec<Vec<Step>>,
}

impl Route {
    pub fn get(path: &'static str, answers: Vec<Vec<Step>>) -> Self {
        Self {
            method: "GET",
            path,
            answers,
        }
    }

    pub fn post(path: &'static str, answers: Vec<Vec<Step>>) -> Self {
        Self {
            method: "POST",
            path,
            answers,
        }
    }
}

#[derive(Clone)]
pub struct Seen {
    pub method: String,
    pub path: String,
    pub body: Vec<u8>,
}

struct Conn {
    stream: TcpStream,
}

impl Conn {
    fn read_byte(&mut self) -> std::io::Result<u8> {
        let mut b = [0u8; 1];
        if self.stream.read(&mut b)? == 0 {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        Ok(b[0])
    }

    fn read_line(&mut self) -> std::io::Result<String> {
        let mut out: Vec<u8> = Vec::new();
        loop {
            let b = self.read_byte()?;
            if b == b'\n' {
                break;
            }
            if b != b'\r' {
                out.push(b);
            }
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    fn read_exact(&mut self, n: usize) -> std::io::Result<Vec<u8>> {
        let mut out = vec![0u8; n];
        self.stream.read_exact(&mut out)?;
        Ok(out)
    }

    fn write_all(&mut self, data: &[u8]) -> std::io::Result<()> {
        self.stream.write_all(data)?;
        self.stream.flush()
    }
}

struct Ctl {
    counters: Vec<AtomicUsize>,
    seen: SeenLog,
    shutdown: ArcFlag,
}

struct Shared {
    routes: Vec<Route>,
    ctl: Ctl,
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

type Req = (String, String, Vec<u8>, bool);

fn read_request(conn: &mut Conn) -> std::io::Result<Option<Req>> {
    let request_line = match conn.read_line() {
        Ok(line) => line,
        Err(e) if e.kind() == ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    };
    let mut parts = request_line.split(' ');
    let method = parts.next().unwrap_or_default().to_owned();
    let path = parts.next().unwrap_or_default().to_owned();
    if parts.next().is_none() {
        return Ok(None);
    }
    let mut headers: Vec<(String, String)> = Vec::new();
    loop {
        let line = conn.read_line()?;
        if line.is_empty() {
            break;
        }
        if let Some((n, v)) = line.split_once(':') {
            headers.push((n.trim().to_lowercase(), v.trim().to_owned()));
        }
    }
    let header_of = |name: &str| headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone());
    let mut body = Vec::new();
    if header_of("transfer-encoding").is_some_and(|v| v.to_lowercase().contains("chunked")) {
        loop {
            let size = u64::from_str_radix(conn.read_line()?.trim(), 16).unwrap_or(0);
            if size == 0 {
                let _ = conn.read_line();
                break;
            }
            body.extend_from_slice(&conn.read_exact(usize::try_from(size).unwrap_or(usize::MAX))?);
            let _ = conn.read_line();
        }
    } else if let Some(len) = header_of("content-length") {
        body = conn.read_exact(len.trim().parse().unwrap_or(0))?;
    }
    let close = header_of("connection").is_some_and(|v| v.to_lowercase() == "close");
    Ok(Some((method, path, body, close)))
}

fn route_steps<'a>(routes: &'a [Route], counters: &[AtomicUsize], method: &str, path: &str) -> Option<&'a [Step]> {
    let i = routes
        .iter()
        .position(|r| r.method == method && r.path == path && !r.answers.is_empty())?;
    let n = counters[i].fetch_add(1, Ordering::SeqCst);
    let answers = &routes[i].answers;
    Some(&answers[std::cmp::min(n, answers.len() - 1)])
}

fn send(conn: &mut Conn, status: u16, headers: &[(String, String)], body: &[u8], keep: bool) -> std::io::Result<()> {
    let code = reason(status);
    let tail = if keep { "keep-alive" } else { "close" };
    let mut head = format!("HTTP/1.1 {status} {code}\r\n");
    for (n, v) in headers {
        write!(head, "{n}: {v}\r\n").expect("write to a String");
    }
    let len = body.len();
    write!(head, "Content-Length: {len}\r\nConnection: {tail}\r\n\r\n").expect("write to a String");
    conn.write_all(head.as_bytes())?;
    conn.write_all(body)
}

fn close_now(conn: &mut Conn) -> std::io::Result<()> {
    conn.stream.shutdown(Shutdown::Both)
}

fn run_steps(conn: &mut Conn, steps: &[Step], keep: bool, shutdown: &AtomicBool) -> std::io::Result<bool> {
    let mut sse = false;
    let mut closed = false;
    for step in steps {
        match step {
            Step::Send(resp) => send(conn, resp.status, &resp.headers, &resp.body, keep)?,
            Step::SseHead(status) => {
                let code = reason(*status);
                let tail = if keep { "keep-alive" } else { "close" };
                let head = format!("HTTP/1.1 {status} {code}\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: {tail}\r\n\r\n");
                conn.write_all(head.as_bytes())?;
                sse = true;
            }
            Step::Chunk(data) => {
                let len = data.len();
                conn.write_all(format!("{len:x}\r\n").as_bytes())?;
                conn.write_all(data)?;
                conn.write_all(b"\r\n")?;
            }
            Step::Stall(d) => {
                let mut left = *d;
                while !left.is_zero() {
                    if shutdown.load(Ordering::SeqCst) {
                        return Ok(false);
                    }
                    let nap = std::cmp::min(left, Duration::from_millis(20));
                    std::thread::sleep(nap);
                    left -= nap;
                }
            }
            Step::Close => {
                close_now(conn)?;
                closed = true;
                break;
            }
        }
    }
    if sse && !closed {
        conn.write_all(b"0\r\n\r\n")?;
    }
    if !keep {
        let _ = conn.stream.shutdown(Shutdown::Both);
    }
    Ok(keep && !closed)
}

fn handle_conn(stream: TcpStream, routes: &[Route], ctl: &Ctl) -> std::io::Result<()> {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut conn = Conn { stream };
    loop {
        let Some((method, path, body, close)) = read_request(&mut conn)? else {
            return Ok(());
        };
        ctl.seen.lock().expect("fake: seen lock").push(Seen {
            method: method.clone(),
            path: path.clone(),
            body,
        });
        let Some(steps) = route_steps(routes, &ctl.counters, &method, &path) else {
            send(&mut conn, 404, &[], br#"{"error":"not found"}"#, !close)?;
            if close {
                return Ok(());
            }
            continue;
        };
        if !run_steps(&mut conn, steps, !close, &ctl.shutdown)? {
            return Ok(());
        }
    }
}

fn serve(listener: &TcpListener, shared: &Arc<Shared>) -> Vec<JoinHandle<()>> {
    let mut handles: Vec<JoinHandle<()>> = Vec::new();
    loop {
        if shared.ctl.shutdown.load(Ordering::SeqCst) {
            break;
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let shared = Arc::clone(shared);
                let handle = std::thread::spawn(move || drop(handle_conn(stream, &shared.routes, &shared.ctl)));
                handles.retain(|h| !h.is_finished());
                handles.push(handle);
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => std::thread::sleep(Duration::from_millis(5)),
            Err(_) => break,
        }
    }
    handles
}

pub struct Fake {
    pub port: u16,
    shutdown: ArcFlag,
    seen: SeenLog,
    thread: Option<JoinHandle<Vec<JoinHandle<()>>>>,
}

pub fn start(routes: Vec<Route>) -> Fake {
    let listener = TcpListener::bind(ADDR).expect("fake: bind");
    let port = listener.local_addr().expect("fake: addr").port();
    listener.set_nonblocking(true).expect("fake: nonblocking");
    let shutdown = ArcFlag::new(AtomicBool::new(false));
    let seen = SeenLog::new(Mutex::new(Vec::new()));
    let counters = routes.iter().map(|_| AtomicUsize::new(0)).collect();
    let shared = Arc::new(Shared {
        routes,
        ctl: Ctl {
            counters,
            seen: Arc::clone(&seen),
            shutdown: Arc::clone(&shutdown),
        },
    });
    let thread = std::thread::spawn(move || serve(&listener, &shared));
    Fake {
        port,
        shutdown,
        seen,
        thread: Some(thread),
    }
}

impl Fake {
    pub fn requests(&self) -> Vec<Seen> {
        self.seen.lock().expect("fake: seen lock").clone()
    }
}

impl Drop for Fake {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            if let Ok(handles) = t.join() {
                for h in handles {
                    let _ = h.join();
                }
            }
        }
    }
}
