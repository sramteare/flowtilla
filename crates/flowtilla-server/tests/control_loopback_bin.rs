//! Real-binary checks for the no-key control-peer gate. The server listens on
//! `0.0.0.0`; the fake engine and every scratch file stay under `logs/`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

#[path = "support/graceful_boot.rs"]
pub mod graceful_boot;

use graceful_boot::{scratch, Boot, BOOT_WAIT};
use std::io::{self, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream, UdpSocket};
use std::time::{Duration, Instant};

use socket2::{Domain, Protocol, SockAddr, Socket, Type};

const IO_WAIT: Duration = Duration::from_secs(5);
const VRAM_REFUSAL: &str = "{\"error\": {\"message\": \"the VRAM reserve can be changed only from this machine when no API key is set; set an API key to use controls from another machine\"}}";
const LOAD_REFUSAL: &str = "{\"error\": {\"message\": \"the model can be loaded or unloaded only from this machine when no API key is set; set an API key to use controls from another machine\"}}";
const WRONG_KEY: &str = "{\"error\": {\"type\": \"authentication_error\", \"message\": \"missing or wrong API key\"}}";

struct Reply {
    status: u16,
    body: String,
}

fn start_boot(name: &str, api_key: Option<&str>) -> Boot {
    let dir = scratch(&format!("control_loopback/{name}"));
    let cli = api_key.map_or_else(Vec::new, |key| vec!["--api-key".to_string(), key.to_string()]);
    Boot::start_on_host(&dir, &[], &cli, "0.0.0.0")
}

fn wait_ready(boot: &Boot) {
    let deadline = Instant::now() + BOOT_WAIT;
    let addr = SocketAddr::from(([127, 0, 0, 1], boot.port));
    loop {
        if let Ok(reply) = exchange(addr, "GET", "/health", &[], None) {
            if reply.status == 200 {
                return;
            }
        }
        assert!(
            Instant::now() < deadline,
            "the server did not become ready; descendants: {:?}; {}",
            graceful_boot::proc_guard::descendants(graceful_boot::proc_guard::own_pid()),
            boot.tails()
        );
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn non_loopback_ipv4() -> Option<Ipv4Addr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("192.0.2.1:9").ok()?;
    match socket.local_addr().ok()?.ip() {
        IpAddr::V4(ip) => (!ip.is_loopback()).then_some(ip),
        IpAddr::V6(_) => None,
    }
}

fn connect(addr: SocketAddr) -> io::Result<TcpStream> {
    let socket = Socket::new(Domain::IPV4, Type::STREAM, Some(Protocol::TCP))?;
    socket.bind(&SockAddr::from(SocketAddr::new(addr.ip(), 0)))?;
    socket.connect_timeout(&SockAddr::from(addr), IO_WAIT)?;
    let stream: TcpStream = socket.into();
    stream.set_read_timeout(Some(IO_WAIT))?;
    stream.set_write_timeout(Some(IO_WAIT))?;
    Ok(stream)
}

fn exchange(addr: SocketAddr, method: &str, path: &str, body: &[u8], api_key: Option<&str>) -> io::Result<Reply> {
    let mut stream = connect(addr)?;
    let auth = api_key.map_or_else(String::new, |key| format!("Authorization: Bearer {key}\r\n"));
    let content = if body.is_empty() {
        String::new()
    } else {
        format!("Content-Type: application/json\r\nContent-Length: {}\r\n", body.len())
    };
    let request = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nUser-Agent: control-loopback\r\n{auth}{content}Connection: close\r\n\r\n"
    );
    stream.write_all(request.as_bytes())?;
    stream.write_all(body)?;
    let mut data = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => data.extend_from_slice(&buffer[..n]),
            Err(err) if matches!(err.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => break,
            Err(err) => return Err(err),
        }
    }
    let split = data
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "the HTTP head is incomplete"))?;
    let head = String::from_utf8_lossy(&data[..split]);
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "the HTTP status is missing"))?;
    let body = String::from_utf8_lossy(&data[split + 4..]).into_owned();
    Ok(Reply { status, body })
}

fn post_vram(addr: SocketAddr, api_key: Option<&str>) -> Reply {
    exchange(addr, "POST", "/v1/vram", b"{\"reserve_mib\": null}", api_key)
        .unwrap_or_else(|why| panic!("the VRAM request answers: {why}"))
}

#[test]
fn loopback_control_post_is_served_without_a_key() {
    let boot = start_boot("loopback", None);
    wait_ready(&boot);
    let reply = post_vram(SocketAddr::from(([127, 0, 0, 1], boot.port)), None);
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(!reply.body.contains("only from this machine"), "{}", reply.body);
}

/// SKIPPED: no non-loopback IPv4 on this host; the 403 path is covered by control_peer.rs's unit tests
#[test]
fn non_loopback_control_posts_are_refused_and_gets_are_not() {
    let Some(ip) = non_loopback_ipv4() else {
        eprintln!(
            "SKIPPED: no non-loopback IPv4 on this host; the 403 path is covered by control_peer.rs's unit tests"
        );
        return;
    };
    let boot = start_boot("non-loopback", None);
    wait_ready(&boot);
    let addr = SocketAddr::new(IpAddr::V4(ip), boot.port);
    let vram = post_vram(addr, None);
    assert_eq!(vram.status, 403, "{}", vram.body);
    assert_eq!(vram.body, VRAM_REFUSAL);
    let load = exchange(addr, "POST", "/v1/load", b"{\"model\": \"fake\"}", None)
        .unwrap_or_else(|why| panic!("the load request answers: {why}"));
    assert_eq!(load.status, 403, "{}", load.body);
    assert_eq!(load.body, LOAD_REFUSAL);
    let status = exchange(addr, "GET", "/v1/status", &[], None)
        .unwrap_or_else(|why| panic!("the status request answers: {why}"));
    assert_eq!(status.status, 200, "{}", status.body);
}

/// SKIPPED: no non-loopback IPv4 on this host; the 403 path is covered by control_peer.rs's unit tests
#[test]
fn api_key_still_gates_non_loopback_control_posts() {
    let Some(ip) = non_loopback_ipv4() else {
        eprintln!(
            "SKIPPED: no non-loopback IPv4 on this host; the 403 path is covered by control_peer.rs's unit tests"
        );
        return;
    };
    let boot = start_boot("api-key", Some("K"));
    wait_ready(&boot);
    let addr = SocketAddr::new(IpAddr::V4(ip), boot.port);
    let allowed = post_vram(addr, Some("K"));
    assert_eq!(allowed.status, 200, "{}", allowed.body);
    let wrong = post_vram(addr, Some("wrong"));
    assert_eq!(wrong.status, 401, "{}", wrong.body);
    assert_eq!(wrong.body, WRONG_KEY);
}
