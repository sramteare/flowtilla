//! The connection behind one request: the peer address plus a duplicate of
//! the accepted socket, so a route can bound a stalled write on that socket.
//!
//! Python: `serve/util/ui_state.py::stream_state` and
//! `serve/api/logs.py::stream_logs` set `handler.connection.settimeout(5)`
//! before their loops, so a write blocked 5 s raises, the handler ends and
//! the socket closes (`close_connection`). Python sets no global socket
//! timeout: generation streams (`/v1/...`) have none, and must stay without
//! one here. On Linux the same bound is armed with `TCP_USER_TIMEOUT` on
//! the stream's own socket, which bounds how long sent data stays
//! unacknowledged (zero-window probes included), not how long a write
//! blocks; on expiry the kernel aborts the connection, and the peer sees a
//! reset only when it next sends. That deviates from Python's
//! `settimeout(5)`, which fires only when a send blocks on a full buffer: a
//! network outage of more than 5 s ends a UI stream here, which Python
//! would survive if its frames still fit the send buffer; the page's
//! `EventSource` reconnects. On other targets there is no such option to arm.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::connect_info::Connected;
use axum::serve::IncomingStream;
use tokio::net::TcpListener;

/// One accepted connection: the peer, and a duplicate of the socket it
/// arrived on (`None` where no socket could be duplicated - in-process
/// requests and a failed `try_clone` - which arms nothing).
#[derive(Clone)]
pub struct ConnInfo {
    /// The peer address the connection came from.
    pub peer: SocketAddr,
    sock: Option<Arc<socket2::Socket>>,
}

impl ConnInfo {
    /// A `ConnInfo` with no socket: for tests and fallbacks that insert a
    /// peer by hand (the served listener builds one with a socket instead).
    #[must_use]
    pub fn from_peer(peer: SocketAddr) -> Self {
        Self { peer, sock: None }
    }

    /// Arm `bound` as this socket's `TCP_USER_TIMEOUT` on Linux, so a
    /// client that stops reading is disconnected once sent data has stayed
    /// unacknowledged for that long (zero-window probes included) - the
    /// Rust form of the 5 s `handler.connection.settimeout(5)` in
    /// `serve/util/ui_state.py::stream_state` and
    /// `serve/api/logs.py::stream_logs` before their loops. The bound is
    /// on unacknowledged data, not on how long a write blocks; on expiry
    /// the kernel aborts the connection, and the peer sees a reset only
    /// when it next sends. A no-op on other targets (socket2 has no
    /// `TCP_USER_TIMEOUT` there); errors are logged, never returned, so a
    /// socket that cannot take the bound still serves the stream.
    pub fn set_stream_timeout(&self, bound: Duration) {
        #[cfg(target_os = "linux")]
        {
            let Some(sock) = &self.sock else {
                return;
            };
            if let Err(err) = sock.set_tcp_user_timeout(Some(bound)) {
                tracing::warn!(peer = %self.peer, "cannot arm the stream socket timeout ({err})");
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = (&self.sock, bound);
        }
    }

    /// The socket's current `TCP_USER_TIMEOUT`, for tests that pin which
    /// streams were armed: `Some(bound)` once [`ConnInfo::set_stream_timeout`]
    /// ran on Linux, `None` for an unarmed socket, no socket, or a read
    /// error. Always `None` on other targets.
    #[must_use]
    #[cfg(target_os = "linux")]
    pub fn tcp_user_timeout(&self) -> Option<Duration> {
        self.sock.as_ref()?.tcp_user_timeout().ok().flatten()
    }

    /// The non-Linux form of [`ConnInfo::tcp_user_timeout`]: no such option
    /// exists, so nothing can be armed or read back.
    #[must_use]
    #[cfg(not(target_os = "linux"))]
    pub fn tcp_user_timeout(&self) -> Option<Duration> {
        None
    }
}

impl Connected<IncomingStream<'_, TcpListener>> for ConnInfo {
    fn connect_info(stream: IncomingStream<'_, TcpListener>) -> Self {
        let peer = *stream.remote_addr();
        let sock = match socket2::SockRef::from(stream.io()).try_clone() {
            Ok(sock) => Some(Arc::new(sock)),
            Err(err) => {
                tracing::warn!(peer = %peer, "cannot duplicate the accepted socket for the stream timeout ({err})");
                None
            }
        };
        Self { peer, sock }
    }
}
