//! The live-request registry: the requests being answered, by id and by
//! session, so a client can steer one while it runs - `POST /v1/answer_now`
//! (Python `serve/live.py`, the `LiveRequests` the handler opens a request
//! with before the service runs and closes in the request's `finally`).
//!
//! One registry per server (`ServerConfig::live_requests`): every generating
//! route opens an entry BEFORE its join, and the `LiveHandle` it holds closes
//! the entry on drop, so a refused join, a failed grant and a normal end all
//! close it exactly once. The entry carries the same
//! [`AnswerNow`](flowtilla_engine::generate::AnswerNow) the request's
//! `GenRequest` carries: an accepted `answer_now` sets that flag, and the
//! Basalt sink polls it (P4.10 step A) - the registry never calls an engine.
//!
//! Python: `serve/live.py` - `LiveRequests` (`open`/`close`/`_find`/
//! `answer_now`), `LiveRequest` (the id, session, state, thinking and the
//! `answer_now` event), `AnswerNowRefused` (the HTTP status, a stable code,
//! the sentence and the request's state) and the `FINISHED_KEPT` bound of
//! the finished ring.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, MutexGuard};

use flowtilla_engine::generate::AnswerNow;

/// How many finished ids are kept, so a late call hears "finished" rather than
/// "unknown" (Python `FINISHED_KEPT`, `serve/live.py` 6).
const FINISHED_KEPT: usize = 1024;

/// The client's `x-client-request-id` (`serve/handler.py` 200-201): the first
/// header line by that name, trimmed, at most 256 characters, `None` when
/// blank or absent. An `answer_now` names a running request by it beside the
/// answer's id, and the live registry keeps it beside the request's id.
#[must_use]
pub fn client_request_id(headers: &[(String, String)]) -> Option<String> {
    let raw = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("x-client-request-id"))
        .map_or("", |(_, value)| value.as_str());
    let trimmed: String = raw.trim().chars().take(256).collect();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed)
    }
}

/// What a request is doing (Python `STATES`, `serve/live.py` 10): "queued"
/// waiting for its turn, "prompt" the engine reads the prompt, "thinking"
/// and "answering" writing its reply, in or after the thinking, "finished"
/// ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveState {
    /// Waiting for its turn.
    Queued,
    /// The engine is reading the prompt.
    Prompt,
    /// Writing its reply's thinking.
    Thinking,
    /// Writing its reply's answer.
    Answering,
    /// Ended.
    Finished,
}

impl LiveState {
    /// The word the Python's answer and refusal carry (`serve/live.py` 9-10).
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Prompt => "prompt",
            Self::Thinking => "thinking",
            Self::Answering => "answering",
            Self::Finished => "finished",
        }
    }

    /// Whether the request can still take an answer-now: Python's
    /// `state not in ("queued", "prompt", "thinking")` refusal
    /// (`serve/live.py` 92-94).
    #[must_use]
    pub fn steerable(self) -> bool {
        matches!(self, Self::Queued | Self::Prompt | Self::Thinking)
    }
}

/// One request's live entry.
struct LiveEntry {
    /// The answer's id the request answers under (Python `LiveRequest.id`).
    request_id: String,
    /// The client's own id (`x-client-request-id`), an answer-now's other
    /// name for the request (Python `LiveRequest.client_id`).
    client_id: Option<String>,
    /// The request's `/api/monitor` row id when telemetry records it: a
    /// Flowtilla addition, so the web page's Answer now can name a request it
    /// read there (the monitor draws its own ids, never the response id).
    monitor_id: Option<String>,
    /// The conversation the request belongs to, the raw session string
    /// (Python `LiveRequest.session`).
    session: Option<String>,
    /// What the request is doing.
    state: LiveState,
    /// Whether the request runs with thinking: `Some(false)` refuses an
    /// answer-now outright (Python `req.thinking is False`, `serve/live.py`
    /// 90-91); `None` (a raw completions request) is never refused as
    /// thinking-off.
    thinking: Option<bool>,
    /// The flag the answer-now sets, the same one the request's
    /// `GenRequest.answer_now` carries.
    answer_now: AnswerNow,
}

/// An entry's never-reused id, drawn from the registry's counter (the ids the
/// routes name turns by are the router's; this is the registry's own).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LiveId(pub u64);

/// The answer an accepted `answer_now` gives: the request's id and the state
/// it was in when the call landed (Python's return, `serve/live.py` 95-96).
#[derive(Debug, Clone)]
pub struct AnswerNowOk {
    /// The request's id, as the reply names it (Python's `req.id`, which is
    /// the lookup's value even when the call named it by its client id).
    pub request_id: String,
    /// The state the request was in when the call landed.
    pub state: LiveState,
}

/// An answer-now call that cannot apply: the HTTP status, a stable code, the
/// sentence and the request's state (Python `AnswerNowRefused`,
/// `serve/live.py` 17-30).
#[derive(Debug, Clone)]
pub struct AnswerNowRefused {
    /// The status the route answers with (400, 404 or 409).
    pub status: u16,
    /// The stable code the error body carries.
    pub code: &'static str,
    /// The sentence.
    pub message: String,
    /// The request's state, when the refusal names one.
    pub state: Option<LiveState>,
}

impl AnswerNowRefused {
    /// The error body's `type`: `not_found_error` for a 404, else
    /// `invalid_request_error` (Python `AnswerNowRefused.body`,
    /// `serve/live.py` 27-28).
    #[must_use]
    pub fn error_type(&self) -> &'static str {
        if self.status == 404 {
            "not_found_error"
        } else {
            "invalid_request_error"
        }
    }
}

/// The registry's books, under one lock (Python's one `threading.Lock`,
/// `serve/live.py` 33).
#[derive(Default)]
struct Inner {
    /// Every running request, in the order they were opened (`LiveId` grows,
    /// so the map's order is the opening order - the order Python's
    /// `self.live` dict keeps and `reversed(self.live.values())` reads
    /// backwards).
    live: BTreeMap<LiveId, LiveEntry>,
    /// The ids of the last finished requests, oldest first: each finished
    /// request's id AND client id map to its request id, the newest last
    /// (the order Python's `self.finished` `OrderedDict` keeps with
    /// `move_to_end`).
    finished: VecDeque<(String, String)>,
}

/// Every running request across the served models, and the ids of the last
/// ones that finished (Python `LiveRequests`, `serve/live.py` 32-41).
#[derive(Default)]
#[allow(clippy::disallowed_types)] // tools/lint-allows.toml: server state shared across handler tasks, not router state; the lock is never held across an await
pub struct LiveRegistry {
    inner: std::sync::Mutex<Inner>,
    next: AtomicU64,
}

impl LiveRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        // A poisoned book is a book another task died holding: the entries
        // in it are still the server's, so the poison is stepped over.
        match self.inner.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Register a request under its id (and the client's
    /// `x-client-request-id`) for answer-now (Python `LiveRequests.open`,
    /// `serve/live.py` 43-47). The entry opens in the `Queued` state; the
    /// grant moves it to `Prompt`.
    pub fn open(
        &self,
        request_id: String,
        session: Option<String>,
        client_id: Option<String>,
        thinking: Option<bool>,
        answer_now: AnswerNow,
    ) -> LiveId {
        let id = LiveId(self.next.fetch_add(1, Ordering::Relaxed));
        let mut inner = self.lock();
        inner.live.insert(
            id,
            LiveEntry {
                request_id,
                client_id,
                monitor_id: None,
                session,
                state: LiveState::Queued,
                thinking,
                answer_now,
            },
        );
        id
    }

    /// Record the request's `/api/monitor` row id, so answer-now finds it by
    /// that id too.
    pub fn set_monitor_id(&self, id: LiveId, monitor_id: String) {
        let mut inner = self.lock();
        if let Some(entry) = inner.live.get_mut(&id) {
            entry.monitor_id = Some(monitor_id);
        }
    }

    /// The turn is granted: record whether the request runs with thinking.
    /// Stays `None` while queued (Python sets `live.thinking` in
    /// `Service.run`, after the grant), so a thinking-off request queued
    /// behind another still takes an answer-now.
    pub fn set_thinking(&self, id: LiveId, thinking: Option<bool>) {
        let mut inner = self.lock();
        if let Some(entry) = inner.live.get_mut(&id) {
            entry.thinking = thinking;
        }
    }

    /// The turn is granted: the request moves to `Prompt` (the engine is
    /// reading its prompt). A request that already moved past queued keeps
    /// its state.
    pub fn prompt(&self, id: LiveId) {
        let mut inner = self.lock();
        if let Some(entry) = inner.live.get_mut(&id) {
            if entry.state == LiveState::Queued {
                entry.state = LiveState::Prompt;
            }
        }
    }

    /// A delta landed: reasoning text makes the request `Thinking` (from
    /// queued or prompt), content text or a tool call makes it `Answering`
    /// (from queued, prompt or thinking) - Python's state, set by
    /// `Service.run`'s token loop (`serve/service.py` 1834-1847). The
    /// state never moves backwards.
    pub fn note_delta(&self, id: LiveId, reasoning: bool) {
        let mut inner = self.lock();
        let Some(entry) = inner.live.get_mut(&id) else { return };
        if reasoning {
            if matches!(entry.state, LiveState::Queued | LiveState::Prompt) {
                entry.state = LiveState::Thinking;
            }
        } else if matches!(entry.state, LiveState::Queued | LiveState::Prompt | LiveState::Thinking) {
            entry.state = LiveState::Answering;
        }
    }

    /// The request ended: it leaves the live books and its id and client id
    /// join the finished ring (Python `LiveRequests.close`,
    /// `serve/live.py` 49-60). Closing twice is a no-op.
    pub fn close(&self, id: LiveId) {
        let mut inner = self.lock();
        let Some(entry) = inner.live.remove(&id) else { return };
        for key in [
            Some(entry.request_id.clone()),
            entry.client_id.clone(),
            entry.monitor_id.clone(),
        ] {
            let Some(key) = key else { continue };
            inner.finished.retain(|(known, _)| *known != key);
            inner.finished.push_back((key, entry.request_id.clone()));
        }
        while inner.finished.len() > FINISHED_KEPT {
            inner.finished.pop_front();
        }
    }

    /// The granted requests generating now: `Prompt`, `Thinking` and
    /// `Answering`, but not `Queued` or `Finished`.
    ///
    /// Python's `serve/service_finish.py::_start_request` adds a request when
    /// it is granted and `serve/monitor.py::Monitor.snapshot` reports
    /// `len(svc.live_reqs)`; Flowtilla's Basalt engines always run batched, so
    /// every granted request is counted (a non-batched Python service would
    /// report 0).
    #[must_use]
    pub fn running(&self) -> usize {
        let inner = self.lock();
        inner
            .live
            .values()
            .map(|entry| match entry.state {
                LiveState::Queued | LiveState::Finished => 0,
                LiveState::Prompt | LiveState::Thinking | LiveState::Answering => 1,
            })
            .sum()
    }

    /// The answer-now call (Python `LiveRequests.answer_now`,
    /// `serve/live.py` 83-96): name the request by its id or its session,
    /// and it takes the soft stop if it can. The flag is set exactly when
    /// the call is answered; a refusal sets nothing.
    pub fn answer_now(&self, request_id: Option<&str>, session: Option<&str>) -> Result<AnswerNowOk, AnswerNowRefused> {
        let named = request_id.is_some_and(|id| !id.is_empty()) || session.is_some_and(|id| !id.is_empty());
        if !named {
            return Err(AnswerNowRefused {
                status: 400,
                code: "no_target",
                message: "name the request: request_id, or session_id (or a session header)".to_string(),
                state: None,
            });
        }
        let inner = self.lock();
        if let Some(id) = request_id.filter(|id| !id.is_empty()) {
            if Self::ambiguous(&inner, id) {
                return Err(AnswerNowRefused {
                    status: 409,
                    code: "ambiguous_request",
                    message: format!("{id} names more than one running request; name it by its response id"),
                    state: None,
                });
            }
        }
        let Some(entry) = Self::find(&inner, request_id, session) else {
            return Err(Self::find_refusal(&inner, request_id, session));
        };
        let state = entry.state;
        // Python's order: thinking-off first, then the state.
        if entry.thinking == Some(false) {
            return Err(AnswerNowRefused {
                status: 409,
                code: "not_thinking",
                message: format!("request {} runs with thinking off", entry.request_id),
                state: Some(state),
            });
        }
        if !state.steerable() {
            return Err(AnswerNowRefused {
                status: 409,
                code: "not_thinking",
                message: format!("request {} is already {}", entry.request_id, state.as_str()),
                state: Some(state),
            });
        }
        entry.answer_now.set();
        Ok(AnswerNowOk {
            request_id: entry.request_id.clone(),
            state,
        })
    }

    /// The live request named by its id (the server's or the client's) or
    /// its session (Python `LiveRequests._find`, `serve/live.py` 62-81),
    /// or `None` when no live request names it.
    fn find<'a>(inner: &'a Inner, request_id: Option<&str>, session: Option<&str>) -> Option<&'a LiveEntry> {
        if let Some(request_id) = request_id.filter(|id| !id.is_empty()) {
            // The live request under its id, else the newest live request
            // whose client id it is.
            return inner
                .live
                .values()
                .find(|entry| entry.request_id == request_id)
                .or_else(|| {
                    inner
                        .live
                        .values()
                        .rev()
                        .find(|entry| entry.client_id.as_deref() == Some(request_id))
                })
                .or_else(|| {
                    inner
                        .live
                        .values()
                        .rev()
                        .find(|entry| entry.monitor_id.as_deref() == Some(request_id))
                });
        }
        // The session's newest live request.
        let session = session.filter(|id| !id.is_empty());
        inner
            .live
            .values()
            .rev()
            .find(|entry| entry.session.as_deref() == session)
    }

    /// True where `request_id` names a live request by its `/api/monitor` id
    /// and more than one live request answers to it by any key (its response
    /// id, client id or monitor id): answer-now then refuses rather than
    /// guess. A lookup no monitor id matches is never ambiguous here (Python's
    /// rule: the response id, else the newest client-id match).
    fn ambiguous(inner: &Inner, request_id: &str) -> bool {
        let by_monitor = inner
            .live
            .values()
            .any(|entry| entry.monitor_id.as_deref() == Some(request_id));
        if !by_monitor {
            return false;
        }
        inner
            .live
            .values()
            .filter(|entry| {
                entry.request_id == request_id
                    || entry.client_id.as_deref() == Some(request_id)
                    || entry.monitor_id.as_deref() == Some(request_id)
            })
            .count()
            > 1
    }

    /// The refusal for a lookup no live request answers (Python's `_find`
    /// raises): a finished key hears "finished", an unknown id or session
    /// hears 404.
    fn find_refusal(inner: &Inner, request_id: Option<&str>, session: Option<&str>) -> AnswerNowRefused {
        if let Some(request_id) = request_id.filter(|id| !id.is_empty()) {
            if let Some((_, served)) = inner.finished.iter().rev().find(|(key, _)| key == request_id) {
                return AnswerNowRefused {
                    status: 409,
                    code: "not_thinking",
                    message: format!("request {served} has finished"),
                    state: Some(LiveState::Finished),
                };
            }
            return AnswerNowRefused {
                status: 404,
                code: "unknown_request",
                message: format!("no running or recent request {request_id}"),
                state: None,
            };
        }
        AnswerNowRefused {
            status: 404,
            code: "unknown_session",
            message: format!("no running request in session {}", session.unwrap_or_default()),
            state: None,
        }
    }
}

/// The RAII handle of one opened entry: dropping it closes the entry
/// (Python's request `finally`, `serve/handler.py` 893-894). The generating
/// routes hold it from before the join and move it into the `TurnGuard`
/// once granted, so every exit - refused join, failed grant, client gone,
/// normal end - closes the entry exactly once.
pub struct LiveHandle {
    registry: Arc<LiveRegistry>,
    id: LiveId,
    /// Whether deltas move the entry's state: the chat, messages and
    /// responses routes track thinking/answering; completions stays
    /// `prompt` (Python `service_raw.py`).
    track: bool,
}

impl LiveHandle {
    /// Take ownership of an opened entry.
    #[must_use]
    pub fn new(registry: Arc<LiveRegistry>, id: LiveId, track: bool) -> Self {
        Self { registry, id, track }
    }

    /// The turn is granted: the entry moves to `prompt`.
    pub fn prompt(&self) {
        self.registry.prompt(self.id);
    }

    /// The turn is granted: record whether the request runs with thinking.
    pub fn set_thinking(&self, thinking: Option<bool>) {
        self.registry.set_thinking(self.id, thinking);
    }

    /// A delta landed: reasoning text -> `thinking`, content or a tool
    /// call -> `answering` (a no-op for a completions request).
    pub fn note_delta(&self, reasoning: bool) {
        if self.track {
            self.registry.note_delta(self.id, reasoning);
        }
    }
}

impl Drop for LiveHandle {
    fn drop(&mut self) {
        self.registry.close(self.id);
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    fn flag() -> AnswerNow {
        AnswerNow::new()
    }

    fn open(
        reg: &LiveRegistry,
        id: &str,
        session: Option<&str>,
        client: Option<&str>,
        thinking: Option<bool>,
    ) -> LiveId {
        reg.open(
            id.to_string(),
            session.map(str::to_string),
            client.map(str::to_string),
            thinking,
            flag(),
        )
    }

    #[test]
    fn an_opened_request_takes_an_answer_now_by_id_and_by_session() {
        let registry = LiveRegistry::new();
        let id = open(&registry, "chatcmpl-1", Some("sess"), None, Some(true));
        assert_eq!(
            registry.answer_now(Some("chatcmpl-1"), None).expect("queued").state,
            LiveState::Queued
        );
        registry.prompt(id);
        let ok = registry.answer_now(Some("chatcmpl-1"), None).expect("the id names it");
        assert_eq!(ok.request_id, "chatcmpl-1");
        assert_eq!(ok.state, LiveState::Prompt);
        let ok = registry.answer_now(None, Some("sess")).expect("the session names it");
        assert_eq!(ok.request_id, "chatcmpl-1");
    }

    #[test]
    fn a_client_id_names_the_request_and_the_reply_names_its_own_id() {
        let registry = LiveRegistry::new();
        let _id = open(&registry, "chatcmpl-1", None, Some("client-9"), Some(true));
        let ok = registry
            .answer_now(Some("client-9"), None)
            .expect("the client id names it");
        assert_eq!(ok.request_id, "chatcmpl-1");
    }

    #[test]
    fn answer_now_finds_a_request_by_its_monitor_id() {
        let registry = LiveRegistry::new();
        let id = open(&registry, "chatcmpl-1", None, None, Some(true));
        registry.set_monitor_id(id, "00000000002a".into());
        registry.prompt(id);
        registry
            .answer_now(Some("00000000002a"), None)
            .expect("the monitor id names it");
        registry.close(id);
        let err = registry.answer_now(Some("00000000002a"), None).expect_err("finished");
        assert_eq!((err.status, err.code), (409, "not_thinking"));
        assert_eq!(err.state, Some(LiveState::Finished));
    }

    #[test]
    fn answer_now_refuses_an_id_two_running_requests_answer_to() {
        let registry = LiveRegistry::new();
        let a = open(&registry, "chatcmpl-a", None, Some("00000000002a"), Some(true));
        let b = open(&registry, "chatcmpl-b", None, None, Some(true));
        registry.set_monitor_id(b, "00000000002a".into());
        registry.prompt(a);
        registry.prompt(b);
        let err = registry
            .answer_now(Some("00000000002a"), None)
            .expect_err("an ambiguous id is refused");
        assert_eq!((err.status, err.code), (409, "ambiguous_request"));
    }

    #[test]
    fn two_client_id_matches_keep_the_newest_as_python_does() {
        let registry = LiveRegistry::new();
        let first = open(&registry, "chatcmpl-1", None, Some("same"), Some(true));
        let second = open(&registry, "chatcmpl-2", None, Some("same"), Some(true));
        registry.prompt(first);
        registry.prompt(second);
        let answer = registry
            .answer_now(Some("same"), None)
            .expect("the newest client-id match answers");
        assert_eq!(answer.request_id, "chatcmpl-2");
    }

    #[test]
    fn a_request_id_beats_a_session_and_an_empty_id_falls_to_the_session() {
        let registry = LiveRegistry::new();
        let _first = open(&registry, "chatcmpl-1", Some("sess"), None, Some(true));
        let _second = open(&registry, "chatcmpl-2", Some("sess"), None, Some(true));
        // The id names its own request even though the session's newest is
        // the second one.
        assert_eq!(
            registry
                .answer_now(Some("chatcmpl-1"), Some("sess"))
                .expect("by id")
                .request_id,
            "chatcmpl-1"
        );
        // The session alone names the newest.
        assert_eq!(
            registry.answer_now(None, Some("sess")).expect("by session").request_id,
            "chatcmpl-2"
        );
        // An empty id is absent (Python truthiness): the session names it.
        assert_eq!(
            registry
                .answer_now(Some(""), Some("sess"))
                .expect("empty id")
                .request_id,
            "chatcmpl-2"
        );
    }

    #[test]
    fn an_unknown_request_and_an_unknown_session_are_404s() {
        let registry = LiveRegistry::new();
        let err = registry.answer_now(Some("nope"), None).expect_err("unknown");
        assert_eq!((err.status, err.code, err.state), (404, "unknown_request", None));
        assert_eq!(err.message, "no running or recent request nope");
        assert_eq!(err.error_type(), "not_found_error");
        let err = registry.answer_now(None, Some("nope")).expect_err("unknown");
        assert_eq!((err.status, err.code, err.state), (404, "unknown_session", None));
        assert_eq!(err.message, "no running request in session nope");
    }

    #[test]
    fn no_target_is_a_400() {
        let registry = LiveRegistry::new();
        for (rid, sess) in [(None, None), (Some(""), None), (None, Some("")), (Some(""), Some(""))] {
            let err = registry.answer_now(rid, sess).expect_err("no target");
            assert_eq!((err.status, err.code), (400, "no_target"), "{rid:?} {sess:?}");
            assert_eq!(
                err.message,
                "name the request: request_id, or session_id (or a session header)"
            );
            assert_eq!(err.error_type(), "invalid_request_error");
        }
    }

    #[test]
    fn a_finished_request_is_heard_as_finished_not_unknown_by_id_and_client_id() {
        let registry = LiveRegistry::new();
        let id = open(&registry, "chatcmpl-1", None, Some("client-9"), Some(true));
        registry.close(id);
        for key in ["chatcmpl-1", "client-9"] {
            let err = registry.answer_now(Some(key), None).expect_err("finished");
            assert_eq!((err.status, err.code), (409, "not_thinking"), "{key}");
            assert_eq!(err.message, "request chatcmpl-1 has finished", "{key}");
            assert_eq!(err.state, Some(LiveState::Finished), "{key}");
        }
        // A finished session is not a finished hit: sessions are live-only.
        let err = registry.answer_now(None, Some("sess")).expect_err("unknown session");
        assert_eq!(err.code, "unknown_session");
    }

    #[test]
    fn an_answering_request_refuses_the_soft_stop() {
        let registry = LiveRegistry::new();
        let id = open(&registry, "chatcmpl-1", None, None, Some(true));
        registry.prompt(id);
        registry.note_delta(id, false);
        let err = registry.answer_now(Some("chatcmpl-1"), None).expect_err("answering");
        assert_eq!((err.status, err.code), (409, "not_thinking"));
        assert_eq!(err.message, "request chatcmpl-1 is already answering");
        assert_eq!(err.state, Some(LiveState::Answering));
    }

    #[test]
    fn a_thinking_request_still_takes_the_soft_stop() {
        let registry = LiveRegistry::new();
        let id = open(&registry, "chatcmpl-1", None, None, Some(true));
        registry.prompt(id);
        registry.note_delta(id, true);
        let ok = registry.answer_now(Some("chatcmpl-1"), None).expect("thinking");
        assert_eq!(ok.state, LiveState::Thinking);
    }

    #[test]
    fn thinking_off_refuses_before_the_state_check() {
        let registry = LiveRegistry::new();
        let id = open(&registry, "chatcmpl-1", None, None, Some(false));
        registry.prompt(id);
        registry.note_delta(id, false); // answering: thinking-off still wins
        let err = registry.answer_now(Some("chatcmpl-1"), None).expect_err("thinking off");
        assert_eq!(err.message, "request chatcmpl-1 runs with thinking off");
        assert_eq!(err.state, Some(LiveState::Answering));
    }

    #[test]
    fn a_raw_request_with_no_thinking_figure_is_never_refused_as_thinking_off() {
        let registry = LiveRegistry::new();
        let id = open(&registry, "cmpl-1", None, None, None);
        registry.prompt(id);
        assert_eq!(
            registry.answer_now(Some("cmpl-1"), None).expect("raw").state,
            LiveState::Prompt
        );
    }

    #[test]
    fn states_never_move_backwards() {
        let registry = LiveRegistry::new();
        let id = open(&registry, "chatcmpl-1", None, None, Some(true));
        registry.note_delta(id, true);
        assert_eq!(
            registry.answer_now(Some("chatcmpl-1"), None).expect("thinking").state,
            LiveState::Thinking
        );
        registry.note_delta(id, false);
        assert_eq!(
            registry
                .answer_now(Some("chatcmpl-1"), None)
                .expect_err("answering")
                .state,
            Some(LiveState::Answering)
        );
        registry.note_delta(id, true);
        assert_eq!(
            registry
                .answer_now(Some("chatcmpl-1"), None)
                .expect_err("still answering")
                .state,
            Some(LiveState::Answering)
        );
        registry.prompt(id); // a late grant must not demote it
        assert_eq!(
            registry
                .answer_now(Some("chatcmpl-1"), None)
                .expect_err("still answering")
                .state,
            Some(LiveState::Answering)
        );
    }

    #[test]
    fn the_flag_is_set_exactly_on_a_200() {
        let registry = LiveRegistry::new();
        let shared = flag();
        let id = registry.open("chatcmpl-1".to_string(), None, None, Some(true), shared.clone());
        registry.prompt(id);
        registry.note_delta(id, false);
        assert!(!shared.is_set());
        let _ = registry
            .answer_now(Some("chatcmpl-1"), None)
            .expect_err("answering refuses");
        assert!(!shared.is_set(), "a refusal sets nothing");
        let _ = registry.answer_now(Some("nope"), None).expect_err("unknown refuses");
        assert!(!shared.is_set(), "a 404 sets nothing");
        registry.close(id);
        let _ = registry
            .answer_now(Some("chatcmpl-1"), None)
            .expect_err("finished refuses");
        assert!(!shared.is_set(), "a finished refusal sets nothing");
        // A fresh entry on the same flag shape sets on success.
        let shared2 = flag();
        let _id2 = registry.open("chatcmpl-2".to_string(), None, None, Some(true), shared2.clone());
        registry.answer_now(Some("chatcmpl-2"), None).expect("200");
        assert!(shared2.is_set());
    }

    #[test]
    fn the_finished_ring_trims_at_1024_oldest_first() {
        let registry = LiveRegistry::new();
        let mut ids = Vec::new();
        for n in 0..=FINISHED_KEPT {
            ids.push(open(&registry, &format!("req-{n}"), None, None, Some(true)));
        }
        for id in ids {
            registry.close(id);
        }
        // req-0 (the 1025th-oldest, i.e. dropped) is unknown again.
        let err = registry.answer_now(Some("req-0"), None).expect_err("trimmed");
        assert_eq!((err.status, err.code), (404, "unknown_request"));
        // The newest kept one still hears finished.
        let err = registry
            .answer_now(Some(&format!("req-{FINISHED_KEPT}")), None)
            .expect_err("kept");
        assert_eq!((err.status, err.code), (409, "not_thinking"));
        assert_eq!(err.state, Some(LiveState::Finished));
    }

    #[test]
    fn a_handle_closes_the_entry_on_drop_and_a_late_close_is_a_noop() {
        let registry = Arc::new(LiveRegistry::new());
        let id = registry.open("chatcmpl-1".to_string(), None, None, Some(true), flag());
        {
            let _handle = LiveHandle::new(Arc::clone(&registry), id, true);
            assert!(registry.answer_now(Some("chatcmpl-1"), None).is_ok());
        }
        let err = registry
            .answer_now(Some("chatcmpl-1"), None)
            .expect_err("closed on drop");
        assert_eq!(err.state, Some(LiveState::Finished));
        registry.close(id); // idempotent
        let err = registry
            .answer_now(Some("chatcmpl-1"), None)
            .expect_err("still finished");
        assert_eq!(err.state, Some(LiveState::Finished));
    }

    #[test]
    fn a_untracked_handle_stays_prompt_through_deltas() {
        let registry = Arc::new(LiveRegistry::new());
        let id = registry.open("cmpl-1".to_string(), None, None, None, flag());
        let handle = LiveHandle::new(Arc::clone(&registry), id, false);
        handle.prompt();
        handle.note_delta(true);
        handle.note_delta(false);
        assert_eq!(
            registry.answer_now(Some("cmpl-1"), None).expect("raw").state,
            LiveState::Prompt
        );
    }

    #[test]
    fn running_counts_only_requests_that_left_the_queue() {
        let registry = LiveRegistry::new();
        let first = open(&registry, "chatcmpl-1", None, None, Some(true));
        let _second = open(&registry, "chatcmpl-2", None, None, Some(true));
        assert_eq!(registry.running(), 0);
        registry.prompt(first);
        assert_eq!(registry.running(), 1);
        registry.note_delta(first, true);
        assert_eq!(registry.running(), 1);
        registry.note_delta(first, false);
        assert_eq!(registry.running(), 1);
        registry.close(first);
        assert_eq!(registry.running(), 0);
    }

    #[test]
    fn client_request_id_trims_caps_and_blanks() {
        assert_eq!(
            client_request_id(&[("x-client-request-id".to_string(), "  abc  ".to_string())]),
            Some("abc".to_string())
        );
        assert_eq!(
            client_request_id(&[("X-CLIENT-REQUEST-ID".to_string(), "   ".to_string())]),
            None
        );
        assert_eq!(client_request_id(&[]), None);
        let long = "x".repeat(300);
        assert_eq!(
            client_request_id(&[("x-client-request-id".to_string(), long)]),
            Some("x".repeat(256))
        );
        // The first line by that name wins.
        assert_eq!(
            client_request_id(&[
                ("x-client-request-id".to_string(), "first".to_string()),
                ("x-client-request-id".to_string(), "second".to_string()),
            ]),
            Some("first".to_string())
        );
    }
}
