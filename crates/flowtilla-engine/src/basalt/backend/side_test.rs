use std::sync::Arc;
use std::time::Duration;

use tokio::sync::mpsc;
use tokio::task::JoinHandle;

use crate::backend::Generation;
use crate::basalt::argv::{BasaltOptions, Vision};
use crate::basalt::backend::lines::LinesInbox;
use crate::basalt::backend::session_task::{SessionHandle, SessionJob, SideCommand, SideKind};
use crate::outcome::EngineResult;

use super::life::BasaltBackend;
use super::state::RunState;

pub(super) struct Harness {
    pub(super) backend: Arc<BasaltBackend>,
    _inbox: LinesInbox,
    pub(super) jobs: mpsc::UnboundedReceiver<SessionJob>,
}

pub(super) fn harness(running: bool, name: &str) -> Harness {
    let options = BasaltOptions {
        grammar: false,
        more_samplers: false,
        gbnf_grammar: false,
        debug: false,
        vision: Vision::Off,
        cache_dir: std::env::temp_dir().join(name),
    };
    let (backend, inbox) = BasaltBackend::new("engine", std::env::temp_dir(), name, None, options);
    let (tx, jobs) = mpsc::unbounded_channel();
    let handle = SessionHandle::new(tx, 1, 1);
    let _ = backend.session.send(Some(handle));
    let state = if running {
        RunState::Running {
            pid: 42,
            pids: vec![42],
            generation: Generation(1),
        }
    } else {
        RunState::Down
    };
    let _ = backend.run.send(state);
    Harness {
        backend: Arc::new(backend),
        _inbox: inbox,
        jobs,
    }
}

pub(super) async fn next_side(
    jobs: &mut mpsc::UnboundedReceiver<SessionJob>,
    kind: SideKind,
    line: &str,
) -> SideCommand {
    while let Some(job) = jobs.recv().await {
        if let SessionJob::Side(command) = job {
            assert_eq!(command.kind, kind);
            assert_eq!(command.line, line);
            return command;
        }
    }
    panic!("the session channel ended before the side command")
}

pub(super) async fn finish<T>(call: JoinHandle<EngineResult<T>>) -> EngineResult<T> {
    match tokio::time::timeout(Duration::from_secs(2), call).await {
        Ok(Ok(result)) => result,
        Ok(Err(error)) => panic!("the side call task failed: {error}"),
        Err(error) => panic!("the side call did not finish: {error}"),
    }
}

pub(super) fn failed_message<T: std::fmt::Debug>(result: EngineResult<T>) -> String {
    match result {
        Err(crate::outcome::EngineError::Failed { message, .. }) => message,
        other => panic!("expected a refusal, got {other:?}"),
    }
}
