use std::time::Duration;

use crate::backend::CacheFigures;
use crate::basalt::wire::{cache_answer, Command};
use crate::outcome::{EngineError, EngineResult};

use super::life::BasaltBackend;
use super::session_task::{SideKind, SideOutcome, NOT_SENT};
use super::sleep::refusal;
use super::sleep_book::SuspendState;
use super::state::RunState;

impl BasaltBackend {
    pub(super) async fn clear_cache_engine(&self, timeout: Duration) -> EngineResult<CacheFigures> {
        if !matches!(self.state(), RunState::Running { .. }) {
            return Err(EngineError::Died {
                note: "the engine is not running".to_string(),
            });
        }
        // Only `Asleep` is refused, as Python sets `asleep` only once asleep
        // (`serve/service_load.py::ServiceLoad.clear_cache`).
        if self.suspend.state() == SuspendState::Asleep {
            return Err(refusal("the model is asleep: wake it first".to_string()));
        }
        let _cache_guard = self.cache_lock.lock().await;
        let Some(handle) = self.session.borrow().clone() else {
            return Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
        };
        let line = Command::CacheClear.to_parts().0;
        let Ok(answer) = handle.side(SideKind::Cache, line) else {
            return Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
        };
        let line = match tokio::time::timeout(timeout, answer).await {
            Err(_) => {
                return Err(EngineError::TimedOut {
                    op: "the engine did not answer the CACHE CLEAR command",
                    after_s: timeout.as_secs(),
                });
            }
            Ok(Err(_)) => {
                return Err(EngineError::Died {
                    note: "the engine ended".to_string(),
                });
            }
            Ok(Ok(SideOutcome::Dead(note))) => return Err(EngineError::Died { note }),
            Ok(Ok(SideOutcome::Cache(line))) => line,
        };
        match cache_answer(&line) {
            Ok(fields) => Ok(CacheFigures { fields }),
            Err(reason) => Err(refusal(reason.to_string())),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio::sync::mpsc;
    use tokio::task::JoinHandle;

    use crate::backend::Generation;
    use crate::basalt::argv::{BasaltOptions, Vision};
    use crate::basalt::backend::lines::LinesInbox;
    use crate::basalt::backend::session_task::{SessionHandle, SessionJob, SideCommand};
    use crate::basalt::wire::CacheValue;

    use super::*;

    const TIMEOUT_TEXT: &str = "the engine did not answer the CACHE CLEAR command";

    struct Harness {
        backend: Arc<BasaltBackend>,
        _inbox: LinesInbox,
        jobs: mpsc::UnboundedReceiver<SessionJob>,
    }

    fn harness(running: bool) -> Harness {
        let options = BasaltOptions {
            grammar: false,
            more_samplers: false,
            gbnf_grammar: false,
            debug: false,
            vision: Vision::Off,
            cache_dir: std::env::temp_dir().join("cache-clear-test"),
        };
        let (backend, inbox) = BasaltBackend::new("engine", std::env::temp_dir(), "cache-clear-test", None, options);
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

    async fn next_side(jobs: &mut mpsc::UnboundedReceiver<SessionJob>) -> SideCommand {
        while let Some(job) = jobs.recv().await {
            if let SessionJob::Side(command) = job {
                assert_eq!(command.kind, SideKind::Cache);
                assert_eq!(command.line, "CACHE CLEAR");
                return command;
            }
        }
        panic!("the session channel ended before CACHE CLEAR")
    }

    fn spawn_clear(backend: &Arc<BasaltBackend>, timeout: Duration) -> JoinHandle<EngineResult<CacheFigures>> {
        let backend = Arc::clone(backend);
        tokio::spawn(async move { backend.clear_cache_engine(timeout).await })
    }

    async fn finish(call: JoinHandle<EngineResult<CacheFigures>>) -> EngineResult<CacheFigures> {
        match tokio::time::timeout(Duration::from_secs(2), call).await {
            Ok(Ok(result)) => result,
            Ok(Err(error)) => panic!("the cache call task failed: {error}"),
            Err(error) => panic!("the cache call did not finish: {error}"),
        }
    }

    async fn answered(harness: &mut Harness, line: &str) -> EngineResult<CacheFigures> {
        let call = spawn_clear(&harness.backend, Duration::from_secs(1));
        let command = next_side(&mut harness.jobs).await;
        let _ = command.reply.send(SideOutcome::Cache(line.to_string()));
        finish(call).await
    }

    fn failed_message(result: EngineResult<CacheFigures>) -> String {
        match result {
            Err(EngineError::Failed { message, .. }) => message,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    fn figures(conversations: u64) -> CacheFigures {
        CacheFigures {
            fields: vec![("conversations".to_string(), CacheValue::Int(conversations))],
        }
    }

    #[tokio::test]
    async fn cache_clear_returns_all_figures() {
        let mut harness = harness(true);
        let result = answered(
            &mut harness,
            "CACHE conversations=3 ram_mib=120 disk_conversations=2 disk_mib=900",
        )
        .await;
        assert_eq!(
            result,
            Ok(CacheFigures {
                fields: vec![
                    ("conversations".to_string(), CacheValue::Int(3)),
                    ("ram_mib".to_string(), CacheValue::Int(120)),
                    ("disk_conversations".to_string(), CacheValue::Int(2)),
                    ("disk_mib".to_string(), CacheValue::Int(900)),
                ],
            })
        );
    }

    #[tokio::test]
    async fn cache_clear_refusals_use_engine_and_default_text() {
        let mut harness = harness(true);
        let result = answered(&mut harness, "CACHE ERR the cache is off").await;
        assert_eq!(failed_message(result), "the cache is off");
        let result = answered(&mut harness, "CACHE ERR").await;
        assert_eq!(failed_message(result), "the engine refused to clear the cache");
    }

    #[tokio::test]
    async fn cache_clear_timeout_keeps_running() {
        let mut harness = harness(true);
        let first = spawn_clear(&harness.backend, Duration::from_millis(20));
        let _first_command = next_side(&mut harness.jobs).await;
        let result = finish(first).await;
        let error = match result {
            Err(error) => error,
            other => panic!("expected a timeout, got {other:?}"),
        };
        let EngineError::TimedOut { op, .. } = &error else {
            panic!("expected TimedOut, got {error:?}");
        };
        assert_eq!(*op, TIMEOUT_TEXT);
        assert!(error.to_string().contains(TIMEOUT_TEXT));
        assert!(matches!(harness.backend.state(), RunState::Running { .. }));
        let result = answered(&mut harness, "CACHE conversations=4").await;
        assert_eq!(result, Ok(figures(4)));
    }

    #[tokio::test]
    async fn cache_clear_end_and_dead_outcome_are_died() {
        let mut harness = harness(true);
        let call = spawn_clear(&harness.backend, Duration::from_secs(1));
        let command = next_side(&mut harness.jobs).await;
        drop(command);
        assert_eq!(
            finish(call).await,
            Err(EngineError::Died {
                note: "the engine ended".to_string(),
            })
        );
        let call = spawn_clear(&harness.backend, Duration::from_secs(1));
        let command = next_side(&mut harness.jobs).await;
        let _ = command.reply.send(SideOutcome::Dead("the engine ended".to_string()));
        assert_eq!(
            finish(call).await,
            Err(EngineError::Died {
                note: "the engine ended".to_string(),
            })
        );
    }

    #[tokio::test]
    async fn cache_clear_not_running_does_not_touch_the_session() {
        let mut harness = harness(false);
        let result = harness.backend.clear_cache_engine(Duration::from_secs(1)).await;
        assert_eq!(
            result,
            Err(EngineError::Died {
                note: "the engine is not running".to_string(),
            })
        );
        assert!(matches!(harness.jobs.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
    }

    #[tokio::test]
    async fn cache_clear_reports_not_sent_when_the_session_job_receiver_is_gone() {
        let harness = harness(true);
        drop(harness.jobs);
        let result = harness.backend.clear_cache_engine(Duration::from_secs(1)).await;
        assert_eq!(
            result,
            Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            })
        );
    }

    #[tokio::test]
    async fn cache_clear_refuses_an_asleep_engine_without_sending_a_job() {
        let mut harness = harness(true);
        harness.backend.suspend.publish(SuspendState::Asleep);
        let result = harness.backend.clear_cache_engine(Duration::from_secs(1)).await;
        assert_eq!(failed_message(result), "the model is asleep: wake it first");
        assert!(matches!(harness.jobs.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
    }

    #[tokio::test]
    async fn cache_clear_calls_are_serialized_by_the_lock() {
        let mut harness = harness(true);
        let first = spawn_clear(&harness.backend, Duration::from_secs(1));
        let first_command = next_side(&mut harness.jobs).await;
        let second = spawn_clear(&harness.backend, Duration::from_secs(1));
        let early = tokio::time::timeout(Duration::from_millis(200), harness.jobs.recv()).await;
        assert!(
            early.is_err(),
            "the second CACHE CLEAR was sent before the first answered"
        );
        let _ = first_command
            .reply
            .send(SideOutcome::Cache("CACHE conversations=1".to_string()));
        assert_eq!(finish(first).await, Ok(figures(1)));
        let second_command = next_side(&mut harness.jobs).await;
        let _ = second_command
            .reply
            .send(SideOutcome::Cache("CACHE conversations=2".to_string()));
        assert_eq!(finish(second).await, Ok(figures(2)));
    }
}
