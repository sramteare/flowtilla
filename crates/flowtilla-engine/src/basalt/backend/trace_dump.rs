use std::time::Duration;

use crate::backend::TraceDump;
use crate::basalt::wire::{Command, EngineLine};
use crate::outcome::{EngineError, EngineResult};

use super::life::BasaltBackend;
use super::session_task::{SideKind, SideOutcome, NOT_SENT};
use super::sleep::refusal;
use super::state::RunState;

const TRACE_REFUSAL: &str = "the engine refused the trace dump";
const TRACE_TIMEOUT: &str = "the engine did not answer the TRACE command";

impl BasaltBackend {
    pub(super) async fn trace_engine(&self, timeout: Duration) -> EngineResult<TraceDump> {
        if !matches!(self.state(), RunState::Running { .. }) {
            return Err(EngineError::Died {
                note: "the engine is not running".to_string(),
            });
        }
        let _trace_guard = self.trace_lock.lock().await;
        let Some(handle) = self.session.borrow().clone() else {
            return Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
        };
        let line = Command::Trace.to_parts().0;
        let Ok(answer) = handle.side(SideKind::Trace, line) else {
            return Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
        };
        let line = match tokio::time::timeout(timeout, answer).await {
            Err(_) => {
                return Err(EngineError::TimedOut {
                    op: TRACE_TIMEOUT,
                    after_s: timeout.as_secs(),
                });
            }
            Ok(Err(_) | Ok(SideOutcome::Cache(_))) => {
                return Err(EngineError::Died {
                    note: "the engine ended".to_string(),
                });
            }
            Ok(Ok(SideOutcome::Dead(note))) => return Err(EngineError::Died { note }),
            Ok(Ok(SideOutcome::Trace(line))) => line,
        };
        let parsed = EngineLine::parse(&line);
        if let EngineLine::TraceOk(path) = &parsed {
            return Ok(TraceDump { path: path.clone() });
        }
        if let EngineLine::TraceErr(why) = &parsed {
            return Err(refusal(if why.is_empty() {
                TRACE_REFUSAL.to_string()
            } else {
                why.clone()
            }));
        }
        Err(refusal(TRACE_REFUSAL.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use tokio::sync::mpsc;
    use tokio::task::JoinHandle;

    use crate::basalt::backend::side_test::{failed_message, finish, harness, next_side, Harness};
    use crate::basalt::backend::sleep_book::SuspendState;

    use super::*;

    fn spawn_trace(backend: &Arc<BasaltBackend>, timeout: Duration) -> JoinHandle<EngineResult<TraceDump>> {
        let backend = Arc::clone(backend);
        tokio::spawn(async move { backend.trace_engine(timeout).await })
    }

    async fn answered(harness: &mut Harness, line: &str) -> EngineResult<TraceDump> {
        let call = spawn_trace(&harness.backend, Duration::from_secs(1));
        let command = next_side(&mut harness.jobs, SideKind::Trace, "TRACE").await;
        let _ = command.reply.send(SideOutcome::Trace(line.to_string()));
        finish(call).await
    }

    #[tokio::test]
    async fn trace_returns_the_dump_path() {
        let mut harness = harness(true, "trace-dump-test");
        let result = answered(&mut harness, "TRACE path=/x").await;
        assert_eq!(result, Ok(TraceDump { path: "/x".to_string() }));
    }

    #[tokio::test]
    async fn trace_refusals_use_engine_and_default_text() {
        let mut harness = harness(true, "trace-dump-test");
        let result = answered(&mut harness, "TRACE ERR busy").await;
        assert_eq!(failed_message(result), "busy");
        let result = answered(&mut harness, "TRACE ERR").await;
        assert_eq!(failed_message(result), TRACE_REFUSAL);
    }

    #[tokio::test]
    async fn trace_timeout_keeps_running() {
        let mut harness = harness(true, "trace-dump-test");
        let first = spawn_trace(&harness.backend, Duration::from_millis(20));
        let _command = next_side(&mut harness.jobs, SideKind::Trace, "TRACE").await;
        let result = finish(first).await;
        let error = match result {
            Err(error) => error,
            other => panic!("expected a timeout, got {other:?}"),
        };
        let EngineError::TimedOut { op, .. } = &error else {
            panic!("expected TimedOut, got {error:?}");
        };
        assert_eq!(*op, TRACE_TIMEOUT);
        assert!(error.to_string().contains(TRACE_TIMEOUT));
        assert!(matches!(harness.backend.state(), RunState::Running { .. }));
    }

    #[tokio::test]
    async fn trace_not_running_does_not_touch_the_session() {
        let mut harness = harness(false, "trace-dump-test");
        let result = harness.backend.trace_engine(Duration::from_secs(1)).await;
        assert_eq!(
            result,
            Err(EngineError::Died {
                note: "the engine is not running".to_string(),
            })
        );
        assert!(matches!(harness.jobs.try_recv(), Err(mpsc::error::TryRecvError::Empty)));
    }

    #[tokio::test]
    async fn trace_sends_while_asleep() {
        let mut harness = harness(true, "trace-dump-test");
        harness.backend.suspend.publish(SuspendState::Asleep);
        let result = answered(&mut harness, "TRACE path=/asleep").await;
        assert_eq!(
            result,
            Ok(TraceDump {
                path: "/asleep".to_string()
            })
        );
    }
}
