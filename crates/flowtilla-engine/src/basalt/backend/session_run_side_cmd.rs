use crate::basalt::wire::EngineLine;

use super::lines::RoutedLine;
use super::owner_send;
use super::session_run::Task;
use super::session_task::{SideCommand, SideKind, SideOutcome};

impl Task {
    pub(super) async fn side_job(&mut self, command: SideCommand) {
        if self.ctl_closed || self.retired {
            let _ = command
                .reply
                .send(SideOutcome::Dead("the engine is not running".to_string()));
            return;
        }
        let SideCommand { kind, line, reply } = command;
        if !owner_send::request_write(&self.door, &format!("{line}\n")).await {
            let what = line.split(' ').next().unwrap_or(line.as_str());
            self.retired = true;
            owner_send::stop_now(&self.door);
            let _ = reply.send(SideOutcome::Dead(format!("the {what} command failed")));
            return;
        }
        match kind {
            SideKind::Cache => self.side_pending = Some(reply),
            SideKind::Trace => self.trace_pending = Some(reply),
        }
    }

    pub(super) fn cache_event(&mut self, line: RoutedLine) {
        if let Some(reply) = self.side_pending.take() {
            let _ = reply.send(SideOutcome::Cache(line.text));
        }
    }

    pub(super) fn trace_event(&mut self, line: RoutedLine) {
        let text = line.text;
        let text = text.trim().to_string();
        if !matches!(
            EngineLine::parse(&text),
            EngineLine::TraceOk(_) | EngineLine::TraceErr(_)
        ) {
            return;
        }
        if let Some(reply) = self.trace_pending.take() {
            let _ = reply.send(SideOutcome::Trace(text));
        }
    }

    pub(super) fn cache_eof(&mut self) {
        if let Some(reply) = self.side_pending.take() {
            let _ = reply.send(SideOutcome::Dead("the engine ended".to_string()));
        }
    }

    pub(super) fn trace_eof(&mut self) {
        if let Some(reply) = self.trace_pending.take() {
            let _ = reply.send(SideOutcome::Dead("the engine ended".to_string()));
        }
    }

    pub(super) fn side_eof(&mut self) {
        self.cache_eof();
        self.trace_eof();
    }
}
