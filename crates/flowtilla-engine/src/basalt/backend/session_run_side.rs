//! The side queues of one engine process (the 400-line rule split of
//! [`session_run`](super::session_run)): the queues no core reads. The
//! `CONV ` lines are not merely drained - they feed the backend's
//! [`ConvFigures`] on their way (R5a, P532-541).

use tokio::sync::mpsc;

use crate::basalt::metrics_agg::{feed_words, Tm9Cell};

use super::conv::ConvFiguresCell;
use super::lines::RoutedLine;

/// The queues no core reads, worked through together so none of them can
/// grow. The `CONV ` lines are not merely drained - they feed the backend's
/// [`ConvFigures`](super::conv::ConvFigures) on their way (R5a, P532-541); the `INFO ` lines after
/// READY feed the backend's [`InfoWords`](crate::basalt::metrics_agg::InfoWords) on their way too
/// (TM9, P523-526) - [`feed_words`] guards them with the task's generation, Python's
/// `if self.proc is proc` (process.py 525), so a respawn's cell never takes an old
/// process's line.
#[allow(clippy::too_many_arguments)] // tools/lint-allows.toml: five side queues and their shared inputs
pub(super) async fn side(
    info: mpsc::UnboundedReceiver<RoutedLine>,
    conv: mpsc::UnboundedReceiver<RoutedLine>,
    trace: mpsc::UnboundedReceiver<RoutedLine>,
    cache: mpsc::UnboundedReceiver<RoutedLine>,
    fatal: mpsc::UnboundedReceiver<RoutedLine>,
    figures: ConvFiguresCell,
    tm9: Tm9Cell,
    generation: u64,
) {
    tokio::join!(
        feed_words(info, tm9, generation),
        feed(conv, figures),
        drain(trace),
        drain(cache),
        drain(fatal)
    );
}

/// One `CONV ` queue read into the shared figures (R5a): `send_modify`
/// updates in place and answers synchronously, so nothing is ever held
/// across the `recv().await`.
async fn feed(mut rx: mpsc::UnboundedReceiver<RoutedLine>, figures: ConvFiguresCell) {
    while let Some(line) = rx.recv().await {
        figures.send_modify(|cache| cache.feed(&line.text));
    }
}

/// One queue, read to its EOF and thrown away.
async fn drain(mut rx: mpsc::UnboundedReceiver<RoutedLine>) {
    while rx.recv().await.is_some() {}
}
