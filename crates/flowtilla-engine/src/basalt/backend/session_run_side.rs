//! The side queues of one engine process (the 400-line rule split of
//! [`session_run`](super::session_run)): the queues no core reads. The
//! `CONV ` lines are not merely drained - they feed the backend's
//! [`ConvFigures`] on their way (R5a, P532-541).

use tokio::sync::mpsc;

use super::conv::ConvFiguresCell;
use super::lines::RoutedLine;

/// The queues no core reads, worked through together so none of them can
/// grow.
pub(super) async fn side(
    info: mpsc::UnboundedReceiver<RoutedLine>,
    conv: mpsc::UnboundedReceiver<RoutedLine>,
    trace: mpsc::UnboundedReceiver<RoutedLine>,
    fatal: mpsc::UnboundedReceiver<RoutedLine>,
    figures: ConvFiguresCell,
) {
    tokio::join!(drain(info), feed(conv, figures), drain(trace), drain(fatal));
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
