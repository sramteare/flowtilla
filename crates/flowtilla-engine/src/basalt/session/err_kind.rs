//! One mapping shared by the batch core's ends: `request_err`'s choice between the request's
//! error and the engine's (P205-210).

use super::SessionError;

/// `request_err` (P205-210): the same ERR text becomes the request's `Request` or the engine's
/// `Engine` error; `raw` carries the line text Python shows beside the message.
pub(super) fn request_or_engine(request: bool, message: String, raw: String) -> SessionError {
    if request {
        SessionError::Request { message, raw }
    } else {
        SessionError::Engine { message, raw }
    }
}
