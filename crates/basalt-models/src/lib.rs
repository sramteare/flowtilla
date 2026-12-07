//! `basalt-models`: the byte tokenizer and the chat template renderer, byte-identical to the
//! Python reference in `~/dev/basalt-builds/basalt-slots-live`.

pub mod byte_tokenizer;
pub mod chat_template;
pub mod pystr;
pub mod tojson;

pub use byte_tokenizer::{ByteTokenizer, SPECIALS};
pub use chat_template::{error_message, ChatTemplate, BUNDLED_TEMPLATE};