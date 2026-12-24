//! The composite Inkling 2 block and XML-call parser (`serve/models/inkling2.py::Inkling2Parser`).

use serde_json::{Map, Value};

use flowtilla_models::parse::{Event, EventKind};

use super::blocks::{BlockState, Blocks};
use super::xml_calls::XmlCalls;

/// The block parser plus calls written as XML or JSON in answer text.
#[derive(Debug)]
pub struct Inkling2Parser {
    blocks: Blocks,
    xml: Option<XmlCalls>,
}

impl Inkling2Parser {
    /// Python `serve/models/inkling2.py::Inkling2Parser.__init__`.
    #[must_use]
    pub fn new(thinking: bool, tools: Option<&Value>, stream_tools: bool) -> Self {
        let blocks = Blocks::new(thinking, tools, stream_tools);
        let mut names = Map::new();
        if let Some(Value::Array(items)) = tools {
            for tool in items {
                let Some(object) = tool.as_object() else {
                    continue;
                };
                let Some(name) = object.get("name").and_then(Value::as_str) else {
                    continue;
                };
                if !name.is_empty() {
                    names.insert(name.to_string(), tool.clone());
                }
            }
        }
        let xml = if names.is_empty() {
            None
        } else {
            Some(XmlCalls::new(names, stream_tools))
        };
        Self { blocks, xml }
    }

    /// Python `Inkling2Parser.feed`.
    pub fn feed(&mut self, delta: &str) -> Vec<Event> {
        let events = self.blocks.feed(delta);
        self.through(events, false)
    }

    /// Python `Inkling2Parser.finish`.
    pub fn finish(&mut self) -> Vec<Event> {
        let events = self.blocks.finish();
        self.through(events, true)
    }

    /// Python `serve/models/inkling2.py::Inkling2Parser._through`.
    fn through(&mut self, events: Vec<Event>, final_: bool) -> Vec<Event> {
        let Some(xml) = self.xml.as_mut() else {
            return events;
        };
        let mut out = Vec::new();
        for event in events {
            if event.kind == EventKind::Content {
                out.extend(xml.push(&event.text, false));
            } else {
                out.extend(xml.push("", true));
                out.push(event);
            }
        }
        if final_ {
            out.extend(xml.push("", true));
        }
        out
    }

    /// The current block-parser state, inherited from `_Blocks`.
    #[must_use]
    pub fn state(&self) -> BlockState {
        self.blocks.state()
    }

    /// The block parser's buffered text, inherited from `_Blocks`.
    #[must_use]
    pub fn buf(&self) -> &str {
        self.blocks.buf()
    }
}
