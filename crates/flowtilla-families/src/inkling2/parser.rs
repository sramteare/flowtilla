//! The composite Inkling 2 block and XML-call parser (`serve/models/inkling2.py` lines 548-580).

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
    /// Python `Inkling2Parser.__init__` (inkling2.py:553-556).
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
        let mut out = self.through(events, true);
        if let Some(xml) = self.xml.as_mut() {
            out.extend(xml.push("", true));
        }
        out
    }

    /// Python `Inkling2Parser._through` (inkling2.py:558-567).
    fn through(&mut self, events: Vec<Event>, final_: bool) -> Vec<Event> {
        let Some(xml) = self.xml.as_mut() else {
            return events;
        };
        let mut out = Vec::new();
        for event in events {
            if event.kind == EventKind::Content {
                out.extend(xml.push(&event.text, final_));
            } else {
                out.push(event);
            }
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
