//! Placement shapes (`any`/`all`) and their expansion into concrete placements
//! (single source, `docs/plan.md` §3).

use std::fmt;

use serde_json::Value;

/// The settings a placement may carry, in the order a refusal names them.
const PLACEMENT_OPTIONS: [&str; 4] = ["gpu", "gpu-mode", "gpu-share", "vision"];

/// A placement's "gpu" as a shape: one card of the server's, or every one.
const SHAPES: [&str; 2] = ["any", "all"];

/// What the engine's `--vision` says about a value that is neither a mode nor a GPU number.
pub(crate) const VISION_USAGE: &str =
    "vision: use one of off, dynamic, cpu or a GPU number, as nvidia-smi numbers them";

/// What the GPUs of one placement do together.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuMode {
    Peer,
    Split,
    Tensor,
    Pool,
}

/// The `--vision` setting: one of the modes, or the number of the card the encoder sidecar runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Vision {
    Off,
    Dynamic,
    Cpu,
    Card(u32),
}

/// One placement of a model entry: the cards it runs on, and how, in the entry's order of preference.
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// The index of the placement it was written as, which every card a shape stands for keeps.
    pub group: usize,
    /// The cards it names, as nvidia-smi numbers them, main first; empty where the placement names none and the
    /// engine chooses (GPU 0 alone).
    pub cards: Vec<u32>,
    pub gpu_mode: Option<GpuMode>,
    pub gpu_share: Option<Vec<f64>>,
    /// Where the placement writes no "vision": the engine's "off".
    pub vision: Option<Vision>,
    /// True where a shape ("any" or "all") stood for this placement rather than the config naming it, so a start
    /// that has to drop a refused placement knows it was not a card the config named.
    pub from_shape: bool,
    /// The placement's settings as option words (`serve.config.placement_words`): what the engine is started with,
    /// the entry's own words with these appended.
    pub words: Vec<String>,
}

/// A refusal of a model entry's "placements", carrying the message the Python reference raises.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementError {
    pub message: String,
}

impl fmt::Display for PlacementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for PlacementError {}

impl fmt::Display for Vision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Dynamic => f.write_str("dynamic"),
            Self::Cpu => f.write_str("cpu"),
            Self::Card(card) => write!(f, "{card}"),
        }
    }
}

/// A refusal carrying the Python reference's message.
fn placement_error(message: String) -> PlacementError {
    PlacementError { message }
}

/// A model entry's "placements": objects, each with any of `gpu`, `gpu-mode`, `gpu-share` and `vision`, in the order
/// of preference. A `gpu` of "any" or "all" is a shape: it stands for one card the router chooses, or for every card
/// of `card_count`, and becomes one placement per card it stands for, each keeping the index of the placement it came
/// from. `card_count` is the server's card count, as nvidia-smi numbers them, and is read by the caller.
///
/// # Errors
///
/// A [`PlacementError`] with the Python reference's message: for a list of fewer than two placements that no shape
/// stands for, for a key that is not one of the four, for a `gpu-mode` of "pool" (a model loads one set of cards at
/// a time), for what a shape cannot carry, and for a placement the engine's own card check refuses.
pub fn parse_placements(at: &str, value: &Value, card_count: u32) -> Result<Vec<Placement>, PlacementError> {
    let Some(items) = value.as_array().filter(|items| !items.is_empty()) else {
        return Err(not_a_list(at));
    };
    let shapes: Vec<String> = items.iter().map(item_shape).collect();
    if items.len() < 2 && !shapes.iter().any(|shape| SHAPES.contains(&shape.as_str())) {
        return Err(not_a_list(at));
    }
    let mut out = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let here = format!("{at}.placements[{index}]");
        let given = written_entries(&here, item)?;
        let gpu = given_text(&given, "gpu");
        let is_shape = SHAPES.contains(&gpu.as_str());
        let stood = if is_shape {
            shape_cards(&here, &gpu, &given, card_count)?
        } else {
            vec![Stand {
                gpu,
                mode: given_mode(&given),
            }]
        };
        for stand in stood {
            let options = placement_options(&here, &given, is_shape, stand.mode.is_none())?;
            let checked = check_gpu(&stand.gpu, stand.mode.as_deref(), given_value(&given, "gpu-share"))
                .map_err(|e| placement_error(format!("{here}: {}", e.message)))?;
            let mut words: Vec<String> = Vec::new();
            for entry in &given.entries {
                match entry.name.as_str() {
                    "gpu" if is_shape => {
                        words.extend(["--gpu".to_string(), stand.gpu.clone()]);
                    }
                    "gpu-mode" if is_shape && stand.mode.is_none() => {}
                    _ => {
                        words.extend([format!("--{}", entry.name), gpu_text(Some(entry.value))]);
                    }
                }
            }
            out.push(Placement {
                group: index,
                cards: checked.cards,
                gpu_mode: checked.gpu_mode,
                gpu_share: options.gpu_share,
                vision: options.vision,
                from_shape: is_shape,
                words,
            });
        }
    }
    Ok(out)
}

/// One setting of a placement as it was written, before a shape stands in for it.
struct Entry<'a> {
    key: &'a str,
    name: String,
    value: &'a Value,
}

/// The settings of one placement, in the order it wrote them, read by their config name.
struct Given<'a> {
    entries: Vec<Entry<'a>>,
}

/// The value a setting was written with, the last of them where it was written twice.
fn given_value<'a>(given: &Given<'a>, name: &str) -> Option<&'a Value> {
    given
        .entries
        .iter()
        .rev()
        .find(|entry| entry.name == name)
        .map(|entry| entry.value)
}

/// A setting as the engine reads it: "" where it was not written.
fn given_text(given: &Given<'_>, name: &str) -> String {
    gpu_text(given_value(given, name))
}

/// The "gpu-mode" as the engine reads it, None where it was not written or is empty.
fn given_mode(given: &Given<'_>) -> Option<String> {
    let text = given_text(given, "gpu-mode");
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

/// The (gpu, gpu-mode) of one placement a shape stands for, as the engine reads them.
struct Stand {
    gpu: String,
    mode: Option<String>,
}

/// The typed shares and vision of one placement, from the settings it was written with.
struct Options {
    gpu_share: Option<Vec<f64>>,
    vision: Option<Vision>,
}

/// The typed cards and mode of one placement, as the engine's own card check reads them.
struct Checked {
    cards: Vec<u32>,
    gpu_mode: Option<GpuMode>,
}

fn not_a_list(at: &str) -> PlacementError {
    placement_error(format!(
        "{at}: \"placements\" is a list of at least two placements, in the order of preference"
    ))
}

fn object_error(here: &str) -> PlacementError {
    placement_error(format!(
        "{here}: a placement is an object of {}",
        PLACEMENT_OPTIONS.join(", ")
    ))
}

/// The "gpu" of a placement that is not an object: no shape, so the list of fewer than two is refused.
fn item_shape(item: &Value) -> String {
    match item {
        Value::Object(given) => gpu_text(given.get("gpu")),
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) | Value::Array(_) => String::new(),
    }
}

/// A config key as the command line spells it: trimmed, lower case, underscores as dashes, no leading dashes.
pub(crate) fn config_name(key: &str) -> String {
    let name = key.trim().to_lowercase().replace('_', "-");
    match name.strip_prefix("--") {
        Some(rest) => rest.to_string(),
        None => name,
    }
}

/// A gpu setting as the engine reads it: "" (unset) or the text; a config may give a number or a list of them.
fn gpu_text(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| py_str(item).trim().to_string())
            .collect::<Vec<_>>()
            .join(","),
        Some(value) => py_str(value).trim().to_string(),
    }
}

/// The settings of one placement, in the order it wrote them, each refused if it is not one of the four or is a
/// `gpu-mode` of "pool".
fn written_entries<'a>(here: &str, item: &'a Value) -> Result<Given<'a>, PlacementError> {
    let Some(given) = item.as_object() else {
        return Err(object_error(here));
    };
    let mut entries = Vec::new();
    for (key, value) in given {
        let name = config_name(key);
        if !PLACEMENT_OPTIONS.contains(&name.as_str()) {
            return Err(placement_error(format!(
                "{here}.{key}: not a placement setting ({})",
                PLACEMENT_OPTIONS.join(", ")
            )));
        }
        if name == "gpu-mode" && gpu_text(Some(value)) == "pool" {
            return Err(placement_error(format!(
                "{here}.gpu-mode: pool is not a placement, one model loads one set of cards at a time"
            )));
        }
        entries.push(Entry {
            key: key.as_str(),
            name,
            value,
        });
    }
    Ok(Given { entries })
}

/// The (gpu, gpu-mode) of every placement a shape stands for: "any", one card each in card order; "all", every card
/// at once - "split" over two or more, and the single card alone below that, with no gpu-mode.
fn shape_cards(here: &str, shape: &str, given: &Given<'_>, card_count: u32) -> Result<Vec<Stand>, PlacementError> {
    if !given_text(given, "gpu-share").is_empty() {
        return Err(placement_error(format!(
            "{here}: \"gpu-share\" shares cards of its own; a \"gpu\" shape (\"{shape}\") does not take one"
        )));
    }
    if let Some(card) = vision_card(given_value(given, "vision")) {
        return Err(placement_error(format!(
            "{here}: \"vision\": GPU {card} would pin the encoder to one card, and a \"gpu\" shape (\"{shape}\") \
             leaves the encoder to the model"
        )));
    }
    if card_count == 0 {
        return Err(placement_error(format!(
            "{here}: \"gpu\": \"{shape}\" needs a card of this server, and NVML found none"
        )));
    }
    let mode = given_mode(given);
    if shape == "any" {
        return Ok((0..card_count)
            .map(|card| Stand {
                gpu: card.to_string(),
                mode: mode.clone(),
            })
            .collect());
    }
    if card_count > 1 {
        if mode.as_deref() != Some("split") {
            let shown = mode.map_or_else(String::new, |mode| format!(", not \"{mode}\""));
            return Err(placement_error(format!(
                "{here}: \"gpu\": \"all\" over {card_count} cards needs \"gpu-mode\": \"split\"{shown}"
            )));
        }
        let cards: Vec<String> = (0..card_count).map(|card| card.to_string()).collect();
        return Ok(vec![Stand {
            gpu: cards.join(","),
            mode,
        }]);
    }
    Ok(vec![Stand {
        gpu: "0".to_string(),
        mode: None,
    }])
}

/// The typed shares and vision of one placement. A shape's "gpu" is the card it stands for and its "gpu-mode" is
/// dropped where the shape left none, so neither is read from what was written.
fn placement_options(
    here: &str,
    given: &Given<'_>,
    is_shape: bool,
    mode_dropped: bool,
) -> Result<Options, PlacementError> {
    let mut options = Options {
        gpu_share: None,
        vision: None,
    };
    for entry in &given.entries {
        if is_shape && (entry.name == "gpu" || (entry.name == "gpu-mode" && mode_dropped)) {
            continue;
        }
        if entry.name == "vision" {
            options.vision = Some(vision_value(here, entry.key, entry.value)?);
        } else {
            option_value(here, entry.key, &entry.name, entry.value)?;
            if entry.name == "gpu-share" {
                options.gpu_share = share_numbers(&gpu_text(Some(entry.value)));
            }
        }
    }
    Ok(options)
}

/// The check the engine's own card settings get, and the typed cards and mode they read as.
fn check_gpu(gpu: &str, mode: Option<&str>, share: Option<&Value>) -> Result<Checked, PlacementError> {
    let mode_text = mode.unwrap_or_default();
    let share_text = gpu_text(share);
    let (cards, named) = if gpu.is_empty() {
        (Vec::new(), Some(1))
    } else if gpu == "all" {
        (Vec::new(), None)
    } else {
        let cards = cards_of(gpu)?;
        let named = Some(cards.len());
        (cards, named)
    };
    let gpu_mode = match mode_text {
        "" => None,
        "peer" => Some(GpuMode::Peer),
        "split" => Some(GpuMode::Split),
        "tensor" => Some(GpuMode::Tensor),
        "pool" => Some(GpuMode::Pool),
        _ => {
            return Err(placement_error(format!(
                "gpu-mode \"{mode_text}\": expected peer, split, tensor or pool; see docs/configuration/gpus.md"
            )))
        }
    };
    let count = named.unwrap_or_default();
    if count > 1 && gpu_mode.is_none() {
        return Err(placement_error(format!(
            "gpu {gpu} names {count} cards: set gpu-mode to peer, split or tensor; see docs/configuration/gpus.md"
        )));
    }
    let shown = if gpu.is_empty() { "0" } else { gpu };
    if named == Some(1) && gpu_mode.is_some() {
        return Err(placement_error(format!(
            "gpu-mode {mode_text}: gpu names one card (gpu \"{shown}\"); a mode needs two or more"
        )));
    }
    if named == Some(1) && !share_text.is_empty() {
        return Err(placement_error(format!(
            "gpu-share: gpu names one card (gpu \"{shown}\"); shares need two or more"
        )));
    }
    if gpu_mode == Some(GpuMode::Pool) && !share_text.is_empty() {
        return Err(placement_error(
            "gpu-share is unavailable with gpu-mode pool: each GPU runs a full replica".to_string(),
        ));
    }
    if !share_text.is_empty() && share_refused(&share_text, named) {
        let cards = named.map_or_else(String::new, |count| format!(" ({count} cards)"));
        return Err(placement_error(format!(
            "gpu-share \"{share_text}\": expected one positive number per card of gpu{cards}, like 3,1"
        )));
    }
    Ok(Checked { cards, gpu_mode })
}

fn gpu_not_a_card(gpu: &str) -> PlacementError {
    placement_error(format!(
        "gpu \"{gpu}\": expected a card number like 0, a list like 0,1 (the first is the main card), or all; see \
         docs/configuration/gpus.md"
    ))
}

/// The cards a gpu text names, main first, each one a card number and none of them twice.
fn cards_of(gpu: &str) -> Result<Vec<u32>, PlacementError> {
    let mut cards = Vec::new();
    for item in gpu.split(',').map(str::trim) {
        match card_number(item) {
            Some(card) => cards.push(card),
            None => return Err(gpu_not_a_card(gpu)),
        }
    }
    let mut seen = cards.clone();
    seen.sort_unstable();
    seen.dedup();
    if seen.len() != cards.len() {
        return Err(gpu_not_a_card(gpu));
    }
    Ok(cards)
}

/// The shares the engine reads as one positive number per card, or a refusal of them.
fn share_refused(share_text: &str, named: Option<usize>) -> bool {
    match share_numbers(share_text) {
        None => true,
        Some(numbers) => {
            !numbers.iter().all(|number| *number > 0.0 && *number != f64::INFINITY)
                || named.is_some_and(|count| numbers.len() != count)
        }
    }
}

/// The shares as the engine reads them: one number per card. None for a text that is not numbers.
fn share_numbers(text: &str) -> Option<Vec<f64>> {
    let mut out = Vec::new();
    for item in text.split(',').map(str::trim) {
        out.push(item.parse::<f64>().ok()?);
    }
    Some(out)
}

/// A card number as nvidia-smi writes it: ASCII digits only, so an odd Unicode digit is the error and not a parse's
/// guess. None for one that does not fit a `u32`.
fn card_number(text: &str) -> Option<u32> {
    if text.is_empty() || !text.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// The GPU number a vision mode names (the sidecar's own card); None for off, dynamic and cpu.
fn vision_card(value: Option<&Value>) -> Option<u32> {
    match value {
        None => None,
        Some(value) => card_number(py_str(value).trim()),
    }
}

/// One setting's value as the command line reads it: a string, a number, or - for the cards and their shares - a
/// list of numbers.
fn option_value(here: &str, key: &str, name: &str, value: &Value) -> Result<(), PlacementError> {
    if let Value::Array(items) = value {
        if name == "gpu" || name == "gpu-share" {
            if items.iter().all(Value::is_number) {
                return Ok(());
            }
            return Err(placement_error(format!(
                "{here}.{key}: a number, a list of numbers or a string"
            )));
        }
        return Err(placement_error(format!("{here}.{key}: one value, not a list")));
    }
    if value.is_string() || value.is_number() {
        return Ok(());
    }
    Err(placement_error(format!(
        "{here}.{key}: expected a string or number, not {}",
        py_repr(value)
    )))
}

/// The `--vision` setting of one placement, with the refusal the engine's gives.
fn vision_value(here: &str, key: &str, value: &Value) -> Result<Vision, PlacementError> {
    match vision_mode(value) {
        Some(vision) => Ok(vision),
        None => Err(placement_error(format!(
            "{here}.{key}: {VISION_USAGE} (got {})",
            py_repr(value)
        ))),
    }
}

/// The `--vision` setting: one of off, dynamic and cpu, or a GPU number as nvidia-smi numbers them. None for a value
/// that is neither.
pub(crate) fn vision_mode(value: &Value) -> Option<Vision> {
    if value.is_null() {
        return Some(Vision::Off);
    }
    let text = py_str(value).trim().to_lowercase();
    match text.as_str() {
        "off" => Some(Vision::Off),
        "dynamic" => Some(Vision::Dynamic),
        "cpu" => Some(Vision::Cpu),
        _ => card_number(&text).map(Vision::Card),
    }
}

/// A JSON value as Python's `str()` writes it, which is what a setting's text and a refusal's message carry.
fn py_str(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => text.clone(),
        Value::Array(items) => format!("[{}]", items.iter().map(py_str).collect::<Vec<_>>().join(", ")),
        Value::Object(given) => format!(
            "{{{}}}",
            given
                .iter()
                .map(|(key, value)| format!("{}: {}", py_quote(key), py_str(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// A JSON value as Python's `repr()` writes it, which is what a refusal of a value names.
pub(crate) fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => py_quote(text),
        Value::Array(items) => format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(given) => format!(
            "{{{}}}",
            given
                .iter()
                .map(|(key, value)| format!("{}: {}", py_quote(key), py_repr(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// A string as Python's `repr()` quotes it: single quotes, unless the string has one and no double quote.
fn py_quote(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        if c == '\\' {
            out.push_str("\\\\");
        } else if c == '\n' {
            out.push_str("\\n");
        } else if c == '\r' {
            out.push_str("\\r");
        } else if c == '\t' {
            out.push_str("\\t");
        } else if c == quote {
            out.push('\\');
            out.push(c);
        } else {
            out.push(c);
        }
    }
    out.push(quote);
    out
}
