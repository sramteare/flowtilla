use std::collections::{BTreeMap, HashMap};

use flowtilla_engine::family::{KitError, KitSettings};
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::deepseek41_dialect::DeepseekParser;

use crate::kit::{stop_ids_of, tokenizer_of};

/// The `DeepSeek41` dialect's stop texts (`basalt @ 0db0a4faa,
/// serve/models/deepseek41.py` 256: `stop_texts = (EOS,)`, the encoder's
/// `<｜end▁of▁sentence｜>`; MF2's `deepseek41_dialect::STOP_TEXTS`), encoded
/// `parse_special=True` into ids the same way.
pub const DEEPSEEK41_STOP_TEXTS: [&str; 1] = [flowtilla_models::deepseek41_dialect::EOS];

/// Build the DeepSeek-V4.1 shaping kit of one configured model from its
/// pack's tokenizer sections: the `ShapeModel<Bpe, DeepseekParser>` the
/// `DeepSeek41` dialect shapes with (`basalt @ 0db0a4faa,
/// serve/models/deepseek41.py` 237-268: the `DeepseekParser` of its
/// `parser` (264-265), its `(EOS,)` `stop_texts` (256), its
/// `forced_call_ends_reply` (258) and `nothink_lead` (259), and NO
/// `marked_controls` of its own - the base class's empty tuple
/// (`serve/models/__init__.py` 35) - so `Service.marks`
/// (`serve/service.py` 136-147) is empty for every `DeepSeek41` model).
///
/// The one leak is the same as [`crate::qwen4::engines::basalt::shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`crate::qwen::engines::basalt::shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `DeepSeek41` dialect reads no marked tag either, and
/// the pre check is the dialect's call (`dialect_for`, `PK3a`: the arch
/// `deepseek41` decides), not this kit's - every pre the tokenizer builds is
/// a `DeepSeek41` pre here, exactly as every pre is a Qwen pre there.
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, DeepseekParser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &DEEPSEEK41_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The DeepSeek41 dialect's values (`ShapeDialect::deepseek41`: the
        // MF2 constants over the base class) with these stop ids.
        dialect: ShapeDialect::deepseek41(stop_ids),
        // The DeepSeek41 dialect marks nothing: `marked_controls` is the
        // base class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `DeepSeek41.parser`
        // (serve/models/deepseek41.py 264-265): the `DeepseekParser`.
        parser: DeepseekParser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the DeepSeek41
            // dialect's `reasoning_ban` is empty (the base class,
            // serve/models/__init__.py 24), so the S2241-2245 ban never
            // asks the engine for a bias.
            ban_allowed: true,
            has_grammar: false,
        },
        // The service settings copied in (serve/service.py 274-277), as in
        // [`crate::qwen4::engines::basalt::shape_model`].
        thinking_loop_tokens: settings.thinking_loop_tokens,
        reasoning_budget_tokens: settings.reasoning_budget_tokens.filter(|&n| n > 0),
        answer_room: settings.answer_room,
    })
}
