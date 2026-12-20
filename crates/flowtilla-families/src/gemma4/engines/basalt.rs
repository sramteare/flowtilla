use std::collections::{BTreeMap, HashMap};

use flowtilla_engine::family::{KitError, KitSettings};
use flowtilla_engine::shaping::{ShapeCaps, ShapeDialect, ShapeModel};
use flowtilla_models::bpe::Bpe;
use flowtilla_models::gemma4_dialect::Gemma4Parser;

use crate::kit::{stop_ids_of, tokenizer_of};

/// The `Gemma4` dialect's stop texts (`basalt @ 0db0a4faa,
/// serve/models/gemma4.py` 390: `stop_texts = (END_TURN, EOS, RESPONSE)` - the
/// turn's end, the end of text and the wait for the calls' results;
/// `gemma4_dialect::STOP_TEXTS`), encoded `parse_special=True` into ids the
/// same way.
pub const GEMMA4_STOP_TEXTS: [&str; 3] = [
    flowtilla_models::gemma4_dialect::END_TURN,
    flowtilla_models::gemma4_dialect::EOS,
    flowtilla_models::gemma4_dialect::RESPONSE,
];

/// Build the Gemma 4 shaping kit of one configured model from its pack's
/// tokenizer sections: the `ShapeModel<Bpe, Gemma4Parser>` the `Gemma4`
/// dialect shapes with (`basalt @ 0db0a4faa, serve/models/gemma4.py`
/// 388-420: the `Gemma4Parser` of its `parser` (419-420), its
/// `(END_TURN, EOS, RESPONSE)` `stop_texts` (390), its `call_newlines` 0
/// (392), and NO `marked_controls` of its own - the base class's empty tuple
/// (`serve/models/__init__.py` 35) - so `Service.marks` (`serve/service.py`
/// 136-147) is empty for every `Gemma4` model).
///
/// The one leak is the same as [`crate::qwen4::engines::basalt::shape_model`]'s: ONE per configured
/// model at start-up, reused for every request and reload.
///
/// # Errors
///
/// The refusals of [`crate::qwen::engines::basalt::shape_model`]: the Qwen kit's, minus its own
/// dialect's words - the `Gemma4` dialect reads no marked tag either, and the
/// pre check is the dialect's call (`dialect_for`, P4: the arch `gemma4`
/// decides), not this kit's - every pre the tokenizer builds is a `Gemma4`
/// pre here, exactly as every pre is a Qwen pre there. (The `gemma4` pack's
/// own pre - the Python's `SentencePiece` path, `tools/tokenizer.py` 88 - is
/// the tokenizer port's refusal, [`KitError::UnsupportedPre`], until that
/// path lands.)
pub fn shape_model(
    tokenizer: &BTreeMap<String, Vec<u8>>,
    settings: KitSettings,
) -> Result<ShapeModel<Bpe, Gemma4Parser>, KitError> {
    let (tok, _pre) = tokenizer_of(tokenizer)?;
    let stop_ids = stop_ids_of(tok, &GEMMA4_STOP_TEXTS)?;

    Ok(ShapeModel {
        tok,
        // The Gemma4 dialect's values (`ShapeDialect::gemma4`: the P4
        // constants over the base class) with these stop ids.
        dialect: ShapeDialect::gemma4(stop_ids),
        // The Gemma4 dialect marks nothing: `marked_controls` is the base
        // class's empty tuple (serve/models/__init__.py 35), so
        // `Service.marks` (serve/service.py 136-147) is empty.
        marks: HashMap::new(),
        // The model's parser factory, `Gemma4.parser`
        // (serve/models/gemma4.py 419-420): the `Gemma4Parser`.
        parser: Gemma4Parser::new,
        caps: ShapeCaps {
            // The Basalt wire engine takes `stop_soon` (S1897); the
            // per-request grammar flag is overwritten by the sink mapping
            // (S1767).
            soft_stops: true,
            // `ban_allowed` is irrelevant here too: the Gemma4 dialect's
            // `reasoning_ban` is empty (the base class,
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
