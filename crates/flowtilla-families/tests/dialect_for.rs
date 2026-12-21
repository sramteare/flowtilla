//! `dialect_for` cases moved from the engine's pack tests
//! (`crates/flowtilla-engine/tests/basalt_pk1_pack.rs`), now against
//! `flowtilla_families::registry::dialect_for`. Cases already asserted
//! exactly in `registry.rs` (the named archs with no template or
//! protocol, the not-ported archs, `None` with nothing) or in
//! `selector_corpus.rs` (the Python-made `selector.json` corpus: the
//! Qwen archs with no signal, Qwen4 by protocol or by the Qwen4
//! template, Qwen by the Qwen3.5 template, `nope`) are not repeated
//! here; what remains is the protocol winning over a Qwen3.5
//! template, a template that cannot render, the named archs ignoring
//! a Qwen4 protocol or template, and Python's `NoDialect` text for
//! `llama7` and for an arch carrying a quote.

use flowtilla_engine::basalt::pack::PackError;
use flowtilla_engine::family::Claim;
use flowtilla_families::registry::dialect_for;

// The templates the engine's own pack tests used
// (`crates/flowtilla-engine/tests/basalt_pk1_pack/support.rs`):
// Qwen4's thinking-off ending, and Qwen3.5's, with newlines inside.
const QWEN4_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think></think>{% endif %}";
const QWEN35_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think>\n</think>{% endif %}";

fn selected(arch: Option<&str>, template: Option<&str>, protocol: Option<&str>) -> (String, Claim) {
    match dialect_for(arch, template, protocol) {
        Ok(selected) => (selected.family.spec().name.to_string(), selected.claim),
        Err(err) => {
            panic!("dialect_for({arch:?}, {template:?}, {protocol:?}) answered error {err:?}, a family was expected")
        }
    }
}

#[test]
fn dialect_qwen4_protocol_wins_over_a_qwen35_template() {
    assert_eq!(
        selected(Some("qwen4exp"), Some(QWEN35_TEMPLATE), Some("qwen4")),
        ("qwen4".to_string(), Claim::Qwen4)
    );
}

#[test]
fn dialect_qwen_when_the_template_cannot_render() {
    assert_eq!(
        selected(Some("qwen4exp"), Some("{{ raise_exception('boom') }}"), None),
        ("qwen".to_string(), Claim::QwenFallback)
    );
}

#[test]
fn dialect_named_archs_ignore_the_protocol_and_template() {
    // The plain `(arch, None, None)` case for each of these is in
    // `registry.rs` and `selector_corpus.rs`; here the arch decides
    // even when a Qwen4 protocol or template is present.
    for arch in ["deepseek41", "gemma4", "museglimmer"] {
        assert_eq!(
            selected(Some(arch), None, Some("qwen4")),
            (arch.to_string(), Claim::Named),
            "arch {arch} with a qwen4 protocol"
        );
        assert_eq!(
            selected(Some(arch), Some(QWEN4_TEMPLATE), None),
            (arch.to_string(), Claim::Named),
            "arch {arch} with a Qwen4 template"
        );
    }
}

#[test]
fn dialect_unknown_arch_is_refused_with_pythons_text() {
    match dialect_for(Some("llama7"), None, None) {
        Err(PackError::NoDialect { arch }) => {
            assert_eq!(arch, "'llama7'");
        }
        Err(other) => {
            panic!("dialect_for(Some(\"llama7\"), None, None) answered error {other:?}, NoDialect was expected")
        }
        Ok(selected) => panic!(
            "dialect_for(Some(\"llama7\"), None, None) answered {}, NoDialect was expected",
            selected.family.spec().name
        ),
    }
    let Err(err) = dialect_for(Some("llama7"), None, None) else {
        panic!("dialect_for(Some(\"llama7\"), None, None) answered a family, NoDialect was expected")
    };
    assert_eq!(err.to_string(), "no dialect for architecture 'llama7'");
}

#[test]
fn dialect_unknown_arch_quotes_like_python() {
    match dialect_for(Some("qwen'4"), None, None) {
        Err(PackError::NoDialect { arch }) => {
            assert_eq!(arch, "\"qwen'4\"");
        }
        Err(other) => {
            panic!("dialect_for(Some(\"qwen'4\"), None, None) answered error {other:?}, NoDialect was expected")
        }
        Ok(selected) => panic!(
            "dialect_for(Some(\"qwen'4\"), None, None) answered {}, NoDialect was expected",
            selected.family.spec().name
        ),
    }
    let Err(err) = dialect_for(Some("qwen'4"), None, None) else {
        panic!("dialect_for(Some(\"qwen'4\"), None, None) answered a family, NoDialect was expected")
    };
    assert_eq!(err.to_string(), "no dialect for architecture \"qwen'4\"");
}
