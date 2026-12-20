use std::collections::BTreeSet;

use flowtilla_engine::basalt::pack::{dialect_for as engine_dialect_for, DialectKind, PackError};
use flowtilla_engine::family::Claim;
use flowtilla_families::registry::{dialect_for, FAMILIES, NOT_PORTED};

// The templates the engine's own pack tests use
// (`crates/flowtilla-engine/tests/basalt_pk1_pack/support.rs`): Qwen4's
// thinking-off ending, and Qwen3.5's, with newlines inside.
const QWEN4_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think></think>{% endif %}";
const QWEN35_TEMPLATE: &str = "{% if enable_thinking %}reasoning{% else %}<think>\n</think>{% endif %}";

#[test]
fn named_archs_select_their_family_by_name() {
    let cases = [
        ("deepseek41", "deepseek41", DialectKind::DeepSeek41),
        ("gemma4", "gemma4", DialectKind::Gemma4),
        ("museglimmer", "museglimmer", DialectKind::MuseGlimmer),
    ];
    for (arch, name, kind) in cases {
        let Ok(selected) = dialect_for(Some(arch), None, None) else {
            panic!(
                "named_archs_select_their_family_by_name: dialect_for(Some({arch:?}), None, None) returned an error, a family was expected"
            )
        };
        assert_eq!(selected.family.spec().name, name, "arch {arch}");
        assert_eq!(selected.claim, Claim::Named, "arch {arch}");
        assert_eq!(
            engine_dialect_for(Some(arch), None, None),
            Ok(kind),
            "engine agreement for arch {arch}"
        );
    }
}

#[test]
fn not_ported_archs_refuse_and_mistral5_is_among_them() {
    assert!(NOT_PORTED.contains(&"mistral5"));
    for arch in NOT_PORTED {
        match dialect_for(Some(arch), None, None) {
            Err(PackError::NotPorted { arch: named }) => assert_eq!(named, *arch),
            Err(other) => panic!("dialect_for({arch:?}) answered error {other:?}, NotPorted was expected"),
            Ok(_) => panic!("dialect_for({arch:?}) answered a family, NotPorted was expected"),
        }
    }
}

#[test]
fn unknown_arch_gives_no_dialect_with_the_engine_message() {
    let Err(families_err) = dialect_for(Some("nope"), None, None) else {
        panic!("dialect_for(\"nope\") answered a family, NoDialect was expected")
    };
    let Err(engine_err) = engine_dialect_for(Some("nope"), None, None) else {
        panic!(
            "unknown_arch_gives_no_dialect_with_the_engine_message: engine_dialect_for(Some(\"nope\"), None, None) answered a dialect, NoDialect was expected"
        )
    };
    assert_eq!(families_err, engine_err);
    if let PackError::NoDialect { arch } = families_err {
        assert_eq!(arch, "'nope'");
    } else {
        panic!("expected NoDialect");
    }
}

#[test]
fn qwen35_template_probe_selects_qwen4() {
    // Design section 10, coverage test 2.
    let Ok(selected) = dialect_for(Some("qwen35"), Some(QWEN4_TEMPLATE), None) else {
        panic!(
            "qwen35_template_probe_selects_qwen4: dialect_for(Some(\"qwen35\"), Some(QWEN4_TEMPLATE), None) returned an error, qwen4 was expected"
        )
    };
    assert_eq!(selected.family.spec().name, "qwen4");
    assert_eq!(selected.claim, Claim::Qwen4);
}

#[test]
fn qwen35_real_template_selects_qwen_fallback() {
    let Ok(selected) = dialect_for(Some("qwen35"), Some(QWEN35_TEMPLATE), None) else {
        panic!(
            "qwen35_real_template_selects_qwen_fallback: dialect_for(Some(\"qwen35\"), Some(QWEN35_TEMPLATE), None) returned an error, the qwen fallback was expected"
        )
    };
    assert_eq!(selected.family.spec().name, "qwen");
    assert_eq!(selected.claim, Claim::QwenFallback);
}

#[test]
fn qwen4_protocol_with_no_template_selects_qwen4() {
    let Ok(selected) = dialect_for(Some("qwen35"), None, Some("qwen4")) else {
        panic!(
            "qwen4_protocol_with_no_template_selects_qwen4: dialect_for(Some(\"qwen35\"), None, Some(\"qwen4\")) returned an error, qwen4 was expected"
        )
    };
    assert_eq!(selected.family.spec().name, "qwen4");
    assert_eq!(selected.claim, Claim::Qwen4);
}

#[test]
fn none_arch_with_nothing_selects_qwen() {
    let Ok(selected) = dialect_for(None, None, None) else {
        panic!(
            "none_arch_with_nothing_selects_qwen: dialect_for(None, None, None) returned an error, the qwen fallback was expected"
        )
    };
    assert_eq!(selected.family.spec().name, "qwen");
    assert_eq!(selected.claim, Claim::QwenFallback);
}

#[test]
fn families_has_five_entries_with_unique_spec_names() {
    assert_eq!(FAMILIES.len(), 5);
    let names: BTreeSet<&str> = FAMILIES.iter().map(|family| family.spec().name).collect();
    assert_eq!(names.len(), FAMILIES.len());
}
