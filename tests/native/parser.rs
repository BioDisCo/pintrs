use super::{eval_simple_expr, parse_definitions, parse_prefix, parse_unit, Definition};

#[test]
fn partial_factor_never_creates_a_prefix() {
    for text in ["1 2", "2x3", "(1+2", "4)", "2+", "1e", "()", "2 **"] {
        assert!(
            parse_prefix(&format!("custom- = {text}")).is_none(),
            "{text}"
        );
    }
}

#[test]
fn scientific_notation_keeps_the_exponent_sign() {
    for (expression, expected) in [
        ("2 + (-1e-3 * 2)", 1.998),
        ("(3E+2 + 1e-1) / 2", 150.05),
        ("-1e-2 - -2E-2", 0.01),
    ] {
        assert_eq!(eval_simple_expr(expression), Some(expected), "{expression}");
    }
}

#[test]
fn powers_associate_to_the_right_and_products_to_the_left() {
    for (s, x) in [
        ("2^3**2", 512.0),
        ("(2 ** 3)^2", 64.0),
        ("24 / 3 * 2", 16.0),
        ("24 / (3 * 2)", 4.0),
        ("8 - 3 - 1", 4.0),
        ("2+3*4^2", 50.0),
    ] {
        assert_eq!(eval_simple_expr(s), Some(x), "{s}");
    }
}

#[test]
fn prefix_symbol_and_aliases_skip_empty_fields() {
    let p = parse_prefix("mega- = 10 ** 6 = _ = M- = = MEG- = million-").expect("prefix");
    assert_eq!(p.name, "mega");
    assert_eq!(p.factor, 1e6);
    assert_eq!(p.symbol.as_deref(), Some("M"));
    assert_eq!(p.aliases, ["MEG", "million"]);
}

#[test]
fn attributes_and_aliases_survive_definition_parsing() {
    let level = parse_unit("level = 2 * kelvin; logbase: 2; logfactor: 3 = lvl = reading")
        .expect("log unit");
    assert_eq!(level.logbase, Some(2.0));
    assert_eq!(level.logfactor, Some(3.0));
    assert!(level.offset.is_none());
    assert!(level.aliases.iter().any(|s| s == "reading"));
    assert!(parse_unit("broken = kelvin; offset: (1+2").is_none());
}

#[test]
fn directives_skip_system_rows_and_keep_group_definitions() {
    let defs = parse_definitions(
        "@system Imperial\nignored = 2 * meter\n@end\n@group lengths\nreach = 3 * meter # note\n@end",
    );
    let [Definition::Unit(u)] = defs.as_slice() else {
        panic!("unexpected definitions {defs:?}")
    };
    assert_eq!(u.name, "reach");
    assert_eq!(u.relation, "3 * meter");
}
