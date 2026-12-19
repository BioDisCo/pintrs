//! Prefix spelling, unit parsing, exponentiation and reciprocal scale checks.

use super::{PintResult, UnitRegistry};

fn verify(prefix: &str, symbol: &str, factor: f64, name: &str, short: &str) -> PintResult<()> {
    let mut reg = UnitRegistry::new()?;
    let base = reg.parse_unit_expr(name)?;
    let long = format!("{prefix}{name}");
    let abbreviated = format!("{symbol}{short}");
    for text in [&long, &abbreviated] {
        assert!(reg.is_known_unit(text), "{text}");
        let parsed = reg.parse_unit_expr(text)?;
        assert_eq!(
            reg.get_dimensionality(&parsed)?,
            reg.get_dimensionality(&base)?
        );
        let y = reg.convert(1., &parsed, &base)?;
        assert!((y / factor - 1.).abs() < 1e-12, "{text} is {y} {name}");
        let restored = reg.convert(factor, &base, &parsed)?;
        assert!((restored - 1.).abs() < 1e-12, "{text}");
    }
    let parts = reg.parse_prefix_and_unit(&abbreviated);
    assert_eq!(parts.len(), 1);
    let (p, u, suffix) = &parts[0];
    assert!(suffix.is_empty());
    // Direct declarations take priority, even for spellings that also decompose.
    match abbreviated.as_str() {
        "fm" => assert!(p.is_empty() && u == "fermi"),
        _ => assert!(p == prefix && u == name, "{abbreviated}: {parts:?}"),
    }
    for exponent in [-1, 2] {
        let a = reg.parse_unit_expr(&format!("({abbreviated}) ** {exponent}"))?;
        let b = reg.parse_unit_expr(&format!("{name} ** {exponent}"))?;
        let actual = reg.convert(1., &a, &b)?;
        let expected = factor.powi(exponent);
        assert!(
            (actual / expected - 1.).abs() < 1e-12,
            "{abbreviated}^{exponent}: {actual}"
        );
    }
    Ok(())
}

macro_rules! check_units {
    ($prefix:expr,$symbol:expr,$factor:expr; $($unit:ident: $short:literal),+) => {$(
        #[test]
        fn $unit() -> super::PintResult<()> {
            super::verify($prefix,$symbol,$factor,stringify!($unit),$short)
        }
    )+};
}

macro_rules! decimal {
    ($($prefix:ident: $symbol:literal, $exponent:expr;)+) => {$(
        mod $prefix {
            check_units!(stringify!($prefix),$symbol,10.0_f64.powi($exponent);
                second:"s",meter:"m",gram:"g",kelvin:"K",mole:"mol",ampere:"A",
                joule:"J",pascal:"Pa",hertz:"Hz");
        }
    )+};
}

decimal! {
    quecto: "q", -30;
    ronto: "r", -27;
    yocto: "y", -24;
    zepto: "z", -21;
    atto: "a", -18;
    femto: "f", -15;
    pico: "p", -12;
    nano: "n", -9;
    micro: "μ", -6;
    milli: "m", -3;
    centi: "c", -2;
    deci: "d", -1;
    deca: "da", 1;
    hecto: "h", 2;
    kilo: "k", 3;
    mega: "M", 6;
    giga: "G", 9;
    tera: "T", 12;
    peta: "P", 15;
    exa: "E", 18;
    zetta: "Z", 21;
    yotta: "Y", 24;
    ronna: "R", 27;
    quetta: "Q", 30;
}

macro_rules! binary {
    ($($prefix:ident: $symbol:literal, $exponent:expr;)+) => {$(
        mod $prefix {
            check_units!(stringify!($prefix),$symbol,2.0_f64.powi($exponent);
                byte:"B",bit:"bit");
        }
    )+};
}

binary! {
    kibi: "Ki", 10;
    mebi: "Mi", 20;
    gibi: "Gi", 30;
    tebi: "Ti", 40;
    pebi: "Pi", 50;
    exbi: "Ei", 60;
    zebi: "Zi", 70;
    yobi: "Yi", 80;
}
