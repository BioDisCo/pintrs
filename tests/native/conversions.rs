//! Independent physical reference values, expressed in SI unless indicated.
//! Every unordered pair is its own cargo test and exercises both directions.

use std::f64::consts::PI;

use numpy::Complex64;

use super::{PintError, PintResult, UnitRegistry};

type Reference = (&'static str, f64);

const INCH: f64 = 0.0254;
const FOOT: f64 = 12.0 * INCH;
const MILE: f64 = 5280.0 * FOOT;
const SURVEY_FOOT: f64 = 1200.0 / 3937.0;
const POUND: f64 = 0.453_592_37;
const GRAVITY: f64 = 9.80665;
const GALLON: f64 = 231.0 * INCH * INCH * INCH;
const DAY: f64 = 86400.0;
const YEAR: f64 = 365.25 * DAY;
const LIGHT_SPEED: f64 = 299_792_458.0;
const CHARGE: f64 = 1.602_176_634e-19;

#[track_caller]
fn relative(actual: f64, expected: f64) {
    // An absolute tolerance could incorrectly accept zero for subatomic units.
    assert!(
        expected.is_finite() && (actual - expected).abs() <= 2e-12 * expected.abs(),
        "expected {expected:e}, got {actual:e}"
    );
}

fn linear(a: Reference, b: Reference) -> PintResult<()> {
    let mut reg = UnitRegistry::new()?;
    for ((src, sf), (dst, df)) in [(a, b), (b, a)] {
        let u = reg.parse_unit_expr(src)?;
        let v = reg.parse_unit_expr(dst)?;
        assert_eq!(reg.get_dimensionality(&u)?, reg.get_dimensionality(&v)?);
        let (factor, roots) = reg.get_root_units(&u)?;
        relative(factor, sf);
        relative(reg.get_root_units(&roots)?.0, 1.0);
        relative(reg.get_conversion_factor(&u, &v)?, sf / df);
        let plan = reg.prepare_conversion(&u, &v)?;
        for x in [-12.5, 0.0, 1.0, 0.03125, 1e6] {
            let expected = (x * sf) / df;
            let y = reg.convert(x, &u, &v)?;
            relative(y, expected);
            relative(reg.convert(y, &v, &u)?, x);
            relative(plan.apply(x), expected);
            relative(reg.reference_value(x, &u)?, x * sf);
        }
        let z = plan.apply_complex(Complex64::new(-3.0, 7.5));
        relative(z.re, -3.0 * sf / df);
        relative(z.im, 7.5 * sf / df);
    }
    Ok(())
}

fn incompatible(a: &str, b: &str) -> PintResult<()> {
    let mut reg = UnitRegistry::new()?;
    for (src, dst) in [(a, b), (b, a)] {
        let u = reg.parse_unit_expr(src)?;
        let v = reg.parse_unit_expr(dst)?;
        let left = reg.get_dimensionality(&u)?;
        let right = reg.get_dimensionality(&v)?;
        assert_ne!(left, right);
        let err = reg
            .convert(0.0, &u, &v)
            .expect_err("incompatible dimensions");
        let PintError::DimensionalityError {
            src_dim, dst_dim, ..
        } = *err
        else {
            panic!("unexpected error {err}")
        };
        assert_eq!(src_dim.as_ref(), Some(&left));
        assert_eq!(dst_dim.as_ref(), Some(&right));
        assert!(reg.get_conversion_factor(&u, &v).is_err());
        assert!(reg.prepare_conversion(&u, &v).is_err());
    }
    Ok(())
}

macro_rules! pairs {
    ($check:ident; $first:ident: $a:expr, $($other:ident: $b:expr),+ $(,)?) => {
        mod $first {
            use super::*;
            $(
                #[test]
                fn $other() -> PintResult<()> {
                    $check($a, $b)
                }
            )+
        }
        pairs!($check; $($other: $b),+);
    };
    ($check:ident; $last:ident: $a:expr) => {};
}

macro_rules! family {
    ($name:ident, $check:ident; $($cases:tt)*) => {
        mod $name {
            use super::*;
            pairs!($check; $($cases)*);
        }
    };
}

family!(length, linear;
    meter: ("m", 1.0),
    kilometer: ("km", 1000.0),
    centimeter: ("centimeter", 0.01),
    millimeter: ("mm", 1e-3),
    micrometer: ("µm", 1e-6),
    nanometer: ("nm", 1e-9),
    angstrom: ("Å", 1e-10),
    fermi: ("fermi", 1e-15),
    inch: ("inch", INCH),
    foot: ("ft", FOOT),
    yard: ("yd", 3.0 * FOOT),
    mile: ("mile", MILE),
    hand: ("hand", 4.0 * INCH),
    thou: ("thou", INCH / 1000.0),
    nautical_mile: ("nmi", 1852.0),
    survey_foot: ("survey_foot", SURVEY_FOOT),
    survey_mile: ("survey_mile", 5280.0 * SURVEY_FOOT),
    chain: ("chain", 66.0 * SURVEY_FOOT),
    rod: ("rod", 16.5 * SURVEY_FOOT),
    fathom: ("fathom", 6.0 * SURVEY_FOOT),
    furlong: ("furlong", 660.0 * SURVEY_FOOT),
    astronomical_unit: ("au", 149_597_870_700.0),
    light_year: ("light_year", YEAR * LIGHT_SPEED),
);

family!(time, linear;
    second: ("s", 1.0),
    millisecond: ("ms", 1e-3),
    microsecond: ("μs", 1e-6),
    nanosecond: ("ns", 1e-9),
    picosecond: ("ps", 1e-12),
    shake: ("shake", 1e-8),
    svedberg: ("svedberg", 1e-13),
    minute: ("min", 60.0),
    hour: ("h", 3600.0),
    day: ("day", DAY),
    week: ("week", 7.0 * DAY),
    fortnight: ("fortnight", 14.0 * DAY),
    month: ("month", YEAR / 12.0),
    year: ("year", YEAR),
    leap_year: ("leap_year", 366.0 * DAY),
    common_year: ("common_year", 365.0 * DAY),
    gregorian_year: ("gregorian_year", 365.2425 * DAY),
    century: ("century", 100.0 * YEAR),
    millennium: ("millennium", 1000.0 * YEAR),
);

family!(mass, linear;
    kilogram: ("kg", 1.0),
    gram: ("g", 1e-3),
    milligram: ("mg", 1e-6),
    microgram: ("ug", 1e-9),
    nanogram: ("ng", 1e-12),
    tonne: ("tonne", 1e3),
    carat: ("carat", 0.0002),
    grain: ("grain", POUND / 7000.0),
    ounce: ("oz", POUND / 16.0),
    troy_ounce: ("troy_ounce", POUND * 480.0 / 7000.0),
    dram: ("dram", POUND / 256.0),
    pound: ("lb", POUND),
    stone: ("stone", 14.0 * POUND),
    slug: ("slug", GRAVITY * POUND / FOOT),
    hundredweight: ("hundredweight", 100.0 * POUND),
    short_ton: ("ton", 2000.0 * POUND),
    long_ton: ("long_ton", 2240.0 * POUND),
);

family!(volume, linear;
    cubic_meter: ("m^3", 1.0),
    cubic_centimeter: ("cm**3", 1e-6),
    cubic_millimeter: ("mm^3", 1e-9),
    liter: ("L", 1e-3),
    deciliter: ("dL", 1e-4),
    microliter: ("μL", 1e-9),
    nanoliter: ("nL", 1e-12),
    cubic_inch: ("cubic_inch", INCH.powi(3)),
    cubic_foot: ("ft ** 3", FOOT.powi(3)),
    gallon: ("gal", GALLON),
    quart: ("quart", GALLON / 4.0),
    pint: ("pint", GALLON / 8.0),
    cup: ("cup", GALLON / 16.0),
    fluid_ounce: ("fluid_ounce", GALLON / 128.0),
    tablespoon: ("tablespoon", GALLON / 256.0),
    teaspoon: ("teaspoon", GALLON / 768.0),
    oil_barrel: ("oil_barrel", GALLON * 42.0),
    imperial_gallon: ("imperial_gallon", 0.00454609),
    imperial_pint: ("imperial_pint", 0.00454609 / 8.0),
);

family!(area, linear;
    square_meter: ("m^2", 1.0),
    hectare: ("ha", 10000.0),
    are: ("are", 100.0),
    square_kilometer: ("km**2", 1e6),
    square_centimeter: ("cm ** 2", 1e-4),
    square_millimeter: ("mm^2", 1e-6),
    square_inch: ("inch**2", INCH.powi(2)),
    square_foot: ("ft^2", FOOT.powi(2)),
    square_mile: ("mile ^ 2", MILE.powi(2)),
    acre: ("acre", 43560.0 * SURVEY_FOOT.powi(2)),
    barn: ("barn", 1e-28),
);

family!(speed, linear;
    meter_per_second: ("m / s", 1.0),
    mile_per_hour: ("mph", MILE / 3600.0),
    kilometer_per_hour: ("kph", 1.0 / 3.6),
    knot: ("kn", 1852.0 / 3600.0),
    kilometer_per_second: ("kps", 1000.0),
    foot_per_second: ("fps", FOOT),
    light_speed: ("speed_of_light", LIGHT_SPEED),
    centimeter_per_minute: ("cm/min", 0.01 / 60.0),
    furlong_per_fortnight: ("furlong/fortnight", 660.0 * SURVEY_FOOT / (14.0 * DAY)),
    inverse_pace: ("(min/km)**-1", 1000.0 / 60.0),
);

family!(energy, linear;
    joule: ("J", 1.0),
    kilojoule: ("kJ", 1e3),
    erg: ("erg", 1e-7),
    kilowatt_hour: ("kWh", 3.6e6),
    watt_hour: ("Wh", 3600.0),
    calorie: ("cal", 4.184),
    kilocalorie: ("kcal", 4184.0),
    international_calorie: ("cal_it", 4.1868),
    btu: ("Btu", 1055.056),
    electron_volt: ("eV", CHARGE),
    megaelectron_volt: ("MeV", 1e6 * CHARGE),
    foot_pound: ("foot_pound", FOOT * POUND * GRAVITY),
    atmosphere_liter: ("atm_l", 101.325),
    tonne_tnt: ("ton_TNT", 4.184e9),
    derived: ("kg * (m / s)^2", 1.0),
);

family!(pressure, linear;
    pascal: ("Pa", 1.0),
    kilopascal: ("kPa", 1000.0),
    megapascal: ("MPa", 1e6),
    bar: ("bar", 1e5),
    millibar: ("mbar", 100.0),
    atmosphere: ("atm", 101325.0),
    torr: ("torr", 101325.0 / 760.0),
    barye: ("barye", 0.1),
    technical_atmosphere: ("technical_atmosphere", 1e4 * GRAVITY),
    psi: ("psi", POUND * GRAVITY / INCH.powi(2)),
    derived: ("N / (cm ** 2)", 1e4),
);

family!(force, linear;
    newton: ("N", 1.0),
    dyne: ("dyn", 1e-5),
    kilogram_force: ("kgf", GRAVITY),
    pound_force: ("lbf", GRAVITY * POUND),
    gram_force: ("gf", GRAVITY / 1000.0),
    derived: ("kg*m/s^2", 1.0),
    pressure_area: ("kPa * cm**2", 0.1),
);

family!(power, linear;
    watt: ("W", 1.0),
    microwatt: ("uW", 1e-6),
    milliwatt: ("mW", 1e-3),
    kilowatt: ("kW", 1000.0),
    megawatt: ("MW", 1e6),
    horsepower: ("hp", 550.0 * FOOT * POUND * GRAVITY),
    metric_horsepower: ("metric_horsepower", 75.0 * GRAVITY),
    electrical_horsepower: ("electrical_horsepower", 746.0),
    derived: ("V * mA", 0.001),
    energy_rate: ("cal / min", 4.184 / 60.0),
);

family!(angle, linear;
    radian: ("rad", 1.0),
    degree: ("deg", PI / 180.0),
    revolution: ("turn", 2.0 * PI),
    grade: ("grad", PI / 200.0),
    arcminute: ("arcmin", PI / 10800.0),
    arcsecond: ("arcsec", PI / 648000.0),
    milliarcsecond: ("mas", PI / 648e6),
    mil: ("mil", PI / 32000.0),
);

family!(information, linear;
    bit: ("bit", 1.0),
    byte: ("B", 8.0),
    kilobit: ("kbit", 1000.0),
    kibibit: ("Kibit", 1024.0),
    kilobyte: ("kB", 8000.0),
    kibibyte: ("KiB", 8192.0),
    megabyte: ("MB", 8e6),
    mebibyte: ("MiB", 8.0 * 2.0_f64.powi(20)),
    gigabyte: ("GB", 8e9),
    gibibyte: ("GiB", 8.0 * 2.0_f64.powi(30)),
    terabyte: ("TB", 8e12),
    tebibyte: ("TiB", 8.0 * 2.0_f64.powi(40)),
);

family!(concentration, linear;
    si: ("mol/m^3", 1.0),
    molar: ("molar", 1000.0),
    micromolar: ("micromolar", 1e-3),
    nanomolar: ("nanomolar", 1e-6),
    micromole_per_ml: ("umol / ml", 1.0),
    mol_per_ml: ("mol / ml", 1e6),
    mmol_per_liter: ("mmol / liter", 1.0),
);

family!(frequency, linear;
    hertz: ("Hz", 1.0),
    kilohertz: ("kHz", 1000.0),
    megahertz: ("MHz", 1e6),
    per_minute: ("1 / minute", 1.0 / 60.0),
    per_day: ("day^-1", 1.0 / DAY),
    curie: ("Ci", 3.7e10),
    rutherford: ("Rd", 1e6),
);

family!(charge, linear;
    coulomb: ("C", 1.0),
    ampere_hour: ("Ah", 3600.0),
    milliampere_hour: ("mAh", 3.6),
    elementary_charge: ("elementary_charge", CHARGE),
    microcoulomb: ("uC", 1e-6),
    capacitance_voltage: ("mF * kV", 1.0),
);

family!(incompatible_dimensions, incompatible;
    length: "m", time: "s", mass: "kg", current: "A", luminous_intensity: "cd",
    substance: "mol", temperature: "degF", ratio: "dB", area: "cm^2", volume: "L",
    speed: "km/hour", acceleration: "m / s ** 2", force: "N", energy: "kWh",
    pressure: "bar", power: "dBm", frequency: "Hz", charge: "C", potential: "V",
    resistance: "ohm", concentration: "mol / L", density: "kg/m^3", viscosity: "Pa*s",
);
