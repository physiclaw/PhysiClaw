extern crate std;
use super::*;
use crate::fixtures::{MKS, PCW};
use std::format;

const SOLENOID: &str = "solenoid:\n  max_strike_ms: 6000\n  max_contact_ms: 30000";
const IDLE: &str = "idle_ms: 600000";

#[test]
fn both_profiles_use_the_same_gantry() {
    for yaml in [PCW, MKS] {
        let config = parse(yaml).unwrap();
        assert_eq!(config.motion.kinematics, Kinematics::CoreXY);
        assert_eq!(config.motion.steps_per_mm, [80.0; 2]);
        assert_eq!(config.motion.max_rate, [10000.0; 2]);
        assert_eq!(config.motion.acceleration, [1000.0; 2]);
        assert_eq!(config.invert_dir, [true; 2]);
        assert_eq!(config.idle_ms, 600_000);
        assert_eq!((config.pulse_us(), config.dir_delay_us()), (4, 1));
        assert_eq!(config.pwm_hz(), 1000);
        assert_eq!(config.pwm_pin, 32);
    }
}

#[test]
fn interlock_is_required_for_rmt_and_optional_for_static_stepping() {
    let section = "interlock:\n  arm_pin: gpio.27\n  idle_pin: gpio.18\n  alarm_pin: gpio.19";
    let expected = Some(Interlock {
        arm: 27,
        idle: 18,
        alarm: 19,
    });
    assert_eq!(parse(PCW).unwrap().interlock, expected);
    assert_eq!(
        parse(&PCW.replace(section, "")),
        Err(Error::Missing("interlock"))
    );
    assert_eq!(parse(MKS).unwrap().interlock, None);
    let gated = format!("{MKS}\n{section}");
    assert_eq!(parse(&gated).unwrap().interlock, expected);

    for yaml in [PCW, &gated] {
        for field in ["arm_pin", "idle_pin", "alarm_pin"] {
            let missing = yaml.replace(field, "unknown_pin");
            let error = crate::STARTUP_PINS.parse_for_boot(&missing).unwrap_err();
            assert_eq!(error.reason, Error::Missing(field));
            assert!(error.disable_only.is_none());
        }
        assert_eq!(
            parse(&yaml.replace("gpio.19", "gpio.18")),
            Err(Error::PinConflict)
        );
        assert_eq!(
            parse(&yaml.replace("interlock:", "interlock:\n  extra_pin: gpio.33")),
            Err(Error::Unexpected)
        );
    }
}

#[test]
fn coil_limits_are_optional_and_independent() {
    for yaml in [MKS, PCW] {
        assert!(yaml.contains(SOLENOID));
        let defaults = parse(yaml).unwrap();
        assert_eq!(defaults.coil.max_strike_ms, 6_000);
        assert_eq!(defaults.coil.max_contact_ms, 30_000);
        for empty in ["", "solenoid:", "solenoid:\n  # use defaults"] {
            assert_eq!(parse(&yaml.replace(SOLENOID, empty)).unwrap(), defaults);
        }
        for (settings, strike, contact) in [
            ("max_strike_ms: 1", 1, 30_000),
            ("max_contact_ms: 255", 6_000, 255),
            (
                "max_contact_ms: 4294967295\n  max_strike_ms: 7000",
                7_000,
                u32::MAX,
            ),
        ] {
            let text = yaml.replace(SOLENOID, &format!("solenoid:\n  {settings} # limits"));
            let limits = parse(&text).unwrap().coil;
            assert_eq!(
                (limits.max_strike_ms, limits.max_contact_ms),
                (strike, contact)
            );
        }
    }
}

#[test]
fn invalid_coil_limits_never_fall_back_to_defaults() {
    for yaml in [PCW, MKS] {
        for key in ["max_strike_ms", "max_contact_ms"] {
            for value in ["", "0", "-1", "1.5", "10ms", "4294967296"] {
                let text = yaml.replace(SOLENOID, &format!("solenoid:\n  {key}: {value}"));
                let error = StartupPins::default().parse_for_boot(&text).unwrap_err();
                assert_eq!(error.reason, Error::Value(key));
                assert_eq!(error.disable_only.is_some(), yaml == MKS);
            }
        }
        for bad in [
            "max_strike_ms",
            "max_contact_ms: 1\n  max_contact_ms: 2",
            "max_strike_ms: 1\n  max_strke_ms: 2",
        ] {
            let text = yaml.replace(SOLENOID, &format!("solenoid:\n  {bad}"));
            let error = StartupPins::default().parse_for_boot(&text).unwrap_err();
            assert_eq!(error.disable_only.is_some(), yaml == MKS);
        }
        for bad in [
            "solenoid: false",
            "solenoid:\nsolenoid:",
            "max_strike_ms: 100",
        ] {
            assert!(parse(&yaml.replace(SOLENOID, bad)).is_err(), "{bad}");
        }
    }
}

#[test]
fn cartesian_allows_independent_axis_calibration_on_either_engine() {
    for yaml in [MKS, PCW] {
        let unequal = yaml.replacen("steps_per_mm: 80.0", "steps_per_mm: 40.0", 1);
        assert_eq!(parse(&unequal), Err(Error::MismatchedAxes));
        let explicit = unequal
            .replace("    x_scaler: 1.0\n", "")
            .replace("CoreXY:", "Cartesian:");
        let implicit = explicit.replace("kinematics:\n  Cartesian:\n", "");
        let parsed = parse(&explicit).unwrap();
        assert_eq!(parsed.motion.kinematics, Kinematics::Cartesian);
        assert_eq!(parsed.motion.steps_per_mm, [40.0, 80.0]);
        assert_eq!(parse(&implicit).unwrap(), parsed);
        for steps in ["40.0", "80.0"] {
            let too_fast = explicit.replace(&format!("steps_per_mm: {steps}"), "steps_per_mm: 81");
            assert_eq!(parse(&too_fast), Err(Error::Value("max_rate_mm_per_min")));
        }
    }
}

#[test]
fn explicit_kinematics_selects_exactly_one_supported_system() {
    for system in [
        "",
        "Cartesan:",
        "Cartesian: ''",
        "Cartesian: true",
        "Cartesian:\n    x_scaler: 1.0",
        "Cartesian:\n  CoreXY:",
        "CoreXY:\n  Cartesian:",
        "Cartesian:\n  'Cartesian':",
    ] {
        assert!(parse(&MKS.replace("CoreXY:", system)).is_err(), "{system}");
    }
}

#[test]
fn scalar_quotes_preserve_hashes_and_strip_only_real_comments() {
    for yaml in [MKS, PCW] {
        let mut expected = parse(yaml).unwrap();
        let edited = yaml
            .replace(
                &format!("board: {}", expected.label),
                "board: \"Rig #2\"  # bench",
            )
            .replace("stepping:", "'stepping': # timings")
            .replace(IDLE, "\"idle_ms\" : '600000' # ms")
            .replace("gpio.32", "\"gpio.32\"")
            .replace("arm_pin: gpio.27", "arm_pin: 'gpio.27' # arm");
        expected.label = Label::read("Rig #2").unwrap();
        assert_eq!(parse(&edited).unwrap(), expected);
        expected.label = Label::read("Rig#2").unwrap();
        assert_eq!(
            parse(&edited.replace("\"Rig #2\"", "Rig#2")).unwrap(),
            expected
        );
    }
}

#[test]
fn quoting_neither_hides_duplicates_nor_enables_unknown_settings() {
    for yaml in [MKS, PCW] {
        let duplicate = yaml.replace(IDLE, "idle_ms: 10\n  'idle_ms': 0");
        assert_eq!(parse(&duplicate), Err(Error::Unexpected));
        let extra = format!("{yaml}\n\"other: # key\": 1");
        assert_eq!(parse(&extra), Err(Error::Unexpected));
        let broken = yaml.replace("stepping:", "'stepping' other:");
        assert_eq!(parse(&broken), Err(Error::Syntax));
    }
}

#[test]
fn ambiguous_or_corrupt_wiring_is_rejected_before_gpio_setup() {
    for yaml in [MKS, PCW] {
        for text in [
            yaml.replace("gpio.32", "'gpio.32 # missing quote"),
            yaml.replace("gpio.32", "\"gpio.32\" gpio.33"),
            yaml.replace("gpio.32", "'gpio.32'#bad"),
            yaml.replace("name: PhysiClaw", "name: PhysiClaw\0"),
            format!("{yaml}\n# broken\x18comment"),
        ] {
            let error = StartupPins::default().parse_for_boot(&text).unwrap_err();
            assert_eq!(error.reason, Error::Syntax);
            assert!(error.disable_only.is_none());
        }
    }
}

#[test]
fn idle_ms_defaults_to_255_and_accepts_the_full_u32_range() {
    for yaml in [MKS, PCW] {
        let omitted = yaml.replace(IDLE, "");
        assert_eq!(parse(&omitted).unwrap().idle_ms, 255);
        for (value, expected) in [
            ("254.49", 254),
            ("254.5", 255),
            ("255.5", 256),
            ("+60001", 60_001),
            ("1e6", 1_000_000),
            ("10000000", 10_000_000),
            ("10000001", 10_000_001),
            ("16777217.0", 16_777_217),
            ("8.64e7", 86_400_000),
            ("4294967294.5", u32::MAX),
            ("4294967295", u32::MAX),
            ("4294967295.0", u32::MAX),
            ("4.294967295e9", u32::MAX),
        ] {
            let edited = yaml.replace(IDLE, &format!("idle_ms: {value}"));
            assert_eq!(parse(&edited).unwrap().idle_ms, expected, "{value}");
        }
        for value in [
            "",
            "-1",
            "-0.25",
            "-1e-999",
            "255ms",
            "NaN",
            "inf",
            "1e99",
            "4294967296",
            "4294967295.5",
            "4.294967296e9",
            "4294967551",
        ] {
            let edited = yaml.replace(IDLE, &format!("idle_ms: {value}"));
            assert_eq!(parse(&edited), Err(Error::Value("idle_ms")), "{value}");
        }
    }
}

#[test]
fn shared_enable_accepts_only_the_default_axis_idle_policy() {
    for yaml in [MKS, PCW] {
        let explicit = yaml.replace(
            "soft_limits: false",
            "soft_limits: false\n    idle_disable: true",
        );
        assert_eq!(parse(&explicit).unwrap(), parse(yaml).unwrap());
        assert!(parse(&explicit.replace("idle_disable: true", "idle_disable: false")).is_err());
    }
}

#[test]
fn edits_are_read_by_path() {
    let text = PCW
        .replace("80.0", "40.0")
        .replace("microsteps: 16", "microsteps: 8")
        .replacen("10000.0", "7000", 1)
        .replacen("1000.0", "600.5", 1)
        .replacen("0.400", "0.300", 1)
        .replace("gpio.22:low", "gpio.22:high")
        .replace(
            "  pulse_us: 4\n  dir_delay_us: 1",
            "  dir_delay_us: 3\n  # Delay\n  pulse_us: 6",
        )
        .replace(IDLE, "idle_ms: 0")
        .replace("pwm_hz: 1000", "pwm_hz:  2000  # Coil")
        .replace('\n', "\r\n");
    let config = parse(&text).unwrap();
    assert_eq!(config.motion.steps_per_mm, [40.0; 2]);
    assert_eq!(config.motion.max_rate, [7000.0, 10000.0]);
    assert_eq!(config.motion.acceleration, [600.5, 1000.0]);
    assert_eq!(config.invert_dir, [true, false]);
    assert_eq!((config.pulse_us(), config.dir_delay_us()), (6, 3));
    assert_eq!((config.idle_ms, config.pwm_hz()), (0, 2000));
    let Engine::Rmt(rmt) = config.engine else {
        panic!()
    };
    let [a, b] = rmt.drivers;
    assert_eq!((a.run_amps, b.run_amps, a.microsteps), (0.3, 0.4, 8));

    let mks = parse(&MKS.replace("I2SO.2:low", "I2SO.2")).unwrap();
    assert_eq!(mks.invert_dir, [false, true]);
}

#[test]
fn malformed_unsafe_and_unsupported_changes_are_rejected() {
    for (profile, from, to) in [
        (MKS, "I2SO.5", "I2SO.1"),
        (MKS, "engine: I2S_STATIC", "engine: I2S_STREAM"),
        (MKS, "hard_limits: false", ""),
        (MKS, "pwm:", "pwm:\n  unknown: 0"),
        (MKS, "pwm:", "pwm:\n  pwm_hz: 1000"),
        (MKS, "pwm:", " pwm:"),
        (MKS, "output_pin: gpio.32", ""),
        (MKS, "pwm_hz: 1000", ""),
        (MKS, "CoreXY:", "CoreXY:\n    x_scaler: 2"),
        (MKS, IDLE, "idle_ms: 10\n  idle_ms: 255"),
        (MKS, "dir_delay_us: 1", "dir_delay_us: 0"),
        (MKS, "pulse_us: 4", "pulse_us: 11"),
        (MKS, "pulse_us: 4", "pulse_us:4"),
        (MKS, "pwm_hz: 1000", "pwm_hz: 99"),
        (MKS, "1000.0", "NaN"),
        (MKS, "1000.0", "0.0001"),
        (MKS, "10000.0", "0.1"),
        (PCW, "gpio.27", "gpio.28"),
        (PCW, "gpio.26:low", "gpio.26:other"),
        (PCW, "addr: 1", "addr: 0"),
        (PCW, "0.400", "0.401"),
        (PCW, "0.150", "0.45"),
        (PCW, "0.150", "0.049"),
        (PCW, "0.150", "0"),
        (PCW, "microsteps: 16", "microsteps: 32"),
        (PCW, "80.0", "40.0"),
    ] {
        let changed = profile.replacen(from, to, 1);
        assert!(parse(&changed).is_err(), "{from} -> {to}");
    }
    assert!(parse(&PCW.replace("microsteps: 16", "microsteps: 12")).is_err());
    assert!(parse(&PCW.replace("80.0", "160.0")).is_err());
    assert!(parse(&PCW.replace("80.0", "0.5")).is_err());
    let slow = MKS.replace("10000.0", "1").replace("1000.0", "0.001");
    assert!(parse(&slow.replace("80.0", "100000")).is_ok());
    assert!(parse(&slow.replace("80.0", "100001")).is_err());
}

#[test]
fn configured_wiring_is_preserved() {
    let edited = PCW
        .replace("gpio.32", "gpio.33")
        .replace("gpio.25", "gpio.23")
        .replace("gpio.16", "gpio.14")
        .replace("addr: 0", "addr: 3");
    let cfg = parse(&edited).unwrap();
    let Engine::Rmt(motors) = cfg.engine else {
        panic!()
    };
    assert_eq!(cfg.pwm_pin, 33);
    assert_eq!(motors.step, [23, 21]);
    assert_eq!((motors.tx, motors.rx), (17, 14));
    assert_eq!(motors.drivers.map(|d| d.address), [3, 1]);
    let cfg = parse(
        &MKS.replace("gpio.21", "gpio.23")
            .replace("I2SO.5", "I2SO.7"),
    )
    .unwrap();
    let Engine::I2sStatic(bus) = cfg.engine else {
        panic!()
    };
    assert_eq!(bus.step, [1, 7]);
    assert_eq!(bus.data, 23);
}

#[test]
fn pin_collisions_and_mixed_topologies_are_rejected() {
    for (yaml, from, to) in [
        (PCW, "gpio.32", "gpio.27"),
        (PCW, "gpio.22", "gpio.16"),
        (PCW, "gpio.18", "gpio.13"),
        (PCW, "gpio.19", "gpio.3"),
        (PCW, "gpio.25", "gpio.9"),
        (PCW, "gpio.27", "gpio.34"),
        (PCW, "interlock:", "other:"),
        (PCW, "tmc_2209:", "stepstick:"),
        (PCW, "engine: RMT", "engine: I2S_STATIC"),
        (MKS, "engine: I2S_STATIC", "engine: RMT"),
        (MKS, "I2SO.2", "I2SO.0"),
        (MKS, "I2SO.5", "I2SO.8"),
        (MKS, "I2SO.1", "gpio.23"),
        (MKS, "gpio.16", "gpio.32"),
        (MKS, "MKS-DLC32 V2.1", "bad\x18label"),
        (MKS, "MKS-DLC32 V2.1", ""),
    ] {
        let text = yaml.replacen(from, to, 1);
        assert!(
            matches!(
                StartupPins::default().parse_for_boot(&text),
                Err(BootError {
                    disable_only: None,
                    ..
                })
            ),
            "{from} -> {to}"
        );
    }
}

#[test]
fn a_bad_rate_still_allows_only_the_configured_disable() {
    let text = MKS.replace("I2SO.0", "I2SO.7").replace("80.0", "0.0");
    let bus = StartupPins::default()
        .parse_for_boot(&text)
        .unwrap_err()
        .disable_only
        .expect("validated disable wiring");
    assert_eq!(bus.disable, 7);
}

#[test]
fn protected_outputs_cannot_be_repurposed_by_a_replacement_filesystem() {
    let startup = crate::STARTUP_PINS;
    for text in [MKS, PCW, &PCW.replace("gpio.27", "gpio.33")] {
        assert_eq!(startup.parse(text).unwrap(), parse(text).unwrap());
    }
    for text in [
        MKS.replace("gpio.16", "gpio.27"),
        PCW.replace("gpio.32", "gpio.33")
            .replace("gpio.13", "gpio.32"),
        PCW.replace("gpio.32", "gpio.27")
            .replace("arm_pin: gpio.27", "arm_pin: gpio.32"),
    ] {
        // Each assignment is legal on its own. With shared startup pins even
        // a disable-only shift write would toggle the wrong output.
        assert!(parse(&text).is_ok());
        for profile in [&text, &text.replace("pulse_us: 4", "pulse_us: 0")] {
            assert!(matches!(
                startup.parse_for_boot(profile),
                Err(BootError {
                    reason: Error::PinConflict,
                    disable_only: None
                })
            ));
        }
    }
}
