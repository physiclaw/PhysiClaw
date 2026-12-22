//! Load the installed profile and verify startup behavior on invalid flash.
use super::{Controller, MKS, PCW, Rig, STARTUP_PINS, boot_image, config, profile, send, storage};
use std::error::Error;

#[test]
fn littlefs_boot_accepts_lf_and_crlf_profiles() {
    for yaml in [MKS, PCW] {
        let expected = profile(yaml);
        let crlf = yaml.replace('\n', "\r\n");
        assert_eq!(boot_image(Some(yaml.as_bytes())).unwrap(), expected);
        assert_eq!(boot_image(Some(crlf.as_bytes())).unwrap(), expected);
    }
}

#[test]
fn boot_errors_preserve_the_invalid_setting_for_both_engines() {
    for yaml in [MKS, PCW] {
        let invalid = yaml.replace("pwm_hz: 1000", "pwm_hz: 0");
        let error = boot_image(Some(invalid.as_bytes())).unwrap_err();
        assert_eq!(
            error.source().unwrap().downcast_ref::<config::Error>(),
            Some(&config::Error::Value("pwm_hz"))
        );
    }
}

#[test]
fn littlefs_rejects_an_oversized_file_even_when_the_prefix_is_valid() {
    for yaml in [MKS, PCW] {
        let mut file = format!("{yaml}\n#").into_bytes();
        file.resize(config::MAX_CONFIG_BYTES, b'x');
        assert_eq!(boot_image(Some(&file)).unwrap(), profile(yaml));
        file.push(b'\n');
        assert!(matches!(
            boot_image(Some(&file)),
            Err(storage::LoadError::Filesystem(
                littlefs_rust::Error::NoSpace
            ))
        ));
    }
}

#[test]
fn only_validated_shift_register_wiring_allows_a_disable_write_on_boot_failure() {
    let bad_tuning = MKS.replace("pulse_us: 4", "pulse_us: 0");
    let bad_motion = MKS.replace("CoreXY:", "CoreYX:");
    let bad_kinematics = MKS.replace("kinematics:\n  CoreXY:", "kinematics: CoreXY");
    let bad_solenoid = MKS.replace("solenoid:", "solenoid: false");
    for text in [
        &bad_tuning,
        &bad_motion,
        &bad_kinematics,
        &bad_solenoid,
        &MKS.replace("CoreXY:", "CoreXY:\n    x_scaler: 2"),
    ] {
        assert!(matches!(
            boot_image(Some(text.as_bytes())),
            Err(storage::LoadError::DisableOnly(_, _))
        ));
    }
    for text in [
        PCW.replace("pulse_us: 4", "pulse_us: 0"),
        PCW.replace("CoreXY:", "CoreYX:"),
        bad_motion.replace("gpio.16", "gpio.17"),
        bad_kinematics.replace("I2SO.0", "I2SO.1"),
        bad_solenoid.replace("gpio.21", "gpio.32"),
        MKS.replace("gpio.16", "gpio.17"),
        MKS.replace("I2SO.0", "I2SO.1"),
        MKS.replace("engine: I2S_STATIC", "engine: RMT"),
        MKS.replace("gpio.21", "gpio.32"),
        bad_tuning + "\nboard: PCW-MC-01 v1.0\n",
    ] {
        assert!(matches!(
            boot_image(Some(text.as_bytes())),
            Err(storage::LoadError::Profile(_))
        ));
    }
}

#[test]
fn flash_calibration_controls_real_step_counts() {
    for text in [PCW, MKS] {
        let calibrated = text.replace("steps_per_mm: 80.0", "steps_per_mm: 40.0");
        let config = boot_image(Some(calibrated.as_bytes())).unwrap();
        assert_eq!(config.label, profile(text).label);
        let mut ctrl = Controller::new(Some(&config), true, Rig::default());
        assert_eq!(send(&mut ctrl, 0, "$10=0\n"), "ok\r\n");
        assert_eq!(send(&mut ctrl, 0, "G0 X1 Y0\n"), "ok\r\n");
        for _ in 0..40 {
            ctrl.tick(ctrl.next_step_us().unwrap());
        }
        assert_eq!(ctrl.next_step_us(), None);
        assert_eq!(ctrl.device().pulses, [([1, 1], 0); 40]);
        assert!(send(&mut ctrl, 500_000, "?").contains("WPos:1.000,0.000"));
    }
}

#[test]
fn unreadable_missing_or_invalid_config_cannot_arm() {
    assert!(storage::load(STARTUP_PINS, |_, _| false).is_err());
    assert!(
        storage::load(STARTUP_PINS, |_, buf| {
            buf.fill(0xff);
            true
        })
        .is_err()
    );
    for file in [
        None,
        Some(&[0xff; 1024][..]),
        Some(&[b'#'; config::MAX_CONFIG_BYTES + 1]),
        Some(&b"board: PCW-MC-01 v1.0"[..]),
    ] {
        let config = boot_image(file).ok();
        assert!(config.is_none());
        let mut ctrl = Controller::new(config.as_ref(), true, Rig::default());
        send(&mut ctrl, 0, "\x18$X\nM3S1000\nG0X1Y1\n");
        assert!(send(&mut ctrl, 50_000, "?").starts_with("<ConfigAlarm|"));
        ctrl.device().assert_disarmed();
        assert!(ctrl.device().pulses.is_empty());
    }
}
