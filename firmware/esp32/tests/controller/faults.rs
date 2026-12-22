//! Stop on a failed pulse, interlock or serial link and check when recovery is allowed.
use super::{Controller, MKS, PCW, Rig, controller, profile, send};

#[test]
fn a_failed_drain_cannot_rearm_on_reset_or_unlock() {
    for yaml in [MKS, PCW] {
        for setup in ["", "M3S750\nX1\n"] {
            let mut ctrl = controller(&yaml.replace("idle_ms: 600000", "idle_ms: 255"));
            send(&mut ctrl, 0, setup);
            ctrl.device().drain_fault.set(true);
            assert!(send(&mut ctrl, 1, "\x18").starts_with("Grbl "));
            ctrl.device().assert_disarmed();
            ctrl.device().drain_fault.set(false);
            assert_eq!(
                send(&mut ctrl, 2, "$X\nM3S750\n"),
                "error:152\r\nerror:9\r\n"
            );
            ctrl.device().assert_disarmed();
        }
    }
}

#[test]
fn failed_pulse_preserves_last_confirmed_position_and_locks_out_motion() {
    let mut ctrl = controller(PCW);
    send(&mut ctrl, 0, "M3S750\nG0X1Y0\n");
    let first = ctrl.next_step_us().unwrap();
    ctrl.tick(first);
    let position = send(&mut ctrl, first, "?").to_owned();
    ctrl.device().pulse_fault.set(true);
    ctrl.tick(ctrl.next_step_us().unwrap());
    ctrl.device().assert_disarmed();
    assert_eq!(send(&mut ctrl, 30_000, "$X\n"), "error:152\r\n");
    let fault = send(&mut ctrl, 30_000, "?");
    assert!(fault.starts_with("<ConfigAlarm|") && fault.ends_with("|FS:0,0|Ov:100,100,100>\r\n"));
    assert_eq!(fault.split('|').nth(1), position.split('|').nth(1));
}

#[test]
fn failed_driver_verification_cannot_be_unlocked() {
    let mut ctrl = Controller::new(Some(&profile(PCW)), false, Rig::default());
    ctrl.device().assert_disarmed();
    for command in ["$X\n", "M3S750\n", "G0X1Y1\n", "\x18"] {
        send(&mut ctrl, 0, command);
        assert!(send(&mut ctrl, 0, "?").starts_with("<ConfigAlarm|"));
        ctrl.device().assert_disarmed();
    }
    assert!(ctrl.device().pulses.is_empty());
}

#[test]
fn rearming_after_unlock_or_idle_reset_requires_healthy_drivers() {
    for yaml in [PCW, MKS] {
        for unlock in [false, true] {
            let mut ctrl = controller(yaml);
            if unlock {
                send(&mut ctrl, 0, "X1\n\x18");
                ctrl.device().assert_disarmed();
            }
            ctrl.device().driver_fault.set(true);
            if unlock {
                assert_eq!(send(&mut ctrl, 1, "$X\n"), "error:152\r\n");
            } else {
                send(&mut ctrl, 1, "\x18");
            }
            ctrl.device().assert_disarmed();
            ctrl.device().driver_fault.set(false);
            assert_eq!(send(&mut ctrl, 2, "$X\nX1\n"), "error:152\r\nerror:9\r\n");
            assert!(send(&mut ctrl, 2, "?").starts_with("<ConfigAlarm|"));
            ctrl.device().assert_disarmed();
        }
    }
}

#[test]
fn reset_during_a_swipe_stops_motion_until_explicit_unlock() {
    let mut ctrl = controller(PCW);
    assert!(send(&mut ctrl, 0, "$GD\n").contains("27 GPIO27 O1"));
    send(&mut ctrl, 0, "M3S750\nG91G0X5Y0\n");
    ctrl.tick(10_000);
    assert_eq!(ctrl.device().pulses.len(), 1);
    send(&mut ctrl, 10_001, "\x18");
    ctrl.device().assert_disarmed();
    assert!(send(&mut ctrl, 10_001, "?").starts_with("<Alarm|"));
    send(&mut ctrl, 10_002, "G0X2Y2\nM3S750\n");
    ctrl.tick(20_000);
    assert_eq!(ctrl.device().pulses.len(), 1);
    ctrl.device().assert_disarmed();
    assert!(send(&mut ctrl, 20_001, "$X\n").ends_with("ok\r\n"));
    let pins = ctrl.device().pins;
    assert!(pins.armed && pins.idle && !pins.enabled && !pins.alarm);
    assert_eq!(pins.pwm, 0);
}

#[test]
fn gate_readback_tracks_the_hardware() {
    let mut ctrl = controller(PCW);
    send(&mut ctrl, 0, "M3S750\n");
    ctrl.device().gate_fault.set(true);
    assert!(send(&mut ctrl, 0, "$GD\n").contains("27 GPIO27 O0"));
    send(&mut ctrl, 0, "M3S750\nG0X1Y0\n");
    ctrl.tick(10_000);
    assert!(ctrl.device().pulses.is_empty());
    ctrl.device().assert_disarmed();
    assert_eq!(send(&mut ctrl, 20_000, "$X\n"), "error:9\r\n");
    ctrl.device().assert_disarmed();
    ctrl.device().gate_fault.set(false);
    assert_eq!(send(&mut ctrl, 20_001, "$X\n"), "ok\r\n");
    assert!(ctrl.device().pins.armed && !ctrl.device().pins.enabled);
}

#[test]
fn pcw_requires_a_low_gate_before_boot_unlock_and_idle_reset() {
    for event in ["boot", "unlock", "reset"] {
        let rig = Rig::default();
        rig.stuck_high.set(event == "boot");
        let mut ctrl = Controller::new(Some(&profile(PCW)), true, rig);
        if event == "unlock" {
            send(&mut ctrl, 0, "G0X1Y1\n\x18");
        }
        ctrl.device().stuck_high.set(true);
        if event == "reset" {
            send(&mut ctrl, 0, "\x18");
        }
        assert_eq!(send(&mut ctrl, 1, "$X\n"), "error:152\r\n");
        ctrl.device().stuck_high.set(false);
        assert!(send(&mut ctrl, 2, "?").starts_with("<ConfigAlarm|"));
        ctrl.device().assert_disarmed();
    }
}

#[test]
fn a_damaged_uart_line_cannot_unlock_the_controller() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        send(&mut ctrl, 0, "M3S750\nG91G1X0.");
        ctrl.link_fault();
        assert!(send(&mut ctrl, 1, "?").starts_with("<Alarm|"));
        assert_eq!(send(&mut ctrl, 2, "$X\r\n"), "error:1\r\n");
        send(&mut ctrl, 3, "M3S1000\nG0X2Y0\n");
        ctrl.device().assert_disarmed();
        assert_eq!(send(&mut ctrl, 4, "$X\n"), "ok\r\n");
        ctrl.tick(10_000);
        assert!(ctrl.device().pulses.is_empty());
    }
}

#[test]
fn unlock_cannot_straddle_an_alarm() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        send(&mut ctrl, 0, "M3S1000\n$");
        ctrl.tick(6_000_001);
        assert_eq!(
            send(&mut ctrl, 6_000_002, "X\nM3S1000\n"),
            "error:1\r\nerror:9\r\n"
        );
        ctrl.device().assert_disarmed();
        assert_eq!(send(&mut ctrl, 6_000_003, "$X\n"), "ok\r\n");
    }
}

#[test]
fn a_failed_reply_stops_motion_without_a_false_acknowledgement() {
    for yaml in [MKS, PCW] {
        for query in ["$I\n", "$/board\n", "$/interlock/arm_pin\n", "$GD\n", "?"] {
            let mut ctrl = controller(yaml);
            assert_eq!(send(&mut ctrl, 0, "M3S750\nG1X1F60\n"), "ok\r\nok\r\n");
            assert!(ctrl.device().pins.enabled);
            ctrl.device().fail_next_write.set(true);
            assert_eq!(send(&mut ctrl, 1, query), "", "{query}");
            ctrl.device().assert_disarmed();
            assert_eq!(ctrl.next_step_us(), None);
            assert!(send(&mut ctrl, 2, "?").starts_with("<Alarm|"));
        }
    }
}

#[test]
fn an_unlock_or_idle_reset_cannot_clear_the_gate_fault_it_detects() {
    for (command, response) in [("$X\n", "error:9\r\n"), ("\x18", "Grbl ")] {
        let mut ctrl = controller(PCW);
        ctrl.device().drop_next_gate_read.set(true);
        assert!(send(&mut ctrl, 0, command).starts_with(response));
        ctrl.device().assert_disarmed();
        assert!(send(&mut ctrl, 1, "?").starts_with("<Alarm|"));
        assert_eq!(send(&mut ctrl, 2, "$X\n"), "ok\r\n");
        assert!(ctrl.device().pins.armed && !ctrl.device().pins.enabled);
    }
}
