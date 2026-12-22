//! Check acknowledgement timing, modal state and status reports over the serial interface.
use super::{Controller, MKS, PCW, Rig, controller, profile, send};

#[test]
fn a_fragmented_command_cannot_cross_a_pending_acknowledgement() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        assert_eq!(send(&mut ctrl, 0, "G4P0.05\r"), "");
        assert!(send(&mut ctrl, 1, "\n?").starts_with("<Run|"));
        assert_eq!(send(&mut ctrl, 2, "M3S1000"), "ALARM:3\r\n");
        assert_eq!(send(&mut ctrl, 50_000, ""), "");
        assert_eq!(send(&mut ctrl, 50_001, "\n"), "error:1\r\n");
        ctrl.device().assert_disarmed();
        assert_eq!(send(&mut ctrl, 50_002, "$X\n"), "ok\r\n");
    }
}

#[test]
fn a_partial_stop_cancels_a_strike_waiting_for_motion() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        assert_eq!(send(&mut ctrl, 0, "X0.0125\nM3S1000\n"), "ok\r\n");
        let due = ctrl.next_step_us().unwrap();
        assert_eq!(send(&mut ctrl, due - 1, "M"), "ALARM:3\r\n");
        assert_eq!(send(&mut ctrl, due, "5\n"), "error:1\r\n");
        assert!(ctrl.device().pulses.is_empty());
        ctrl.device().assert_disarmed();
    }
}

#[test]
fn invalid_targets_and_missing_feed_stop_contact_before_waiting_for_queue_space() {
    for yaml in [MKS, PCW] {
        for (bad, error) in [
            ("G92X999999999\n", "error:33\r\n"),
            ("X999999999\n", "error:33\r\n"),
            ("G1X1\n", "error:22\r\n"),
            ("G1X1F0\n", "error:22\r\n"),
        ] {
            let mut ctrl = controller(yaml);
            assert_eq!(send(&mut ctrl, 0, "M3S750\n"), "ok\r\n");
            for _ in 0..8 {
                assert_eq!(send(&mut ctrl, 0, "G91G0X1\n"), "ok\r\n");
            }
            assert_eq!(send(&mut ctrl, 0, bad), error);
            assert!(!ctrl.awaiting_reply());
            assert_eq!(ctrl.next_step_us(), None);
            ctrl.device().assert_disarmed();
            assert!(ctrl.device().pulses.is_empty());
        }
    }
}

#[test]
fn valid_origin_waits_for_the_last_step_and_restores_the_idle_output() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        assert_eq!(send(&mut ctrl, 0, "X0.0125\nG92X2\n"), "ok\r\n");
        assert!(ctrl.awaiting_reply());
        assert!(!ctrl.device().pins.idle);
        let due = ctrl.next_step_us().unwrap();
        assert_eq!(send(&mut ctrl, due, ""), "ok\r\n");
        assert!(ctrl.device().pins.idle);
        assert!(send(&mut ctrl, due, "$10=0\n?").contains("<Idle|WPos:2.000,0.000"));
    }
}

#[test]
fn dwell_uses_whole_milliseconds_after_the_motion_barrier() {
    let mut ctrl = controller(MKS);
    assert_eq!(send(&mut ctrl, 0, "G4P0.0019\n"), "");
    assert_eq!(send(&mut ctrl, 999, ""), "");
    assert_eq!(send(&mut ctrl, 1000, ""), "ok\r\n");
    assert_eq!(send(&mut ctrl, 1000, "G4P0.0009\n"), "ok\r\n");
    assert_eq!(send(&mut ctrl, 1000, "G4P2147484\n"), "error:39\r\n");
}

#[test]
fn dwell_and_release_follow_the_last_step_on_both_boards() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        assert_eq!(send(&mut ctrl, 0, "$10=0\n"), "ok\r\n");
        assert_eq!(send(&mut ctrl, 0, "G2X1Y0\n"), "error:20\r\n");
        assert_eq!(send(&mut ctrl, 0, "G92X-2Y3Z0\n"), "ok\r\n");
        assert_eq!(send(&mut ctrl, 0, "M3S750\n"), "ok\r\n");
        assert_eq!(send(&mut ctrl, 0, "G91G1X0.125Y0F600\n"), "ok\r\n");
        assert!(send(&mut ctrl, 0, "?").starts_with("<Run|"));
        assert_eq!(send(&mut ctrl, 0, "G4P0.08\n"), "");
        let offset = ctrl.device().wire.len();
        // 10 pulses at 10 mm/s plus acceleration take ~22.5 ms.
        // The 80 ms dwell starts after the last pulse.
        for now in (10..=95_000).step_by(10) {
            ctrl.tick(now);
        }
        assert_eq!(ctrl.device().pulses, [([1, 1], 750); 10]);
        assert_eq!(ctrl.device().wire.len(), offset);
        ctrl.tick(110_000);
        assert_eq!(&ctrl.device().wire[offset..], "ok\r\n");
        let status = send(&mut ctrl, 110_000, "?");
        assert!(status.starts_with("<Idle|") && status.contains("WPos:-1.875,3.000,0.000"));

        assert_eq!(send(&mut ctrl, 110_000, "G90G0X-2Y3\n"), "ok\r\n");
        assert_eq!(send(&mut ctrl, 110_000, "M5\n"), "");
        let offset = ctrl.device().wire.len();
        for now in (110_010..=150_000).step_by(10) {
            ctrl.tick(now);
        }
        assert_eq!(&ctrl.device().pulses[10..], &[([-1, -1], 750); 10]);
        assert_eq!(&ctrl.device().wire[offset..], "ok\r\n");
        assert_eq!(ctrl.device().pins.pwm, 0);
        let idle_us = u64::from(profile(yaml).idle_ms) * 1_000;
        ctrl.tick(100_000 + idle_us);
        assert!(ctrl.device().pins.enabled);
        ctrl.tick(150_000 + idle_us);
        assert!(!ctrl.device().pins.enabled);
    }
}

#[test]
fn ninth_move_waits_for_space_with_status_still_available() {
    let mut ctrl = controller(MKS);
    assert_eq!(send(&mut ctrl, 0, "$10=0\n"), "ok\r\n");
    for _ in 0..8 {
        assert_eq!(send(&mut ctrl, 0, "G91G1X0.125Y0F600\n"), "ok\r\n");
    }
    assert_eq!(send(&mut ctrl, 0, "G91G1X0.125Y0F600\n"), "");
    assert!(send(&mut ctrl, 0, "?").starts_with("<Run|WPos:0.000,0.000,0.000|"));
    let offset = ctrl.device().wire.len();
    for pulse in 1..=90 {
        ctrl.tick(ctrl.next_step_us().unwrap());
        let expected = if pulse < 10 { "" } else { "ok\r\n" };
        assert_eq!(&ctrl.device().wire[offset..], expected);
    }
    assert_eq!(ctrl.next_step_us(), None);
    assert_eq!(ctrl.device().pulses.len(), 90);
    assert_eq!(
        send(&mut ctrl, 500_000, "?"),
        "<Idle|WPos:1.125,0.000,0.000|FS:0,0|Ov:100,100,100>\r\n"
    );
}

#[test]
fn label_cannot_select_a_driver_or_drop_the_gate() {
    for (yaml, old, gated) in [
        (PCW, "PCW-MC-01 v1.0", true),
        (MKS, "MKS-DLC32 V2.1", false),
    ] {
        let original = profile(yaml);
        let mut renamed = profile(
            &yaml
                .replace(old, "Same bench")
                .replace("PhysiClaw", "Rig 2"),
        );
        let mut ctrl = Controller::new(Some(&renamed), true, Rig::default());
        assert_eq!(
            send(&mut ctrl, 0, "$/board\n"),
            "$/board=Same bench\r\nok\r\n"
        );
        renamed.label = original.label;
        assert_eq!(renamed, original);
        ctrl.device().gate_fault.set(true);
        ctrl.tick(1);
        assert_eq!(ctrl.device().pins.alarm, gated);
    }
}

#[test]
fn absent_interlock_is_reported_only_for_a_valid_profile() {
    let query = "$/interlock/arm_pin\n";
    let mut ungated = controller(MKS);
    assert_eq!(
        send(&mut ungated, 0, query),
        "$/interlock/arm_pin=NO_PIN\r\nok\r\n"
    );
    let mut invalid = Controller::new(None, false, Rig::default());
    assert_eq!(send(&mut invalid, 0, query), "error:152\r\n");
}

#[test]
fn pin_diagnostics_report_the_configured_pad() {
    let cfg = profile(&PCW.replace("gpio.27", "gpio.33"));
    let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
    assert_eq!(
        send(&mut ctrl, 0, "$/interlock/arm_pin\n"),
        "$/interlock/arm_pin=gpio.33\r\nok\r\n"
    );
    assert_eq!(send(&mut ctrl, 1, "$GD\n"), "33 GPIO33 O1\r\nok\r\n");
    ctrl.device().gate_fault.set(true);
    assert_eq!(send(&mut ctrl, 2, "$GD\n"), "33 GPIO33 O0\r\nok\r\n");
    ctrl.device().assert_disarmed();
}

#[test]
fn feed_is_undefined_on_startup_and_after_reset() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        for cmd in ["G1X1Y1", "G1X1F0", "G1"] {
            assert_eq!(send(&mut ctrl, 0, &format!("{cmd}\n")), "error:22\r\n");
        }
        for cmd in ["G1X1F-1", "M3S-1", "G4P-1"] {
            assert_eq!(send(&mut ctrl, 0, &format!("{cmd}\n")), "error:4\r\n");
        }
        assert_eq!(send(&mut ctrl, 0, "G94F8000\nG1X0\n"), "ok\r\nok\r\n");
        assert!(send(&mut ctrl, 1, "\x18").starts_with("Grbl"));
        assert_eq!(send(&mut ctrl, 2, "G1X1\n"), "error:22\r\n");
        assert_eq!(
            send(&mut ctrl, 3, "F1000\nG0F0\nG1X1\n"),
            "ok\r\nok\r\nerror:22\r\n"
        );
        assert!(ctrl.device().pulses.is_empty());
        assert!(!ctrl.device().pins.enabled);
    }
}

#[test]
fn report_selection_and_single_axis_moves_preserve_work_offsets() {
    let mut ctrl = controller(MKS);
    assert_eq!(
        send(&mut ctrl, 0, "?"),
        "<Idle|MPos:0.000,0.000,0.000|FS:0,0|WCO:0.000,0.000,0.000>\r\n"
    );
    assert_eq!(
        send(&mut ctrl, 0, "G92X2Y-4Z0\nG00X3\nG91G01Y2F1000\n"),
        "ok\r\nok\r\nok\r\n"
    );
    // One mm along X followed by two along Y, both at 80 steps/mm.
    for _ in 0..240 {
        ctrl.tick(ctrl.next_step_us().unwrap());
    }
    assert_eq!(ctrl.next_step_us(), None);
    let status = send(&mut ctrl, 500_000, "?");
    assert_eq!(
        status,
        "<Idle|MPos:1.000,2.000,0.000|FS:0,0|Ov:100,100,100>\r\n"
    );
    assert!(send(&mut ctrl, 500_000, "$10=0\n?").contains("WPos:3.000,-2.000,0.000"));
    assert!(send(&mut ctrl, 500_000, "$10=1\n?").contains("MPos:1.000,2.000,0.000"));
    for _ in 5..=10 {
        assert!(send(&mut ctrl, 500_000, "?").ends_with("|FS:0,0>\r\n"));
    }
    assert!(send(&mut ctrl, 500_000, "?").ends_with("|WCO:-2.000,4.000,0.000>\r\n"));
}

#[test]
fn spindle_changes_refresh_overrides_without_moving_the_wco_schedule() {
    let mut ctrl = controller(MKS);
    // Status suffixes captured after each command in this sequence.
    for (command, suffix) in [
        ("M3S0", "0|WCO:0.000,0.000,0.000"),
        ("M3S0", "0|Ov:100,100,100|A:S"),
        ("M3S750", "750|Ov:100,100,100|A:S"),
        ("M3S750", "750"),
        ("M3S0", "0|Ov:100,100,100|A:S"),
        ("M5", "0|Ov:100,100,100"),
        ("M5", "0"),
    ] {
        assert_eq!(
            send(&mut ctrl, 0, &format!("{command}\n?")),
            format!("ok\r\n<Idle|MPos:0.000,0.000,0.000|FS:0,{suffix}>\r\n")
        );
    }
}
