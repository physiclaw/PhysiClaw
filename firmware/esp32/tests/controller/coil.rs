//! Exercise solenoid power limits, PWM latching and emergency release.
use super::{Controller, MKS, PCW, Rig, boot_image, controller, profile, send};

#[test]
fn installed_limits_follow_continuous_duty_across_strike_and_hold() {
    for yaml in [MKS, PCW] {
        let text = yaml
            .replace("max_strike_ms: 6000", "max_strike_ms: 120")
            .replace("max_contact_ms: 30000", "max_contact_ms: 255");
        let cfg = boot_image(Some(text.as_bytes())).unwrap();
        for (next, deadline) in [("M3S751\n", 120_000), ("M3S750\n", 255_000)] {
            let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
            assert_eq!(send(&mut ctrl, 0, "M3S1000\n"), "ok\r\n");
            assert_eq!(send(&mut ctrl, 80_000, next), "ok\r\n");
            assert_eq!(send(&mut ctrl, deadline - 1, next), "ok\r\n");
            assert_ne!(ctrl.device().pins.pwm, 0);
            assert_eq!(send(&mut ctrl, deadline, ""), "ALARM:3\r\n");
            ctrl.device().assert_disarmed();
        }
    }
}

#[test]
fn shorter_contact_limit_wins_even_during_strike_and_across_rollover() {
    for yaml in [MKS, PCW] {
        for contact_ms in [1, u32::MAX - 1] {
            let text = yaml
                .replace("max_strike_ms: 6000", "max_strike_ms: 4294967295")
                .replace(
                    "max_contact_ms: 30000",
                    &format!("max_contact_ms: {contact_ms}"),
                );
            let mut ctrl = controller(&text);
            let start = u64::MAX - 100;
            let deadline = start.wrapping_add(u64::from(contact_ms) * 1000);
            assert_eq!(send(&mut ctrl, start, "M3S1000\n"), "ok\r\n");
            ctrl.tick(deadline - 1);
            assert_eq!(ctrl.device().pins.pwm, 1000);
            assert_eq!(send(&mut ctrl, deadline, ""), "ALARM:3\r\n");
            ctrl.device().assert_disarmed();
        }
    }
}

#[test]
fn emergency_release_and_serial_errors_during_contact_cut_power() {
    for yaml in [MKS, PCW] {
        for failure in ["G4P5\nM5\n", "M3S1001\n", "G0X1Y0\nG4P0\nM5\n", ""] {
            let mut ctrl = controller(yaml);
            send(&mut ctrl, 0, "M3S750\n");
            if failure.is_empty() {
                ctrl.link_fault();
            } else {
                send(&mut ctrl, 1, failure);
            }
            ctrl.device().assert_disarmed();
            ctrl.tick(6_000_000);
            assert!(ctrl.device().pulses.is_empty());
            assert!(send(&mut ctrl, 6_000_000, "?").starts_with("<Alarm|"));
        }
    }
}

#[test]
fn strike_and_hold_deadlines_restart_after_timeout_recovery() {
    for yaml in [MKS, PCW] {
        let cfg = profile(yaml);
        for (duty, timeout) in [(751, 6_000_000), (750, 30_000_000)] {
            let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
            let command = format!("M3S{duty}\n");
            assert_eq!(send(&mut ctrl, 0, &command), "ok\r\n");
            assert_eq!(send(&mut ctrl, timeout - 1, &command), "ok\r\n");
            assert_eq!(ctrl.device().pins.cutoff_us, Some(timeout));
            assert_eq!(send(&mut ctrl, timeout, ""), "ALARM:3\r\n");
            ctrl.device().assert_disarmed();

            assert_eq!(send(&mut ctrl, timeout, "$X\n"), "ok\r\n");
            assert_eq!(ctrl.device().pins.pwm, 0);
            let restart = timeout + u64::from(cfg.pwm_latch_us());
            assert_eq!(send(&mut ctrl, restart, &command), "ok\r\n");
            assert_eq!(ctrl.device().pins.pwm, duty);
            assert_eq!(ctrl.device().pins.cutoff_us, Some(restart + timeout));
            ctrl.tick(restart + timeout);
            ctrl.device().assert_disarmed();
        }
    }
}

#[test]
fn only_a_latched_lower_duty_renews_the_corresponding_timeout() {
    for yaml in [MKS, PCW] {
        for hz in [100, 1000, 10_000] {
            let cfg = profile(&yaml.replace("pwm_hz: 1000", &format!("pwm_hz: {hz}")));
            let period = 1_000_000 / hz;
            for (on, low, limit) in [
                ("M3S1000\n", "M3S750\n", 6_000_000),
                ("M3S150\n", "M5\n", 30_000_000),
            ] {
                for gap in [period - 1, period + 1] {
                    let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
                    let start = u64::MAX - limit / 2 - 1;
                    assert_eq!(send(&mut ctrl, start, on), "ok\r\n");
                    assert_eq!(send(&mut ctrl, u64::MAX - 1, low), "ok\r\n");
                    assert_eq!(send(&mut ctrl, gap - 2, on), "ok\r\n");
                    ctrl.tick(start.wrapping_add(limit));
                    if gap < period {
                        ctrl.device().assert_disarmed();
                    } else {
                        assert_ne!(ctrl.device().pins.pwm, 0);
                        ctrl.tick(gap - 2 + limit);
                        ctrl.device().assert_disarmed();
                    }
                }
            }
        }
    }
}

#[test]
fn pwm_cutoff_survives_clock_rollover_even_during_dwell() {
    for yaml in [MKS, PCW] {
        for (command, timeout) in [("M3S1000\n", 6_000_000), ("M3S750\n", 30_000_000)] {
            let mut ctrl = controller(yaml);
            let start = u64::MAX - 100;
            assert_eq!(send(&mut ctrl, start, command), "ok\r\n");
            assert_eq!(send(&mut ctrl, start, "G4P60\n"), "");
            // No poll at the rollover tick itself.
            let deadline = start.wrapping_add(timeout);
            ctrl.tick(deadline - 1);
            assert_ne!(ctrl.device().pins.pwm, 0);
            assert_eq!(send(&mut ctrl, deadline, ""), "ALARM:3\r\n");
            ctrl.device().assert_disarmed();
            assert_eq!(send(&mut ctrl, 60_000_000, ""), "");
        }
    }
}

#[test]
fn an_expired_strike_preempts_commands_received_before_the_next_tick() {
    for yaml in [MKS, PCW] {
        for input in ["M3S500\n", "M5\n", "X1\n", "?"] {
            let mut ctrl = controller(yaml);
            let start = u64::MAX - 3_000_000;
            send(&mut ctrl, start, "M3S1000\n");
            let cutoff = ctrl.device().pins.cutoff_us.unwrap();
            assert_eq!(send(&mut ctrl, cutoff, input), "ALARM:3\r\n", "{input}");
            ctrl.device().assert_disarmed();
            assert!(ctrl.next_step_us().is_none());
        }
    }
}
