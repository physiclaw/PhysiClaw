//! Test the actual YAML and the shared enable output with a simulated clock.
#[path = "../../src/bin/esp32/clock.rs"]
mod clock;

use super::{Controller, MKS, PCW, Rig, boot_image, profile, send};

const ONE_STEP: &str = "G91G0X0.0125\n";
const MAX_IDLE_US: u64 = u32::MAX as u64 * 1_000;
const DISABLED: &str = "[MSG:INFO: Disabling all motors]\r\nok\r\n";

fn machine(yaml: &str, ms: u32) -> Controller<Rig> {
    let edited = yaml.replace("idle_ms: 600000", &format!("idle_ms: {ms}"));
    let cfg = boot_image(Some(edited.as_bytes())).unwrap();
    assert_eq!(cfg.idle_ms, ms);
    Controller::new(Some(&cfg), true, Rig::default())
}

fn one_step(ctrl: &mut Controller<Rig>, now: u64) -> u64 {
    assert_eq!(send(ctrl, now, ONE_STEP), "ok\r\n");
    assert!(ctrl.device().pins.enabled);
    let last = ctrl.next_step_us().unwrap();
    ctrl.tick(last);
    assert_eq!(ctrl.next_step_us(), None);
    last
}

#[test]
fn finite_delay_is_exact_from_the_last_pulse_even_beyond_32_bit_timers() {
    for yaml in [MKS, PCW] {
        for ms in [
            0,
            1,
            254,
            256,
            8000,
            8948,
            60_001,
            65_535,
            65_536,
            600_000,
            4_294_968,
            10_000_000,
            10_000_001,
            86_400_000,
            2_147_483_648,
            u32::MAX,
        ] {
            let mut ctrl = machine(yaml, ms);
            assert_eq!(
                send(&mut ctrl, 0, "$/stepping/idle_ms\n"),
                format!("$/stepping/idle_ms={ms}\r\nok\r\n")
            );
            let last = one_step(&mut ctrl, u64::from(u32::MAX) - 10_000);
            let deadline = last + u64::from(ms) * 1_000;
            if ms > 0 {
                assert!(send(&mut ctrl, deadline - 1, "?").starts_with("<Idle|"));
                assert!(ctrl.device().pins.enabled, "{ms}");
            }
            ctrl.tick(deadline);
            let pins = ctrl.device().pins;
            assert!(
                pins.armed && pins.idle && !pins.enabled && !pins.alarm,
                "{ms}"
            );
            assert_eq!(ctrl.device().motor_releases, 1);
        }
    }
}

#[test]
fn finite_timer_counts_through_a_wrapping_microsecond_clock() {
    for yaml in [MKS, PCW] {
        let mut ctrl = machine(yaml, u32::MAX);
        let last = one_step(&mut ctrl, u64::MAX - 25_000);
        let deadline = last.wrapping_add(MAX_IDLE_US);
        ctrl.tick(u64::MAX);
        assert!(ctrl.device().pins.enabled);
        ctrl.tick(deadline - 1);
        assert!(ctrl.device().pins.enabled);
        ctrl.tick(deadline);
        assert!(!ctrl.device().pins.enabled);
    }
}

#[test]
fn new_motion_cancels_the_old_deadline_and_restarts_the_full_delay() {
    for yaml in [PCW, MKS] {
        let mut ctrl = machine(yaml, u32::MAX);
        let old_deadline = one_step(&mut ctrl, 0) + MAX_IDLE_US;
        assert_eq!(send(&mut ctrl, old_deadline - 1, ONE_STEP), "ok\r\n");
        ctrl.tick(old_deadline);
        assert!(ctrl.device().pins.enabled);
        let last = ctrl.next_step_us().unwrap();
        ctrl.tick(last);
        ctrl.tick(last + MAX_IDLE_US - 1);
        assert_eq!(ctrl.device().motor_releases, 0);
        ctrl.tick(last + MAX_IDLE_US);
        assert_eq!(ctrl.device().motor_releases, 1);
    }
}

#[test]
fn blocking_dwell_delays_release_without_restarting_the_timer_or_cutting_pwm() {
    for yaml in [MKS, PCW] {
        for ms in [0, 10, 100] {
            let mut ctrl = machine(yaml, ms);
            assert_eq!(send(&mut ctrl, 0, "M3S150\n"), "ok\r\n");
            assert_eq!(send(&mut ctrl, 0, ONE_STEP), "ok\r\n");
            assert_eq!(send(&mut ctrl, 0, "G4P0.08\n"), "");
            let last = ctrl.next_step_us().unwrap();
            ctrl.tick(last);
            ctrl.tick(last + 79_999);
            assert!(ctrl.device().pins.enabled);
            assert_eq!(send(&mut ctrl, last + 80_000, ""), "ok\r\n");
            assert_eq!(ctrl.device().pins.enabled, ms > 80);
            ctrl.tick(last + 100_000);
            let pins = ctrl.device().pins;
            assert!(pins.armed && pins.idle && !pins.enabled);
            assert_eq!(pins.pwm, 150);
        }
    }
}

#[test]
fn never_disable_respects_the_interlock_and_manual_release() {
    for yaml in [MKS, PCW] {
        let mut ctrl = machine(yaml, 255);
        let interlocked = profile(yaml).interlock.is_some();
        assert_eq!(ctrl.device().pins.enabled, !interlocked);
        let last = one_step(&mut ctrl, 0);
        let beyond_max = last + MAX_IDLE_US + 1;
        ctrl.tick(beyond_max);
        assert!(ctrl.device().pins.enabled && ctrl.device().pins.idle);
        send(&mut ctrl, beyond_max + 1, "\x18");
        assert_eq!(ctrl.device().pins.enabled, !interlocked);
        assert_eq!(ctrl.device().motor_releases, usize::from(interlocked));
        one_step(&mut ctrl, beyond_max + 2);
        ctrl.tick(u64::MAX);
        assert!(ctrl.device().pins.enabled);
        assert_eq!(send(&mut ctrl, u64::MAX, "$MD\n"), DISABLED);
        assert!(!ctrl.device().pins.enabled);
        assert!(ctrl.device().pins.armed);
    }
}

#[test]
fn manual_disable_and_faults_override_long_holds_without_bypassing_interlocks() {
    for yaml in [MKS, PCW] {
        for ms in [255, u32::MAX] {
            let mut ctrl = machine(yaml, ms);
            assert_eq!(send(&mut ctrl, 0, ONE_STEP), "ok\r\n");
            assert_eq!(send(&mut ctrl, 0, "$MD\n"), "error:8\r\n");
            let last = ctrl.next_step_us().unwrap();
            ctrl.tick(last);
            assert_eq!(send(&mut ctrl, last, "$Motor/Disable\n"), DISABLED);
            assert!(!ctrl.device().pins.enabled);
            one_step(&mut ctrl, last + 1);
            ctrl.link_fault();
            ctrl.device().assert_disarmed();
            ctrl.tick(u64::MAX);
            ctrl.device().assert_disarmed();
        }
    }
    let mut ctrl = Controller::new(None, true, Rig::default());
    assert_eq!(
        send(&mut ctrl, 0, "$MD\n$/stepping/idle_ms\n"),
        "error:152\r\nerror:152\r\n"
    );
    ctrl.device().assert_disarmed();
}

#[test]
fn actual_esp32_counter_period_is_extended_before_measuring_idle_time() {
    const PERIOD: u64 = 1 << 60;
    for yaml in [MKS, PCW] {
        let mut ctrl = machine(yaml, u32::MAX);
        let last = one_step(&mut ctrl, PERIOD - 25_000);
        assert!(last < PERIOD);
        let mut now = clock::extend_us(last, 20);
        assert_eq!(now, PERIOD + 20);
        ctrl.tick(now);
        assert!(ctrl.device().pins.enabled);

        let deadline = last + MAX_IDLE_US;
        now = clock::extend_us(now, deadline - PERIOD - 1);
        ctrl.tick(now);
        assert!(ctrl.device().pins.enabled);
        ctrl.tick(clock::extend_us(now, deadline - PERIOD));
        assert!(!ctrl.device().pins.enabled);
    }
}

#[test]
fn dwell_spanning_rollover_releases_motors_after_acknowledgement() {
    for yaml in [MKS, PCW] {
        let mut ctrl = machine(yaml, 10);
        let last = one_step(&mut ctrl, u64::MAX - 25_000);
        assert_eq!(send(&mut ctrl, last, "G4P0.08\n"), "");
        let end = last.wrapping_add(80_000);
        assert_eq!(send(&mut ctrl, end - 1, ""), "");
        assert!(ctrl.device().pins.enabled);
        assert_eq!(send(&mut ctrl, end, ""), "ok\r\n");
        assert!(!ctrl.device().pins.enabled);
        assert_eq!(ctrl.device().motor_releases, 1);
    }
}

#[test]
fn a_step_scheduled_across_rollover_starts_the_hold_only_after_the_pulse() {
    for yaml in [MKS, PCW] {
        let mut ctrl = machine(yaml, 1);
        assert_eq!(send(&mut ctrl, u64::MAX - 100, ONE_STEP), "ok\r\n");
        let due = ctrl.next_step_us().unwrap();
        assert!((1..10_000).contains(&due));
        ctrl.tick(due - 1);
        assert!(ctrl.device().pulses.is_empty());
        ctrl.tick(due);
        assert_eq!(ctrl.device().pulses.len(), 1);
        ctrl.tick(due + 999);
        assert!(ctrl.device().pins.enabled);
        ctrl.tick(due + 1000);
        assert!(!ctrl.device().pins.enabled);
    }
}

#[test]
fn status_queries_and_moves_without_pulses_do_not_extend_a_hold() {
    for yaml in [MKS, PCW] {
        let mut ctrl = machine(yaml, 1_000);
        let last = one_step(&mut ctrl, 0);
        assert!(send(&mut ctrl, last + 300_000, "?").starts_with("<Idle|"));
        assert_eq!(
            send(&mut ctrl, last + 500_000, "$/stepping/idle_ms\n"),
            "$/stepping/idle_ms=1000\r\nok\r\n"
        );
        assert_eq!(send(&mut ctrl, last + 999_999, "G91G0X0.001\n"), "ok\r\n");
        assert_eq!(ctrl.device().pulses.len(), 1);
        assert!(ctrl.device().pins.enabled);
        ctrl.tick(last + 1_000_000);
        assert!(!ctrl.device().pins.enabled);
    }
}
