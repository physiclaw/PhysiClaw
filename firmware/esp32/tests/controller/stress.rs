//! Exercise a full planner and synchronized PWM with a jittery, wrapping clock.
use super::{Controller, MKS, PCW, Rig, config::Kinematics, profile, send};

// Send one line at a time, as the host does. When the queue fills, check
// that early polls never step and late polls never cause a catch-up burst.
fn submit(ctrl: &mut Controller<Rig>, now: &mut u64, line: &str) {
    let start = ctrl.device().wire.len();
    send(ctrl, *now, line);
    // The planner holds eight moves of at most 20 pulses each in this test.
    for _ in 0..160 {
        if !ctrl.awaiting_reply() {
            break;
        }
        let due = ctrl.next_step_us().expect("waiting without motion");
        let before = ctrl.device().pulses.len();
        ctrl.tick(due.wrapping_sub(1));
        assert_eq!(ctrl.device().pulses.len(), before);
        let delay = if before.is_multiple_of(17) { 5000 } else { 0 };
        *now = due.wrapping_add(delay);
        ctrl.tick(*now);
        ctrl.tick(*now);
        assert_eq!(ctrl.device().pulses.len(), before + 1);
    }
    assert_eq!(&ctrl.device().wire[start..], "ok\r\n", "{line}");
}

#[test]
fn queued_triangles_return_to_origin_and_release_pwm_after_the_last_step() {
    for yaml in [MKS, PCW] {
        // A triangle has three sides of 0.125 mm in X, -0.125 mm in Y,
        // and a diagonal back to zero. The Cartesian diagonal interleaves
        // five A pulses between the ten B pulses.
        for (mode, scales, pulses_per_triangle) in [
            (Kinematics::CoreXY, [80.0, 80.0], 10 + 10 + 20),
            (Kinematics::Cartesian, [40.0, 80.0], 5 + 10 + 15),
        ] {
            let mut cfg = profile(yaml);
            cfg.motion.kinematics = mode;
            cfg.motion.steps_per_mm = scales;
            let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
            let mut now = u64::MAX - 50_000;
            submit(&mut ctrl, &mut now, "G91 G1 F600\n");
            for _ in 0..250 {
                let start = ctrl.device().pulses.len();
                submit(&mut ctrl, &mut now, "M3 S150\n");
                for _ in 0..12 {
                    for line in ["X0.125\n", "Y-0.125\n", "X-0.125 Y0.125\n"] {
                        submit(&mut ctrl, &mut now, line);
                    }
                }
                assert!(send(&mut ctrl, now, "?").starts_with("<Run|"));
                submit(&mut ctrl, &mut now, "M5\n");
                let pulses = &ctrl.device().pulses[start..];
                assert_eq!(pulses.len(), 12 * pulses_per_triangle);
                assert!(pulses.iter().all(|(_, duty)| *duty == 150));
                assert!(
                    send(&mut ctrl, now, "?").starts_with("<Idle|MPos:0.000,0.000,0.000|FS:0,0|")
                );
                now = now.wrapping_add(2000);
                ctrl.tick(now);
            }
        }
    }
}
