//! Motion blocks run through the UART decoder, planner and output interface.
use super::{Controller, MKS, PCW, Rig, config::Kinematics, controller, profile, send};

fn run_move(ctrl: &mut Controller<Rig>, mut now: u64, command: &str, expected: [i32; 2]) -> u64 {
    let first = ctrl.device().pulses.len();
    assert_eq!(send(ctrl, now, command), "ok\r\n", "{command}");
    for _ in 0..expected[0].abs() + expected[1].abs() {
        let Some(due) = ctrl.next_step_us() else {
            break;
        };
        now = due;
        ctrl.tick(now);
    }
    assert!(ctrl.device().pins.idle, "{command}");
    let mut actual = [0; 2];
    for (steps, _) in &ctrl.device().pulses[first..] {
        for i in 0..2 {
            actual[i] += i32::from(steps[i]);
            if expected[i] == 0 {
                assert_eq!(steps[i], 0, "stationary motor received a pulse");
            }
        }
    }
    assert_eq!(actual, expected, "{command}");
    now
}

#[test]
fn decimal_half_steps_round_away_from_zero_on_both_motors() {
    // 0.04375 mm is exactly 3.5 steps at 80 steps/mm.
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        let now = run_move(&mut ctrl, 0, "G0 X0.04375\n", [4, 4]);
        let now = run_move(&mut ctrl, now, "X-0.04375\n", [-8, -8]);
        run_move(&mut ctrl, now, "X0 Y0.04375\n", [8, 0]);
    }
}

#[test]
fn assigning_and_repeating_a_work_coordinate_never_moves_a_motor() {
    for yaml in [MKS, PCW] {
        for kinematics in [Kinematics::CoreXY, Kinematics::Cartesian] {
            let mut cfg = profile(yaml);
            cfg.motion.kinematics = kinematics;
            let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
            let steps = if kinematics == Kinematics::CoreXY {
                [4, 4]
            } else {
                [4, 0]
            };
            let now = run_move(&mut ctrl, 0, "G0 X0.04375\n", steps);
            for x in [1, -1, 100_000, -100_000, 0] {
                assert_eq!(send(&mut ctrl, now, &format!("G92 X{x}\n")), "ok\r\n");
                run_move(&mut ctrl, now, &format!("G0 X{x}\n"), [0, 0]);
            }
        }
    }
}

#[test]
fn corexy_half_steps_survive_projection_and_relative_jogs() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        let now = run_move(&mut ctrl, 0, "X0.00001 Y0.00624\n", [1, 0]);
        let now = run_move(&mut ctrl, now, "Y-0.00624\n", [-1, 1]);
        let now = run_move(&mut ctrl, now, "X-0.00001 Y0.00624\n", [0, -2]);
        let now = run_move(&mut ctrl, now, "X0 Y0\n", [0, 1]);
        let now = run_move(&mut ctrl, now, "G91 X.00624999\n", [0, 0]);
        let now = run_move(&mut ctrl, now, "X.00000001\n", [1, 1]);
        run_move(&mut ctrl, now, "X-.00000001\n", [-1, -1]);
    }
}

#[test]
fn a_large_work_origin_preserves_small_absolute_moves() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        assert_eq!(send(&mut ctrl, 0, "G92 X10000\n"), "ok\r\n");
        let now = run_move(&mut ctrl, 0, "X10000.00624999\n", [0, 0]);
        let now = run_move(&mut ctrl, now, "X10000.00625\n", [1, 1]);
        run_move(&mut ctrl, now, "X10000\n", [-1, -1]);
    }
}

#[test]
fn relative_moves_keep_the_exact_endpoint_after_a_large_offset() {
    for yaml in [MKS, PCW] {
        let mut cfg = profile(yaml);
        cfg.motion.kinematics = Kinematics::Cartesian;
        cfg.motion.steps_per_mm = [1.0; 2];
        let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
        assert_eq!(send(&mut ctrl, 0, "G92 Y2363770.87389616\n"), "ok\r\n");
        // The absolute target is -2.50000001 mm. The jog ends at +0.5 mm.
        let now = run_move(&mut ctrl, 0, "Y2363768.37389615\n", [0, -3]);
        run_move(&mut ctrl, now, "G91 Y3.00000001\n", [0, 4]);
    }
}

#[test]
fn a_fractional_calibration_cannot_push_a_short_move_over_half_a_step() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(&yaml.replace("steps_per_mm: 80.0", "steps_per_mm: 1.09"));
        // With the stored f32 calibration the first target is 0.4999999975 steps.
        let now = run_move(&mut ctrl, 0, "X.45871558\n", [0, 0]);
        run_move(&mut ctrl, now, "X.45871559\n", [1, 1]);
    }
}

#[test]
fn repeated_half_step_jogs_move_on_every_odd_command() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        let mut now = 0;
        assert_eq!(send(&mut ctrl, now, "G91\n"), "ok\r\n");
        for _ in 0..15_000 {
            now = run_move(&mut ctrl, now, "X0.00625\n", [1, 1]);
            now = run_move(&mut ctrl, now, "X0.00625\n", [0, 0]);
        }
    }
}

#[test]
fn long_substep_jog_sequences_do_not_lose_motor_steps() {
    for yaml in [MKS, PCW] {
        for kinematics in [Kinematics::Cartesian, Kinematics::CoreXY] {
            let mut cfg = profile(yaml);
            cfg.motion.kinematics = kinematics;
            let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
            let mut now = 0;
            assert_eq!(send(&mut ctrl, now, "G91\n"), "ok\r\n");
            for _ in 0..100_000 {
                assert_eq!(send(&mut ctrl, now, "X0.001\n"), "ok\r\n");
                if let Some(due) = ctrl.next_step_us() {
                    now = due;
                    ctrl.tick(now);
                }
                assert!(ctrl.device().pins.idle);
            }
            assert_eq!(ctrl.device().pulses.len(), 8000);
            assert!(send(&mut ctrl, now, "?").contains("|MPos:100.000,0.000,0.000|"));
        }
    }
}

#[test]
fn cartesian_uses_only_the_requested_motor_and_respects_each_axis_scale() {
    for yaml in [MKS, PCW] {
        let unequal = yaml.replace("    x_scaler: 1.0\n", "").replacen(
            "steps_per_mm: 80.0",
            "steps_per_mm: 40.0",
            1,
        );
        for yaml in [
            unequal.replace("CoreXY:", "Cartesian:"),
            unequal.replace("kinematics:\n  CoreXY:\n", ""),
        ] {
            let mut ctrl = controller(&yaml);
            let now = run_move(&mut ctrl, 0, "x1\n", [40, 0]);
            let now = run_move(&mut ctrl, now, "G91 y-0.5\n", [0, -40]);
            let now = run_move(&mut ctrl, now, "Y1 F600 X-0.5\n", [-20, 80]);
            assert!(send(&mut ctrl, now, "?").contains("|MPos:0.500,0.500,0.000|"));
            assert_eq!(send(&mut ctrl, now, "G92 Y-2 X3\nG92X4\n"), "ok\r\nok\r\n");
            let now = run_move(&mut ctrl, now, "G90 Y-1\n", [0, 80]);
            assert!(send(&mut ctrl, now, "$10=0\n?").contains("|WPos:4.000,-1.000,0.000|"));
        }
    }
}

#[test]
fn a_feed_change_without_motion_takes_effect_before_the_next_coordinate() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        let now = run_move(&mut ctrl, 0, "G1 X1 F600\n", [80, 80]);
        assert_eq!(send(&mut ctrl, now, "G91 F0\nX1\n"), "ok\r\nerror:22\r\n");
        assert!(ctrl.device().pins.idle);
        run_move(&mut ctrl, now, "X1 F600\n", [80, 80]);
    }
}

#[test]
fn coordinate_only_blocks_inherit_the_last_successful_mode_and_feed_until_reset() {
    for yaml in [MKS, PCW] {
        for (kinematics, x, y) in [
            (Kinematics::Cartesian, [80, 0], [0, 80]),
            (Kinematics::CoreXY, [80, 80], [80, -80]),
        ] {
            let mut cfg = profile(yaml);
            cfg.motion.kinematics = kinematics;
            let mut ctrl = Controller::new(Some(&cfg), true, Rig::default());
            // Default G0 still applies after a failed change to G91 G1.
            assert_eq!(send(&mut ctrl, 0, "G91G1X1\n"), "error:22\r\n");
            let now = run_move(&mut ctrl, 0, "X1\n", x);
            assert!(now < 100_000);
            assert_eq!(send(&mut ctrl, now, "G1 F60\n"), "ok\r\n");
            let end = run_move(&mut ctrl, now, "X2\n", x);
            assert!((1_000_000..1_010_000).contains(&(end - now)));
            for (bad, code) in [
                ("G0 X1 X2", 25),
                ("G91Y1Y2", 25),
                ("X1 F0", 22),
                ("Y1 X", 2),
                ("X1Z2", 20),
                ("G92X999999999", 33),
            ] {
                let error = send(&mut ctrl, end, &format!("{bad}\n"));
                assert_eq!(error, format!("error:{code}\r\n"), "{bad}");
                assert_eq!(ctrl.next_step_us(), None);
            }
            let now = run_move(&mut ctrl, end, "F60 X3\n", x);
            assert!((1_000_000..1_010_000).contains(&(now - end)));
            let end = run_move(&mut ctrl, now, "Y1\n", y);
            assert!((1_000_000..1_010_000).contains(&(end - now)));
            send(&mut ctrl, end, "G91\n\x18");
            let now = run_move(&mut ctrl, end, "X4\n", x);
            assert!(now - end < 100_000);
        }
    }
}
