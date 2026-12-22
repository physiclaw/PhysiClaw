//! Exercise rejection and recovery through the same serial stream as the host.
use super::{MKS, PCW, controller, send};

#[test]
fn the_same_rejection_has_one_numeric_reply_on_both_boards() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        for (code, lines) in [
            (1, &["123", "G0X1@2"][..]),
            (
                2,
                &[
                    "G+",
                    "M.",
                    "Q-",
                    "G4..1",
                    "M3S",
                    "G4P",
                    "G1X1Y2..1",
                    "M3S-1.2.3",
                ],
            ),
            (3, &["$H", "$10=2", "$/missing"]),
            (4, &["G4P-1", "M3S-1", "G1F-1"]),
            (
                20,
                &[
                    "G2",
                    "G0.0X1",
                    "G38.2",
                    "G90.1",
                    "G92.1",
                    "M3X1S750",
                    "G4X1P0",
                    "M3.0S750",
                    "G1X1Y1E99",
                    "G90G0X0Y1Z2",
                    "G92X1Y2Z1",
                    "G92X1Y1Z0.00000001",
                    "G92X1Y1Z000000001",
                ],
            ),
            (21, &["G0G1", "G90G91", "G91G1X1G0", "M3S1M5", "M5M3S1"]),
            (22, &["G1X1", "G91G1X1Y2F0"]),
            (
                23,
                &[
                    "G4.1",
                    "G1.5",
                    "G21.1",
                    "G94.1",
                    "M5.5",
                    "M3.1S1",
                    "M3S7.1",
                    "M3S1000.000001",
                ],
            ),
            (24, &["G0G92X1", "G92G1X1", "G92X1G92Y2"]),
            (25, &["G0X1X2", "G1X1Y1Y2", "F1F2", "G4P1P2", "M3S10S20"]),
            (26, &["G92", "G92F100"]),
            (28, &["G4", "G4X1", "M3", "M3X1"]),
            (
                33,
                &[
                    "X999999999",
                    "G92X999999999",
                    "Y9999999999999999999999999999999999999999",
                ],
            ),
            (
                36,
                &[
                    "G0I1",
                    "G0P1",
                    "G1X1F100R2",
                    "M3S1I1",
                    "G4P0I1",
                    "M5I1",
                    "G21I1",
                ],
            ),
            (38, &["M3S1001", "M3S0000001001"]),
            (
                39,
                &["G4P2147484", "G4P9999999999999999999999999999999999999999"],
            ),
        ] {
            for line in lines {
                let reply = send(&mut ctrl, 0, &format!("{line}\r\nG21\n"));
                assert_eq!(reply, format!("error:{code}\r\nok\r\n"), "{line}");
                assert_eq!(ctrl.next_step_us(), None);
                assert_eq!(ctrl.device().pins.pwm, 0);
            }
        }
        let long = "X".repeat(129);
        assert_eq!(send(&mut ctrl, 0, &format!("{long}\n")), "error:11\r\n");
    }
}

#[test]
fn rejected_lines_leave_the_queue_modes_and_outputs_unchanged() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        assert_eq!(send(&mut ctrl, 0, "G0X0.125\n"), "ok\r\n");
        let due = ctrl.next_step_us();
        for line in ["G91G1X3F600M8", "G92X5M6", "M3S750M8", "G4P1M30", "X2Z1"] {
            assert_eq!(
                send(&mut ctrl, 0, &format!("{line}\r\n")),
                "error:20\r\n",
                "{line}"
            );
            assert_eq!(ctrl.next_step_us(), due);
            assert!(!ctrl.awaiting_reply());
            assert_eq!(ctrl.device().pins.pwm, 0);
        }
        assert_eq!(
            send(&mut ctrl, 0, "$10=0junk\r\nG1X1\n"),
            "error:3\r\nerror:22\r\n"
        );
        // Still absolute and rapid. Repeating the queued target adds no steps.
        assert_eq!(send(&mut ctrl, 0, "X0.125\n"), "ok\r\n");
        for _ in 0..10 {
            ctrl.tick(ctrl.next_step_us().unwrap());
        }
        assert_eq!(ctrl.next_step_us(), None);
        assert_eq!(ctrl.device().pulses, [([1, 1], 0); 10]);
        assert!(send(&mut ctrl, 100_000, "?").starts_with("<Idle|MPos:0.125,0.000,0.000|"));
    }
}

#[test]
fn errors_during_contact_cut_power_and_require_a_fresh_unlock() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        for (line, reply) in [("$H\n", "error:3\r\n"), ("G2X2\n", "error:20\r\n")] {
            assert_eq!(send(&mut ctrl, 0, "M3S750\nX1\n"), "ok\r\nok\r\n");
            assert_eq!(send(&mut ctrl, 0, line), reply);
            assert_eq!(ctrl.next_step_us(), None);
            assert_eq!(send(&mut ctrl, 0, "$Xjunk\nX2\n"), "error:3\r\nerror:9\r\n");
            assert_eq!(
                send(&mut ctrl, 0, "G2\nG1X\nM5\n"),
                "error:9\r\nerror:9\r\nok\r\n"
            );
            ctrl.device().assert_disarmed();
            assert_eq!(send(&mut ctrl, 0, "$X\n"), "ok\r\n");
        }
    }
}

#[test]
fn realtime_controls_do_not_swallow_or_splice_commands() {
    for yaml in [MKS, PCW] {
        let mut ctrl = controller(yaml);
        for input in ["!", "~\n", "!\r\n", "M3S7~50\n", "X1!2\r\n"] {
            assert_eq!(send(&mut ctrl, 0, input), "error:20\r\n");
            assert_eq!(send(&mut ctrl, 0, "G21\n"), "ok\r\n");
            assert_eq!(ctrl.next_step_us(), None);
            assert_eq!(ctrl.device().pins.pwm, 0);
        }
        assert_eq!(send(&mut ctrl, 0, "M3S750\n$!"), "ok\r\nALARM:3\r\n");
        assert_eq!(send(&mut ctrl, 0, "X\n"), "error:1\r\n");
        ctrl.device().assert_disarmed();
    }
}

#[test]
fn stop_requests_abort_immediately_and_never_resume() {
    for yaml in [MKS, PCW] {
        for byte in [b'!', 0x84, 0x85, 0x9e] {
            for active in ["X1\n", "M3S750\n", "G4P1\n"] {
                let mut ctrl = controller(yaml);
                send(&mut ctrl, 0, active);
                let start = ctrl.device().wire.len();
                ctrl.receive(byte, 1);
                assert_eq!(&ctrl.device().wire[start..], "ALARM:3\r\n");
                ctrl.device().assert_disarmed();
                assert!(!ctrl.awaiting_reply());
                assert_eq!(send(&mut ctrl, 2, "\r\n~X2\n"), "error:20\r\nerror:9\r\n");
                assert_eq!(send(&mut ctrl, 3, "$X\n"), "ok\r\n");
                assert_eq!(send(&mut ctrl, 2_000_000, ""), "");
                assert_eq!(ctrl.next_step_us(), None);
                assert!(ctrl.device().pulses.is_empty());
            }
        }
    }
}
