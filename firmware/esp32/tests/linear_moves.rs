//! Check long XY moves by counting signed steps as each pulse arrives.

mod fixtures;

use fixtures::{MKS, PCW};
use paw::{Controller, Device, Outputs, SOFT_RESET, STARTUP_PINS, config::Kinematics};
use std::fmt;

#[derive(Default)]
struct Trace {
    reply: String,
    outputs: Outputs,
    steps: [i32; 2],
}

impl fmt::Write for Trace {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.reply.push_str(text);
        Ok(())
    }
}

impl paw::stepper::PulseSink for Trace {
    fn pulse(&mut self, steps: [i8; 2]) -> bool {
        assert!(self.outputs.motors_enabled());
        assert_eq!(self.outputs.pwm, 0);
        assert_ne!(steps, [0; 2]);
        for (position, delta) in self.steps.iter_mut().zip(steps) {
            assert!((-1..=1).contains(&delta));
            *position += i32::from(delta);
        }
        true
    }
}

impl Device for Trace {
    fn apply(&mut self, outputs: Outputs) {
        self.outputs = outputs;
    }

    fn gate_high(&self) -> bool {
        self.outputs.armed
    }
}

// Every pulse must move at least one motor closer without either moving away.
fn run_line(
    controller: &mut Controller<Trace>,
    mut now: u64,
    line: &str,
    expected: [i32; 2],
    context: &str,
) -> u64 {
    let case = format_args!("{context}: {line}");
    let before = controller.device().reply.len();
    for byte in line.bytes().chain(std::iter::once(b'\n')) {
        controller.receive(byte, now);
    }
    controller.tick(now);
    assert_eq!(&controller.device().reply[before..], "ok\r\n", "{case}");
    while let Some(due) = controller.next_step_us() {
        assert!(due >= now + 75, "{case}");
        now = due;
        let before = controller.device().steps;
        controller.tick(now);
        let after = controller.device().steps;
        assert_ne!(before, after, "{case}");
        for i in 0..2 {
            assert!(
                after[i].abs_diff(expected[i]) <= before[i].abs_diff(expected[i]),
                "{case}"
            );
        }
    }
    assert_eq!(controller.device().steps, expected, "{case}");
    assert!(controller.device().outputs.idle, "{case}");
    now
}

#[test]
fn reset_at_high_resolution_cannot_turn_a_mode_change_into_motion() {
    let yaml = PCW
        .replace("steps_per_mm: 80.0", "steps_per_mm: 100000")
        .replace("max_rate_mm_per_min: 10000.0", "max_rate_mm_per_min: 8");
    let cfg = STARTUP_PINS.parse(&yaml).unwrap();
    let mut controller = Controller::new(Some(&cfg), true, Trace::default());
    let target = [3_240_000, 3_220_000];
    let now = run_line(&mut controller, 0, "G0 X32.3 Y0.1", target, "before reset");
    controller.receive(SOFT_RESET, now);
    controller.tick(now);
    for line in ["G0", "G1 F8", "G91 X0"] {
        run_line(&mut controller, now, line, target, "after reset");
    }
    // At this position each relative jog is 0.4 step on both motors.
    let now = run_line(&mut controller, now, "X0.000004", target, "first jog");
    let now = run_line(
        &mut controller,
        now,
        "X0.000004",
        [3_240_001, 3_220_001],
        "second jog",
    );
    run_line(&mut controller, now, "X-0.000008", target, "return");
}

#[test]
fn long_paths_preserve_omitted_axes_and_reach_every_endpoint() {
    for yaml in [MKS, PCW] {
        trace_path(yaml, Kinematics::CoreXY, [80.0, 80.0]);
        let cartesian = yaml
            .replace("  CoreXY:", "  Cartesian:")
            .replace("    x_scaler: 1.0\n", "")
            .replacen("steps_per_mm: 80.0", "steps_per_mm: 64.0", 1);
        trace_path(&cartesian, Kinematics::Cartesian, [64.0, 80.0]);
    }
}

fn trace_path(yaml: &str, kinematics: Kinematics, steps_per_mm: [f32; 2]) {
    let cfg = STARTUP_PINS.parse(yaml).unwrap();
    assert_eq!(cfg.motion.kinematics, kinematics);
    assert_eq!(cfg.motion.steps_per_mm, steps_per_mm);
    let [scale_a, scale_b] = steps_per_mm.map(f64::from);
    let label = format!("{} {kinematics:?}", cfg.label);
    let mut controller = Controller::new(Some(&cfg), true, Trace::default());
    let mut now = 0;

    // Sweep each axis at a different rate. Hundredths of a millimetre avoid
    // half-step ties at both scales and still exercise sub-step rounding.
    for i in 0..512 {
        let x = f64::from(i * 73 % 1001 - 500) / 100.0;
        let y = f64::from(i * 97 % 997 - 498) / 100.0;
        for (line, [x, y]) in [
            (format!("G00 X{x} Y{y}"), [x, y]),
            (format!("X{}", -x), [-x, y]),
            (format!("G01 X{y} Y{x} F1200"), [y, x]),
            (format!("Y{}", -x), [y, -x]),
        ] {
            let [a, b] = match kinematics {
                Kinematics::CoreXY => [x + y, x - y],
                Kinematics::Cartesian => [x, y],
            };
            let expected = [(a * scale_a).round() as i32, (b * scale_b).round() as i32];
            now = run_line(&mut controller, now, &line, expected, &label);
        }
    }
    run_line(&mut controller, now, "G0 X0 Y0", [0, 0], &label);
}
