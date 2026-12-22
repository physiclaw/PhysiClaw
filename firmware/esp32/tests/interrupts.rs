//! Drive the pulse timer independently of the foreground, without sleeping.
mod fixtures;

use fixtures::{MKS, PCW};
use paw::{
    Controller, Device, Outputs, STARTUP_PINS,
    config::Kinematics,
    stepper::{PulseSink, StepFault, StepQueue, Stepper},
};
use std::{
    cell::{Cell, RefCell},
    fmt,
    rc::Rc,
};

type Trip = fn(&mut StepQueue);

#[derive(Default)]
struct Timer {
    queue: RefCell<StepQueue>,
    trip_after_access: Cell<Option<Trip>>,
    fresh_time: Cell<Option<u64>>,
}

fn drop_gate(queue: &mut StepQueue) {
    queue.interrupt(0, &mut Pins::default(), false, None);
}

fn expire_coil(queue: &mut StepQueue) {
    queue.interrupt(0, &mut Pins::default(), true, Some(0));
}

impl Stepper<Pins> for Rc<Timer> {
    fn start_time(&mut self, now_us: u64) -> u64 {
        self.fresh_time.take().unwrap_or(now_us)
    }

    fn access<T>(&mut self, f: impl FnOnce(&mut StepQueue) -> T) -> T {
        let mut queue = self.queue.borrow_mut();
        let result = f(&mut queue);
        // Let the interrupt trip just as the foreground releases the queue.
        if let Some(trip) = self.trip_after_access.take() {
            trip(&mut queue);
        }
        result
    }

    fn settle_completed(&mut self, pins: &Pins) {
        self.queue.borrow_mut().settle(pins);
    }
}

#[derive(Default)]
struct Pins {
    state: Outputs,
    wire: String,
    now: u64,
    width_us: u64,
    fail_on_completion: bool,
    drop_gate: Cell<bool>,
    pulses: Vec<(u64, [i8; 2])>,
}

impl fmt::Write for Pins {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.wire.push_str(text);
        Ok(())
    }
}

impl Device for Pins {
    fn apply(&mut self, state: Outputs) {
        self.state = state;
    }

    fn gate_high(&self) -> bool {
        self.state.armed && !self.drop_gate.take()
    }
}

impl PulseSink for Pins {
    fn pulse(&mut self, delta: [i8; 2]) -> bool {
        assert!(self.state.motors_enabled() && !self.busy());
        assert_ne!(delta, [0, 0]);
        self.pulses.push((self.now, delta));
        true
    }

    fn busy(&self) -> bool {
        self.pulses
            .last()
            .is_some_and(|&(start, _)| self.now.wrapping_sub(start) < self.width_us)
    }

    fn healthy(&self) -> bool {
        !self.fail_on_completion || self.pulses.is_empty() || self.busy()
    }
}

struct Bench {
    ctrl: Controller<Pins, Rc<Timer>>,
    timer: Rc<Timer>,
    interrupts: usize,
}

impl Bench {
    fn new(yaml: &str, mode: Kinematics, width_us: u64) -> Self {
        let mut cfg = STARTUP_PINS.parse(yaml).unwrap();
        cfg.motion.kinematics = mode;
        let pins = Pins {
            now: u64::MAX - 50_000,
            width_us,
            ..Pins::default()
        };
        let timer = Rc::<Timer>::default();
        let ctrl = Controller::with_stepper(Some(&cfg), true, pins, Rc::clone(&timer));
        Self {
            ctrl,
            timer,
            interrupts: 0,
        }
    }

    fn send(&mut self, text: &str) -> &str {
        let start = self.ctrl.device().wire.len();
        let now = self.ctrl.device().now;
        for byte in text.bytes() {
            self.ctrl.receive(byte, now);
        }
        self.ctrl.tick(now);
        &self.ctrl.device().wire[start..]
    }

    fn tick(&mut self) -> &str {
        self.send("")
    }

    fn deadline(&self) -> Option<u64> {
        self.timer.queue.borrow().deadline()
    }

    fn interrupt(&mut self, now: u64) {
        self.interrupts += 1;
        assert!(self.interrupts < 250_000, "timer failed to stop");
        let pins = self.ctrl.device_mut();
        pins.now = now;
        let cutoff = pins.state.cutoff_us;
        self.timer
            .queue
            .borrow_mut()
            .interrupt(now, pins, true, cutoff);
    }

    fn fire(&mut self) {
        self.interrupt(self.deadline().expect("timer unexpectedly stopped"));
    }

    // Only the timer runs until the foreground resumes.
    fn stall(&mut self, us: u64) {
        let start = self.ctrl.device().now;
        while let Some(due) = self.deadline() {
            if due.wrapping_sub(start) > us {
                break;
            }
            self.interrupt(due);
        }
        self.ctrl.device_mut().now = start.wrapping_add(us);
    }

    fn drain_steps(&mut self) {
        while let Some(due) = self.deadline() {
            self.interrupt(due);
        }
    }

    fn assert_alarm(&mut self, reason: StepFault) {
        assert_eq!(self.timer.queue.borrow().fault(), Some(reason));
        assert!(self.deadline().is_none());
        assert_eq!(self.tick(), "ALARM:3\r\n");
    }

    fn assert_driver_lockout(&mut self, x: &str) {
        self.assert_alarm(StepFault::Driver);
        assert!(!self.ctrl.device().state.motors_enabled());
        assert_eq!(self.send("$X\n"), "error:152\r\n");
        let expected = format!("<ConfigAlarm|MPos:{x},0.000,0.000|");
        assert!(self.send("?").starts_with(&expected));
    }
}

fn round_trips(yaml: &str, mode: Kinematics, stall_us: u64) -> Vec<(u64, [i8; 2])> {
    let mut b = Bench::new(yaml, mode, 5);
    for _ in 0..4 {
        assert_eq!(b.send("G0 X100 Y25\n"), "ok\r\n");
        assert_eq!(b.send("G0 X0 Y0\n"), "ok\r\n");
    }
    assert_eq!(b.send("G4 P0\n"), "");
    while let Some(next) = b.deadline() {
        assert!(b.ctrl.awaiting_reply());
        b.interrupt(next);
        b.stall(stall_us);
        b.tick();
    }
    assert_eq!(b.ctrl.device().wire.matches("ok\r\n").count(), 9);
    assert!(b.send("?").starts_with("<Idle|MPos:0.000,0.000,0.000|"));
    std::mem::take(&mut b.ctrl.device_mut().pulses)
}

#[test]
fn foreground_stalls_preserve_every_motor_step_and_timestamp_across_clock_wrap() {
    for yaml in [MKS, PCW] {
        for (mode, steps) in [
            (Kinematics::CoreXY, [10_000, 6_000]),
            (Kinematics::Cartesian, [8_000, 2_000]),
        ] {
            let baseline = round_trips(yaml, mode, 0);
            // A and B need not pulse together. Check all four trips each way.
            for (motor, count) in steps.into_iter().enumerate() {
                for direction in [-1, 1] {
                    let pulses = baseline.iter().filter(|(_, step)| step[motor] == direction);
                    assert_eq!(pulses.count(), 4 * count);
                }
            }
            assert!(
                baseline
                    .windows(2)
                    .all(|w| w[1].0.wrapping_sub(w[0].0) >= 75)
            );
            for stall_us in [3_200, 9_500, 50_000, 59_900] {
                let stalled = round_trips(yaml, mode, stall_us);
                assert_eq!(stalled.len(), baseline.len());
                for (expected, actual) in baseline.iter().zip(stalled) {
                    assert_eq!(*expected, actual);
                }
            }
        }
    }
}

fn fine_profile(yaml: &str, rate_mm_min: u32) -> String {
    yaml.replace("steps_per_mm: 80.0", "steps_per_mm: 100000.0")
        .replace(
            "max_rate_mm_per_min: 10000.0",
            &format!("max_rate_mm_per_min: {rate_mm_min}.0"),
        )
}

#[test]
fn full_rate_from_startup_survives_repeated_foreground_stalls() {
    for yaml in [MKS, PCW] {
        let fine = fine_profile(yaml, 8);
        for mode in [Kinematics::CoreXY, Kinematics::Cartesian] {
            for (profile, line, count) in [(yaml, "G0 X100\n", 8000), (&fine, "G0 X0.1\n", 10000)] {
                for stall_us in [1_000, 50_000] {
                    let mut b = Bench::new(profile, mode, 5);
                    assert_eq!(b.send(line), "ok\r\n");
                    while b.deadline().is_some() {
                        b.stall(stall_us);
                        assert_eq!(b.tick(), "");
                    }
                    assert_eq!(b.ctrl.device().pulses.len(), count);
                    assert!(b.ctrl.device().state.idle);
                }
            }
        }
    }
}

// Two A steps and one B step. At F4 the initial reserve ends after B,
// so the foreground must queue the final A pulse on a later pass.
const SPLIT_MOVE: &str = "G1 X0.019 Y0.006 F4\n";

#[test]
fn barriers_wait_for_the_final_trailing_edge_across_refills() {
    for yaml in [MKS, PCW] {
        for (line, pulses) in [("G0 X0.0125\n", 1), (SPLIT_MOVE, 3)] {
            for (barrier, expected_duty) in [("M5\n", 0), ("G4 P0\n", 500)] {
                let mut b = Bench::new(yaml, Kinematics::CoreXY, 55);
                assert_eq!(b.send(&format!("M3 S500\n{line}")), "ok\r\nok\r\n");
                assert_eq!(b.send(barrier), "");
                while b.deadline().is_some() {
                    assert_eq!(b.tick(), "");
                    assert!(b.ctrl.awaiting_reply());
                    assert_eq!(b.ctrl.device().state.pwm, 500);
                    b.fire();
                }
                assert!(!b.ctrl.device().busy());
                assert_eq!(b.tick(), "ok\r\n");
                assert_eq!(b.ctrl.device().state.pwm, expected_duty);
                assert_eq!(b.ctrl.device().pulses.len(), pulses);
                assert!(b.deadline().is_none());
            }
        }
    }
}

#[test]
fn a_dwell_gets_its_full_duration_after_the_last_pulse_finishes() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 5);
        assert_eq!(b.send("G0 X0.0125\nG4 P0.001\n"), "ok\r\n");
        // The foreground took its clock sample before the interrupt fired.
        let sampled = b.deadline().unwrap().wrapping_sub(1);
        b.drain_steps();
        let confirmed = b.ctrl.device().now;
        b.timer.fresh_time.set(Some(confirmed));
        b.ctrl.tick(sampled);
        b.ctrl.device_mut().now = confirmed.wrapping_add(999);
        assert_eq!(b.tick(), "");
        assert!(b.ctrl.awaiting_reply());
        b.ctrl.device_mut().now = confirmed.wrapping_add(1000);
        assert_eq!(b.tick(), "ok\r\n");
    }
}

#[test]
fn reset_cancels_buffered_motion_and_recovers_at_the_confirmed_step() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        b.send("M3 S500\nG0 X100\nM5\n");
        b.fire();
        let stale = b.deadline().unwrap();
        assert!(b.send("\x18").starts_with("Grbl "));
        b.interrupt(stale);
        assert_eq!(b.ctrl.device().pulses.len(), 1);
        assert!(b.deadline().is_none());
        assert!(b.ctrl.device().state.alarm);
        assert_eq!(b.ctrl.device().state.pwm, 0);
        assert_eq!(b.send("$X\nG0 X0\n"), "ok\r\nok\r\n");
        b.fire();
        b.tick();
        assert!(b.deadline().is_none());
        assert_eq!(b.ctrl.device().pulses[1].1, [-1, -1]);
        assert!(b.send("?").starts_with("<Idle|MPos:0.000,0.000,0.000|"));
    }
}

fn at_cruise(yaml: &str, mode: Kinematics, width_us: u64) -> Bench {
    let mut b = Bench::new(yaml, mode, width_us);
    b.ctrl.device_mut().now = u64::MAX - 200_000;
    b.send("M3 S500\nG0 X100\nM5\n");
    while b.ctrl.device().pulses.len() < 1_500 || b.ctrl.device().busy() {
        b.fire();
        assert_eq!(b.tick(), "");
    }
    let last = b.ctrl.device().pulses.last().unwrap().0;
    assert_eq!(b.deadline().unwrap().wrapping_sub(last), 75);
    b
}

#[test]
fn a_full_speed_underrun_blocks_rearming_even_across_reset() {
    for yaml in [MKS, PCW] {
        for mode in [Kinematics::CoreXY, Kinematics::Cartesian] {
            let mut b = at_cruise(yaml, mode, 5);
            // The timer keeps running across clock wrap while the foreground stalls.
            let before = b.ctrl.device().pulses.len();
            b.stall(60_000);
            assert_eq!(b.ctrl.device().pulses.len() - before, 800);
            assert!(b.deadline().is_some());
            b.stall(1_000);
            b.assert_alarm(StepFault::Underrun);
            let count = b.ctrl.device().pulses.len();
            assert!(!b.ctrl.awaiting_reply());
            assert!(b.send("?").starts_with("<ConfigAlarm|"));
            assert_eq!(b.send("$X\n"), "error:152\r\n");
            assert!(b.send("\x18").starts_with("Grbl "));
            assert_eq!(b.send("$X\n"), "error:152\r\n");
            assert_eq!(b.send("M3S500\nX0\n"), "error:9\r\nerror:9\r\n");
            b.interrupt(b.ctrl.device().now.wrapping_add(100_000));
            assert_eq!(b.ctrl.device().pulses.len(), count);
            assert!(b.deadline().is_none());
            assert!(!b.ctrl.device().state.armed);
            assert_eq!(b.ctrl.device().state.pwm, 0);
        }
    }
}

#[test]
fn a_contact_limit_preempts_buffered_motion_during_a_long_stall() {
    for yaml in [MKS, PCW] {
        let profile = yaml.replace("max_contact_ms: 30000", "max_contact_ms: 50");
        let mut b = Bench::new(&profile, Kinematics::CoreXY, 5);
        b.send("M3 S500\nG0 X100\n");
        let cutoff = b.ctrl.device().state.cutoff_us;
        b.stall(49_999);
        let count = b.ctrl.device().pulses.len();
        assert!(count > 0 && b.deadline().is_some());
        assert_eq!(b.timer.queue.borrow().next_alarm(cutoff), cutoff);
        b.interrupt(cutoff.unwrap());
        b.assert_alarm(StepFault::Timeout);
        assert_eq!(b.ctrl.device().pulses.len(), count);
        assert_eq!(b.ctrl.device().state.pwm, 0);
    }
}

#[test]
fn repeated_interrupt_delays_never_compress_steps_or_change_position() {
    for yaml in [MKS, PCW] {
        for mode in [Kinematics::CoreXY, Kinematics::Cartesian] {
            for width_us in [5, 40] {
                let mut b = Bench::new(yaml, mode, width_us);
                assert_eq!(b.send("G0 X100\n"), "ok\r\n");
                while let Some(due) = b.deadline() {
                    // Sweep 0..74 µs of lateness across launches and completions.
                    let late = (b.interrupts * 37 % 75) as u64;
                    b.interrupt(due.wrapping_add(late));
                    let pins = b.ctrl.device_mut();
                    if pins.busy() && pins.pulses.len().is_multiple_of(3) {
                        // A foreground snapshot can confirm the trailing edge
                        // before the timer gets to its completion check.
                        pins.now = pins.now.wrapping_add(width_us);
                        b.timer.queue.borrow_mut().settle(pins);
                    }
                    assert_eq!(b.tick(), "");
                }
                let pulses = &b.ctrl.device().pulses;
                assert_eq!(pulses.len(), 8_000);
                assert!(pulses.windows(2).all(|p| p[1].0.wrapping_sub(p[0].0) >= 75));
                assert!(b.send("?").starts_with("<Idle|MPos:100.000,0.000,0.000|"));
            }
        }
    }
}

#[test]
fn a_missing_interrupt_cannot_leave_a_motion_barrier_waiting_forever() {
    for yaml in [MKS, PCW] {
        for in_flight in [false, true] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 50_000);
            b.ctrl.device_mut().now = u64::MAX - 8_000;
            assert_eq!(b.send("M3S500\nX1\nG4P0\n"), "ok\r\nok\r\n");
            if in_flight {
                b.fire();
            }
            // Keep polling the foreground across rollover without firing Timer1.
            let due = b.deadline().unwrap();
            b.ctrl.device_mut().now = due.wrapping_add(9_999);
            assert_eq!(b.tick(), "");
            assert!(b.ctrl.awaiting_reply());
            b.ctrl.device_mut().now = due.wrapping_add(10_000);
            assert_eq!(b.tick(), "ALARM:3\r\n");
            assert!(!b.ctrl.awaiting_reply());
            assert!(!b.ctrl.device().state.armed);
            assert_eq!(b.ctrl.device().state.pwm, 0);
            assert_eq!(b.deadline(), None);
            b.interrupt(due.wrapping_add(20_000));
            assert_eq!(b.ctrl.device().pulses.len(), usize::from(in_flight));
            assert!(b.send("?").starts_with("<ConfigAlarm|MPos:0.000,0.000"));
            assert_eq!(b.send("$X\n"), "error:152\r\n");
        }
    }
}

#[test]
fn a_slow_step_may_wait_until_its_own_deadline() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        assert_eq!(b.send("G1X0.0125F1\nG4P0\n"), "ok\r\n");
        let due = b.deadline().unwrap();
        assert!(due.wrapping_sub(b.ctrl.device().now) > 500_000);
        b.ctrl.device_mut().now = due.wrapping_sub(1);
        assert_eq!(b.tick(), "");
        b.fire();
        assert_eq!(b.tick(), "ok\r\n");
        assert_eq!(b.ctrl.device().pulses.len(), 1);
    }
}

#[test]
fn a_stalled_timer_cannot_restart_at_cruise_speed_with_a_full_queue() {
    for yaml in [MKS, PCW] {
        for mode in [Kinematics::CoreXY, Kinematics::Cartesian] {
            for delay in [74, 75, 50_000] {
                let mut b = at_cruise(yaml, mode, 0);
                let count = b.ctrl.device().pulses.len();
                let now = b.deadline().unwrap().wrapping_add(delay);
                b.interrupt(now);
                if delay < 75 {
                    assert_eq!(b.ctrl.device().pulses.len(), count + 1);
                    assert_eq!(b.deadline(), Some(now.wrapping_add(75)));
                } else {
                    assert_eq!(b.ctrl.device().pulses.len(), count);
                    assert_eq!(b.timer.queue.borrow().fault(), Some(StepFault::Underrun));
                    // Reset before the foreground has collected the fault.
                    assert!(b.send("\x18").starts_with("Grbl "));
                    assert_eq!(b.send("$X\n"), "error:152\r\n");
                    assert!(!b.ctrl.device().state.armed);
                }
            }
        }
    }
}

#[test]
fn a_delayed_completion_counts_the_pulse_and_stops_before_its_successor() {
    for yaml in [MKS, PCW] {
        let mut b = at_cruise(yaml, Kinematics::CoreXY, 5);
        b.fire();
        assert!(b.ctrl.device().busy());
        b.interrupt(b.ctrl.device().now.wrapping_add(50_000));
        b.assert_alarm(StepFault::Underrun);
        assert_eq!(b.ctrl.device().pulses.len(), 1_501);
        // The completed pulse advanced X from 18.750 to 18.7625 mm.
        assert!(b.send("?").starts_with("<ConfigAlarm|MPos:18.76"));
    }
}

#[test]
fn a_planned_stop_can_wait_before_starting_the_reversal() {
    for yaml in [MKS, PCW] {
        // The rapid reversal fits in one buffer. The slow move needs a refill.
        for (line, steps_per_leg) in [("G0 X0.0125\nX0\n", 1), ("G1 X0.025 F10\nX0\n", 2)] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
            b.send(line);
            for _ in 0..2 {
                b.interrupt(b.deadline().unwrap().wrapping_add(50_000));
                for _ in 1..steps_per_leg {
                    b.fire();
                }
                assert_eq!(b.tick(), "");
            }
            assert_eq!(b.ctrl.device().pulses.len(), 2 * steps_per_leg);
            assert!(b.send("?").starts_with("<Idle|MPos:0.000,0.000"));
        }
    }
}

#[test]
fn a_driver_fault_takes_priority_over_a_recoverable_stop() {
    for first in [StepFault::Interlock, StepFault::Timeout] {
        let mut b = Bench::new(PCW, Kinematics::CoreXY, 5);
        assert_eq!(b.send("M3 S1000\n"), "ok\r\n");
        let cutoff = b.ctrl.device().state.cutoff_us.unwrap();
        if first == StepFault::Timeout {
            b.interrupt(cutoff);
        } else {
            b.timer
                .queue
                .borrow_mut()
                .stop_on_gate_loss(b.ctrl.device());
        }
        assert_eq!(b.timer.queue.borrow().fault(), Some(first));
        b.timer.queue.borrow_mut().driver_fault();
        b.assert_driver_lockout("0.000");
        assert_eq!(b.ctrl.device().state.pwm, 0);
    }
}

#[test]
fn a_gate_drop_cannot_hide_a_driver_fault_during_hold() {
    for foreground in [true, false] {
        let mut b = Bench::new(PCW, Kinematics::CoreXY, 5);
        assert_eq!(b.send("G0 X0.025\nM3 S500\n"), "ok\r\n");
        b.drain_steps();
        assert_eq!(b.tick(), "ok\r\n");
        let pins = b.ctrl.device_mut();
        pins.fail_on_completion = true;
        let mut queue = b.timer.queue.borrow_mut();
        if foreground {
            queue.stop_on_gate_loss(pins);
        } else {
            queue.interrupt(pins.now, pins, false, pins.state.cutoff_us);
        }
        // Disabling the driver can clear its error flags before the next tick.
        pins.fail_on_completion = false;
        drop(queue);
        b.assert_driver_lockout("0.025");
        assert_eq!(b.ctrl.device().state.pwm, 0);
    }
}

#[test]
fn a_driver_fault_before_launch_or_during_hold_requires_a_restart() {
    for holding in [false, true] {
        let mut b = Bench::new(MKS, Kinematics::CoreXY, 24);
        assert_eq!(b.send("G0 X0.025\n"), "ok\r\n");
        if holding {
            b.drain_steps();
            assert_eq!(b.tick(), "");
        }
        assert!(b.ctrl.device().state.motors_enabled());
        b.timer.queue.borrow_mut().driver_fault();
        b.assert_driver_lockout(if holding { "0.025" } else { "0.000" });
    }
}

#[test]
fn a_driver_error_at_completion_never_advances_position() {
    for yaml in [MKS, PCW] {
        for width_us in [0, 5] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, width_us);
            b.ctrl.device_mut().fail_on_completion = true;
            assert_eq!(b.send("G0 X1\nG4 P0\n"), "ok\r\n");
            b.drain_steps();
            b.assert_driver_lockout("0.000");
            // A stale compare after shutdown must not report the same
            // hardware fault again or clear the restart requirement.
            b.interrupt(b.ctrl.device().now.wrapping_add(100_000));
            assert!(b.send("?").starts_with("<ConfigAlarm|MPos:0.000,0.000"));
            assert_eq!(b.send("$X\n"), "error:152\r\n");
            assert_eq!(b.ctrl.device().pulses.len(), 1);
        }
    }
}

#[test]
fn a_stuck_waveform_stops_the_timer_and_locks_out_new_motion() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, u64::MAX);
        b.send("G0 X1\nG4 P0\n");
        b.drain_steps();
        b.assert_driver_lockout("0.000");
        assert_eq!(b.ctrl.device().pulses.len(), 1);
    }
}

fn idle_us(yaml: &str) -> u64 {
    u64::from(STARTUP_PINS.parse(yaml).unwrap().idle_ms) * 1_000
}

#[test]
fn interrupt_between_clock_sample_and_progress_cannot_release_motors_early() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        b.send("G0 X0.0125\n");
        let due = b.deadline().unwrap();
        b.fire();
        b.ctrl.tick(due.wrapping_sub(1));
        assert!(b.ctrl.device().state.motors_enabled());
        let release = due.wrapping_add(idle_us(yaml));
        b.ctrl.tick(release.wrapping_sub(1));
        assert!(b.ctrl.device().state.motors_enabled());
        b.ctrl.tick(release);
        assert!(!b.ctrl.device().state.motors_enabled());
    }
}

#[test]
fn reset_distinguishes_a_completed_transfer_from_an_uncertain_pulse() {
    for yaml in [MKS, PCW] {
        for finished in [true, false] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 5);
            b.send("X1\n");
            b.fire();
            if finished {
                b.ctrl.device_mut().now += 5;
            }
            b.send("\x18");
            assert!(b.deadline().is_none());
            assert!(!b.ctrl.device().state.motors_enabled());
            if finished {
                assert!(b.send("?").starts_with("<Alarm|MPos:0.013,0.000"));
                assert_eq!(b.send("$X\n"), "ok\r\n");
            } else {
                assert!(b.send("?").starts_with("<ConfigAlarm|MPos:0.000,0.000"));
                assert_eq!(b.send("$X\n"), "error:152\r\n");
            }
        }
    }
}

#[test]
fn draining_between_the_last_two_pulses_is_an_underrun_even_at_zero_exit_speed() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 5);
        assert_eq!(b.send(SPLIT_MOVE), "ok\r\n");
        b.drain_steps();
        let pulses = &b.ctrl.device().pulses;
        assert_eq!(pulses.len(), 2);
        assert_eq!(pulses[0].1, [1, 0]);
        assert_eq!(pulses[1].1, [0, 1]);
        b.assert_alarm(StepFault::Underrun);
    }
}

#[test]
fn draining_exactly_at_a_blended_junction_is_still_an_underrun() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        b.send("G1 X0.025 F10\nX1\n");
        b.fire();
        b.fire();
        b.assert_alarm(StepFault::Underrun);
        assert_eq!(b.ctrl.device().pulses.len(), 2);
        assert!(b.send("?").starts_with("<ConfigAlarm|MPos:0.025,0.000"));
        assert_eq!(b.send("$X\n"), "error:152\r\n");
    }
}

#[test]
fn interlock_and_coil_deadlines_preempt_pulses_without_the_foreground() {
    for yaml in [MKS, PCW] {
        for gate_ok in [false, true] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
            b.send("M3 S1000\nG1 X5 F1\n");
            let first = b.deadline().unwrap();
            let pins = b.ctrl.device_mut();
            let cutoff = pins.state.cutoff_us.unwrap();
            assert_eq!(cutoff.wrapping_sub(pins.now), 6_000_000);
            let mut queue = b.timer.queue.borrow_mut();
            assert_eq!(queue.next_alarm(Some(cutoff)), Some(first));
            assert_eq!(queue.next_alarm(Some(pins.now)), Some(pins.now));
            queue.interrupt(first, pins, gate_ok, Some(first));
            let reason = if gate_ok {
                StepFault::Timeout
            } else {
                StepFault::Interlock
            };
            assert!(pins.pulses.is_empty());
            drop(queue);
            b.assert_alarm(reason);
            assert_eq!(b.ctrl.device().state.pwm, 0);
        }
    }
}

#[test]
fn a_fault_during_refill_preempts_the_waiting_move_acknowledgement() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        let path = "G0 X0.0125\nX1\nX2\nX3\nX4\nX5\nX6\nX7\nX8\n";
        assert_eq!(b.send(path), "ok\r\n".repeat(8));
        assert!(b.ctrl.awaiting_reply());
        b.fire(); // The first line finishes, freeing a planner slot.
        b.timer.trip_after_access.set(Some(drop_gate));
        assert_eq!(b.tick(), "ALARM:3\r\n");
        assert!(!b.ctrl.awaiting_reply());
        assert!(!b.ctrl.device().state.motors_enabled());
        assert_eq!(b.tick(), "");
        assert!(b.send("?").starts_with("<Alarm|MPos:0.013,0.000"));
    }
}

#[test]
fn a_reversal_after_a_stop_keeps_the_full_interval_even_with_a_stale_clock_sample() {
    for yaml in [MKS, PCW] {
        for start in [0, u64::MAX - 7_070] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
            b.ctrl.device_mut().now = start;
            b.send("G0 X0.0125\n");
            let first = b.deadline().unwrap();
            assert_eq!(first.wrapping_sub(start), 7071);
            // The first step was planned from rest to rest. The IRQ drains it
            // after the next loop samples the clock, before refilling.
            for byte in b"X0\n" {
                b.ctrl.receive(*byte, start);
            }
            b.fire();
            b.ctrl.tick(first.wrapping_sub(1));
            assert_eq!(b.deadline(), Some(first.wrapping_add(7071)));
            b.fire();
            b.tick();
            assert!(b.send("?").starts_with("<Idle|MPos:0.000,0.000"));
        }
    }
}

#[test]
fn cutoff_before_the_first_completion_check_only_counts_finished_pulses() {
    for yaml in [MKS, PCW] {
        for width in [5, 55] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, width);
            b.send("M3 S1000\n");
            let cutoff = b.ctrl.device().state.cutoff_us.unwrap();
            b.ctrl.device_mut().now = cutoff.wrapping_sub(7071 + 20);
            b.send("G0 X0.0125\n");
            b.fire();
            assert_eq!(cutoff.wrapping_sub(b.ctrl.device().now), 20);
            b.interrupt(cutoff);
            if width == 5 {
                b.assert_alarm(StepFault::Timeout);
                assert!(b.send("?").starts_with("<Alarm|MPos:0.013,0.000"));
                assert_eq!(b.send("$X\n"), "ok\r\n");
            } else {
                b.assert_alarm(StepFault::Driver);
                assert!(b.send("?").starts_with("<ConfigAlarm|MPos:0.000,0.000"));
                assert_eq!(b.send("$X\n"), "error:152\r\n");
            }
            assert_eq!(b.ctrl.device().state.pwm, 0);
            assert_eq!(b.ctrl.device().pulses.len(), 1);
        }
    }
}

#[test]
fn losing_the_gate_before_confirmation_makes_the_position_uncertain() {
    for foreground in [true, false] {
        let mut b = Bench::new(PCW, Kinematics::CoreXY, 5);
        b.send("G0 X0.0125\n");
        b.fire();
        let pins = b.ctrl.device_mut();
        pins.now += 20;
        assert!(!pins.busy());
        let mut queue = b.timer.queue.borrow_mut();
        if foreground {
            queue.stop_on_gate_loss(pins);
            queue.settle(pins);
        } else {
            queue.interrupt(pins.now, pins, false, None);
        }
        drop(queue);
        b.assert_alarm(StepFault::Driver);
        assert!(b.send("?").starts_with("<ConfigAlarm|MPos:0.000,0.000"));
        assert_eq!(b.send("$X\n"), "error:152\r\n");
    }
}

#[test]
fn a_fault_after_the_last_step_preempts_the_waiting_barrier() {
    for yaml in [MKS, PCW] {
        for barrier in ["G4 P0\n", "M5\n"] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
            b.send("M3 S500\nG0 X0.0125\n");
            assert_eq!(b.send(barrier), "");
            b.fire();
            b.timer.trip_after_access.set(Some(drop_gate));
            assert_eq!(b.tick(), "ALARM:3\r\n");
            assert_eq!(b.ctrl.device().state.pwm, 0);
            assert!(!b.ctrl.awaiting_reply());
            assert_eq!(b.tick(), "");
        }
    }
}

// Launch one pulse 20 µs before the strike cutoff, using the polled timer.
fn polled_pulse(yaml: &str, width_us: u64) -> Controller<Pins> {
    let cfg = STARTUP_PINS.parse(yaml).unwrap();
    let mut ctrl = Controller::new(
        Some(&cfg),
        true,
        Pins {
            width_us,
            ..Pins::default()
        },
    );
    for byte in b"M3 S1000\n" {
        ctrl.receive(*byte, 0);
    }
    let due = ctrl.device().state.cutoff_us.unwrap() - 20;
    let start = due - 7071;
    for byte in b"G0 X0.0125\nG4 P0\n" {
        ctrl.receive(*byte, start);
    }
    ctrl.tick(start);
    ctrl.device_mut().now = due;
    ctrl.tick(due);
    assert_eq!(ctrl.device().pulses.len(), 1);
    assert!(ctrl.awaiting_reply());
    ctrl.device_mut().wire.clear();
    ctrl
}

#[test]
fn status_between_polls_counts_only_completed_pulses_and_keeps_the_barrier() {
    for yaml in [MKS, PCW] {
        for (width, x) in [(5, "0.013"), (55, "0.000")] {
            let mut ctrl = polled_pulse(yaml, width);
            ctrl.device_mut().now += 10;
            ctrl.receive(b'?', ctrl.device().now);
            assert!(
                ctrl.device()
                    .wire
                    .starts_with(&format!("<Run|MPos:{x},0.000"))
            );
            assert!(ctrl.awaiting_reply());
            assert_eq!(ctrl.device().pulses.len(), 1);
        }
    }
}

#[test]
fn polling_releases_a_barrier_as_soon_as_the_pulse_is_confirmed() {
    for yaml in [MKS, PCW] {
        let mut ctrl = polled_pulse(yaml, 5);
        for delay in [4, 1] {
            ctrl.device_mut().now += delay;
            ctrl.tick(ctrl.device().now);
            assert_eq!(ctrl.awaiting_reply(), delay == 4);
        }
        assert_eq!(ctrl.device().wire, "ok\r\n");
    }
}

#[test]
fn polling_and_interrupts_agree_on_position_after_a_reset_or_cutoff() {
    for yaml in [MKS, PCW] {
        for width in [5, 55] {
            for reset in [true, false] {
                let mut ctrl = polled_pulse(yaml, width);
                ctrl.device_mut().now += if reset { 10 } else { 20 };
                let now = ctrl.device().now;
                if reset {
                    ctrl.receive(paw::SOFT_RESET, now);
                } else {
                    ctrl.tick(now);
                }
                assert_eq!(ctrl.device().state.pwm, 0);
                assert!(!ctrl.device().state.motors_enabled());
                ctrl.device_mut().wire.clear();
                ctrl.receive(b'?', now);
                let expected = if width == 5 {
                    "<Alarm|MPos:0.013,0.000"
                } else {
                    "<ConfigAlarm|MPos:0.000,0.000"
                };
                assert!(
                    ctrl.device().wire.starts_with(expected),
                    "{}",
                    ctrl.device().wire
                );
            }
        }
    }
}

#[test]
fn a_reset_checks_the_driver_even_if_the_gate_drops_during_hold() {
    let mut ctrl = polled_pulse(PCW, 5);
    ctrl.device_mut().now += 5;
    let now = ctrl.device().now;
    ctrl.tick(now);
    assert!(!ctrl.awaiting_reply());
    ctrl.device_mut().fail_on_completion = true;
    ctrl.device().drop_gate.set(true);
    ctrl.receive(paw::SOFT_RESET, now);
    ctrl.device_mut().fail_on_completion = false;
    ctrl.receive(b'?', now);
    assert!(ctrl.device().wire.contains("<ConfigAlarm|MPos:0.013,0.000"));
}

#[test]
fn idle_ticks_and_status_share_the_timers_gate_check() {
    struct GatedTimer<'a> {
        queue: StepQueue,
        reads: &'a Cell<usize>,
        trip: &'a Cell<bool>,
    }

    impl Stepper<Pins> for GatedTimer<'_> {
        const CHECKS_GATE_ON_ACCESS: bool = true;

        fn access<T>(&mut self, f: impl FnOnce(&mut StepQueue) -> T) -> T {
            self.reads.set(self.reads.get() + 1);
            if self.trip.take() {
                self.queue.stop_on_gate_loss(&Pins::default());
            }
            f(&mut self.queue)
        }
    }

    let reads = Cell::new(0);
    let trip = Cell::new(false);
    let timer = GatedTimer {
        queue: StepQueue::default(),
        reads: &reads,
        trip: &trip,
    };
    let config = STARTUP_PINS.parse(PCW).unwrap();
    let mut ctrl = Controller::with_stepper(Some(&config), true, Pins::default(), timer);
    // Only the timer reads ARM here. A second read through Device would
    // consume this one-shot drop and trip the controller.
    ctrl.device().drop_gate.set(true);
    reads.set(0);
    ctrl.tick(0);
    assert_eq!(reads.get(), 1);
    ctrl.receive(b'?', 1);
    assert_eq!(reads.get(), 2);
    assert!(ctrl.device().drop_gate.take());

    trip.set(true);
    ctrl.tick(2);
    assert!(ctrl.device().wire.ends_with("ALARM:3\r\n"));
    assert!(!ctrl.device().state.armed);
}

#[test]
fn a_transient_gate_drop_prevents_polling_from_confirming_a_pulse() {
    let mut ctrl = polled_pulse(PCW, 5);
    ctrl.device_mut().now += 10;
    ctrl.device().drop_gate.set(true);
    let now = ctrl.device().now;
    ctrl.tick(now);
    ctrl.receive(b'?', now);
    assert!(
        ctrl.device()
            .wire
            .starts_with("ALARM:3\r\n<ConfigAlarm|MPos:0.000,0.000")
    );
}

#[test]
fn a_latched_fault_preempts_incoming_commands_and_dwell_completion() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        b.send("M3 S500\nG0 X10\n");
        b.drain_steps();
        assert_eq!(b.timer.queue.borrow().fault(), Some(StepFault::Underrun));
        // The timer tripped after the foreground tick, before the line arrived.
        assert_eq!(b.send("X2\n"), "ALARM:3\r\n");
        assert_eq!(b.ctrl.device().state.pwm, 0);

        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        b.send("M3 S500\nG4 P0.001\n");
        assert!(b.ctrl.awaiting_reply());
        b.ctrl.device_mut().now += 1_000;
        b.timer.trip_after_access.set(Some(drop_gate));
        assert_eq!(b.tick(), "ALARM:3\r\n");
        assert_eq!(b.ctrl.device().state.pwm, 0);
    }
}

#[test]
fn an_in_flight_pulse_does_not_shorten_the_sixty_millisecond_reserve() {
    for yaml in [MKS, PCW] {
        // At 100 µs per step the buffer target falls on a pulse boundary.
        let fine = fine_profile(yaml, 6);
        for mode in [Kinematics::CoreXY, Kinematics::Cartesian] {
            let mut b = Bench::new(&fine, mode, 7);
            b.send("G0 X0.1\n");
            b.fire();
            b.stall(6);
            assert!(b.ctrl.device().busy());
            b.tick();
            // The next pulses finish two microseconds sooner. On returning
            // from the stall the foreground sees the trailing edge first.
            b.ctrl.device_mut().width_us = 5;
            b.stall(59_999);
            b.timer.queue.borrow_mut().settle(b.ctrl.device());
            assert_eq!(b.tick(), "");
            assert!(b.deadline().is_some());
        }
    }
}

#[test]
fn a_timer_trip_during_disarm_belongs_to_the_same_alarm() {
    let cases: [(Trip, &str, &str); 2] = [
        (expire_coil, "<Alarm|", "ok\r\n"),
        (StepQueue::driver_fault, "<ConfigAlarm|", "error:152\r\n"),
    ];
    for yaml in [MKS, PCW] {
        for (trip, state, unlock) in cases {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
            assert_eq!(b.send("M3 S1000\nG4 P10\n"), "ok\r\n");
            // The foreground notices the timeout first. Interrupt just after
            // abort takes the queue, before the foreground switches PWM off.
            b.ctrl.device_mut().now = b.ctrl.device().state.cutoff_us.unwrap();
            b.timer.trip_after_access.set(Some(trip));
            assert_eq!(b.tick(), "ALARM:3\r\n");
            let status = b.send("?");
            assert!(
                status.starts_with(state) && status.contains("|FS:0,0|"),
                "{status}"
            );
            assert_eq!(b.send("$X\n"), unlock);
        }
    }
}

#[test]
fn a_realtime_query_reports_a_latched_fault_before_any_status() {
    for yaml in [MKS, PCW] {
        for moving in [false, true] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
            b.send("M3 S1000\n");
            if moving {
                b.send("G0 X10\n");
                b.drain_steps();
            } else {
                b.interrupt(b.ctrl.device().state.cutoff_us.unwrap());
            }
            assert_eq!(b.send("?"), "ALARM:3\r\n");
            let status = b.send("?");
            let state = if moving { "<ConfigAlarm|" } else { "<Alarm|" };
            assert!(status.starts_with(state) && status.contains("|FS:0,0|"));
        }
    }
}

#[test]
fn status_reads_confirmed_pulses_without_consuming_the_idle_transition() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        b.send("G0 X0.025\n");
        b.fire();
        assert!(b.send("?").starts_with("<Run|MPos:0.013,0.000"));
        b.fire();
        let last = b.ctrl.device().now;
        assert!(b.send("?").starts_with("<Idle|MPos:0.025,0.000"));
        assert!(b.ctrl.device().state.motors_enabled());
        b.ctrl.tick(last.wrapping_add(idle_us(yaml)));
        assert!(!b.ctrl.device().state.motors_enabled());
    }
}

#[test]
fn a_gate_drop_after_an_underrun_cannot_weaken_the_lockout() {
    let mut b = Bench::new(PCW, Kinematics::CoreXY, 0);
    b.send("G0 X10\n");
    b.drain_steps();
    assert_eq!(b.timer.queue.borrow().fault(), Some(StepFault::Underrun));

    // The timer cut power. The controller now sees the gate low as well.
    b.ctrl.device().drop_gate.set(true);
    assert_eq!(b.tick(), "ALARM:3\r\n");
    assert_eq!(b.timer.queue.borrow().fault(), None);
    assert!(b.send("?").starts_with("<ConfigAlarm|"));
    assert_eq!(b.send("$X\n"), "error:152\r\n");
}

#[test]
fn an_idle_reset_cannot_rearm_over_a_timer_fault() {
    for after_abort in [false, true] {
        let mut b = Bench::new(PCW, Kinematics::CoreXY, 0);
        // The foreground sees a healthy idle machine, but the gate drops
        // just before or just after the queue hands its fault to the reset.
        if after_abort {
            b.timer.trip_after_access.set(Some(drop_gate));
        } else {
            b.timer
                .queue
                .borrow_mut()
                .stop_on_gate_loss(b.ctrl.device());
        }
        assert!(b.send("\x18").starts_with("Grbl "));
        assert!(!b.ctrl.device().state.armed);
        assert!(b.send("?").starts_with("<Alarm|"));
        assert_eq!(b.send("$X\n"), "ok\r\n");
    }
}

#[test]
fn a_trip_during_reset_cannot_be_acknowledged_as_a_successful_unlock() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        b.send("M3 S1000\n");
        b.timer.trip_after_access.set(Some(drop_gate));
        assert!(b.send("\x18").starts_with("Grbl "));
        assert_eq!(b.send("$X\n"), "ALARM:3\r\n");
        assert!(!b.ctrl.device().state.armed);
        assert_eq!(b.send("$X\n"), "ok\r\n");
    }
}

#[test]
fn a_trip_during_a_command_preempts_its_acknowledgement() {
    for yaml in [MKS, PCW] {
        for input in [
            "M3S500\n",
            "M5\n",
            "X1\n",
            "G4P0\n",
            "$MD\n",
            "$I\n",
            "$/board\n",
        ] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
            b.send("M3S1000\n");
            b.timer.trip_after_access.set(Some(drop_gate));
            assert_eq!(b.send(input), "ALARM:3\r\n", "{input}");
            assert_eq!(b.ctrl.device().state.pwm, 0);
            assert!(!b.ctrl.device().state.armed);
            assert!(b.deadline().is_none());
        }
    }
}

#[test]
fn a_driver_fault_during_hold_blocks_a_strike_but_allows_pwm_off() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
        assert_eq!(b.send("G0 X0.025\n"), "ok\r\n");
        b.drain_steps();
        assert_eq!(b.tick(), "");
        b.ctrl.device_mut().fail_on_completion = true;
        {
            let pins = b.ctrl.device();
            assert!(pins.state.motors_enabled() && !pins.healthy());
            let cutoff = Some(pins.now.wrapping_add(1_000));
            let mut queue = b.timer.queue.borrow_mut();
            assert!(queue.allow_pwm_update(pins.now, pins, true, cutoff, None));
            assert!(!queue.allow_pwm_update(pins.now, pins, true, None, cutoff));
        }
        assert_eq!(b.send("M3 S1000\n"), "ALARM:3\r\n");
        assert_eq!(b.ctrl.device().state.pwm, 0);
        assert!(!b.ctrl.device().state.motors_enabled());
        assert_eq!(b.send("$X\n"), "error:152\r\n");
    }
}

#[test]
fn a_driver_fault_during_a_stationary_press_trips_before_the_cutoff() {
    for yaml in [MKS, PCW] {
        let mut b = Bench::new(yaml, Kinematics::CoreXY, 5);
        assert_eq!(b.send("G0 X0.025\nM3 S500\n"), "ok\r\n");
        b.drain_steps();
        assert_eq!(b.tick(), "ok\r\n");
        assert_eq!(b.ctrl.device().state.pwm, 500);
        assert!(b.deadline().is_none());

        b.ctrl.device_mut().fail_on_completion = true;
        b.interrupt(b.ctrl.device().now.wrapping_add(1_000));
        b.assert_driver_lockout("0.025");
        assert_eq!(b.ctrl.device().state.pwm, 0);
    }
}

#[test]
fn a_hold_fault_survives_status_and_reset_without_repeating_the_alarm() {
    for yaml in [MKS, PCW] {
        for event in ["?", "\x18"] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 5);
            assert_eq!(b.send("G0 X0.025\n"), "ok\r\n");
            b.drain_steps();
            assert_eq!(b.tick(), "");
            b.ctrl.device_mut().fail_on_completion = true;
            let reply = b.send(event);
            if event == "?" {
                assert_eq!(reply, "ALARM:3\r\n");
            } else {
                assert!(reply.starts_with("Grbl "));
            }
            assert!(!b.ctrl.device().state.armed);
            assert!(b.send("?").starts_with("<ConfigAlarm|MPos:0.025,0.000"));
            assert_eq!(b.send("$X\n"), "error:152\r\n");
        }
    }
}

#[test]
fn a_pwm_write_checks_both_deadlines_without_launching_a_due_pulse() {
    for yaml in [MKS, PCW] {
        for (active, requested) in [(Some(0), None), (Some(0), Some(40)), (Some(40), Some(0))] {
            let mut b = Bench::new(yaml, Kinematics::CoreXY, 0);
            b.send("G0 X1\n");
            assert!(b.deadline().unwrap() > b.ctrl.device().now);
            let pins = b.ctrl.device();
            let mut queue = b.timer.queue.borrow_mut();
            assert!(queue.allow_pwm_update(u64::MAX, pins, true, active, requested));
            assert!(!queue.allow_pwm_update(0, pins, true, active, requested));
            assert_eq!(queue.fault(), Some(StepFault::Timeout));
            assert!(queue.deadline().is_none());
            assert!(pins.pulses.is_empty());
        }
    }
}
