use super::*;
use crate::{
    config,
    fixtures::MKS,
    stepper::{PulseSink, StepQueue},
};

// Keep test paths readable in millimetres. The planner accepts fixed-point
// coordinates, just as it receives them from the serial controller.
fn units(xy: [f64; 2]) -> [i64; 2] {
    xy.map(|mm| (mm * f64::from(crate::UNITS_PER_MM)).round() as i64)
}

impl Motion {
    fn enqueue_mm(&mut self, xy: [f64; 2], feed: Option<f32>) -> Result<(), MotionError> {
        self.enqueue(units(xy), feed)
    }
}

struct Rig {
    plan: Motion,
    queue: StepQueue,
}

#[derive(Default)]
struct Pins {
    last: [i8; 2],
    fail: bool,
}

impl PulseSink for Pins {
    fn pulse(&mut self, delta: [i8; 2]) -> bool {
        self.last = delta;
        !self.fail
    }
}

impl Rig {
    fn new(config: MotionConfig) -> Self {
        Self {
            plan: Motion::new(config),
            queue: StepQueue::default(),
        }
    }

    fn progress(&self) -> Progress {
        self.queue.progress().unwrap()
    }

    fn status(&self) -> MotionStatus {
        self.plan.status(self.progress())
    }

    // Run the timer without giving the planner a turn.
    fn fire(&mut self) -> u64 {
        let due = self.queue.deadline().unwrap();
        self.queue.interrupt(due, &mut Pins::default(), true, None);
        due
    }

    fn step(&mut self) -> [i8; 2] {
        self.tick(self.queue.deadline().expect("missing scheduled pulse"))
    }

    // These moves start at the origin with an even number of steps per motor.
    // A split interval can take two pulses to reach the next major step.
    fn advance_to_midpoint(&mut self) {
        let line = self.plan.lines[0];
        let midpoint = line.target.map(|steps| steps / 2);
        for _ in 0..line.major_steps {
            self.step();
            if self.progress().position == midpoint {
                return;
            }
        }
        panic!(
            "missed midpoint {midpoint:?} on the way to {:?}",
            line.target
        );
    }

    fn tick(&mut self, now: u64) -> [i8; 2] {
        let mut pins = Pins::default();
        self.plan.tick(&mut self.queue, &mut pins, now).unwrap();
        pins.last
    }

    fn stop(&mut self) {
        self.plan.stop(self.queue.abort().position);
    }
}

fn motion_config() -> MotionConfig {
    config::parse(MKS).unwrap().motion
}

fn fine_cartesian_config() -> MotionConfig {
    MotionConfig {
        kinematics: Kinematics::Cartesian,
        steps_per_mm: [100_000.0; 2],
        max_rate: [8.0; 2],
        acceleration: [1000.0; 2],
    }
}

#[test]
fn live_position_advances_without_requesting_planner_work() {
    let mut rig = Rig::new(motion_config());
    assert!(rig.queue.service(0, false).unwrap().is_none());
    rig.plan.enqueue_mm([0.025, 0.0], None).unwrap();
    rig.tick(0);

    let first = rig.fire();
    assert_eq!(rig.status().position, [0.0125, 0.0]);
    assert!(rig.status().moving);
    assert!(rig.queue.service(first, false).unwrap().is_none());

    let last = rig.fire();
    assert!(!rig.status().moving);
    let update = rig.queue.service(last, false).unwrap().unwrap();
    assert_eq!(update.finished_lines, 1);
    assert_eq!(update.last_us, Some(last));
    assert!(!update.refill);
    assert!(rig.queue.service(last, false).unwrap().is_none());
}

#[test]
fn a_single_tick_retires_completed_lines_and_starts_new_work() {
    let mut rig = Rig::new(motion_config());
    for x in [0.025, 0.050] {
        rig.plan.enqueue_mm([x, 0.0], None).unwrap();
    }
    rig.tick(0);
    let mut now = 0;
    for _ in 0..rig.queue.pending() {
        now = rig.fire();
    }
    assert_eq!(rig.progress().finished_lines, 2);
    rig.plan.enqueue_mm([0.075, 0.0], None).unwrap();
    rig.tick(now);
    assert_eq!(rig.plan.len, 1);
    assert!(rig.queue.deadline().is_some());
    drain(&mut rig);
    assert_eq!(rig.plan.position, [6, 6]);
}

#[test]
fn the_timer_starts_only_after_priming_and_rechecks_faults_before_arming() {
    struct Startup {
        queue: StepQueue,
        trip: bool,
    }

    impl Stepper<Pins> for Startup {
        fn access<T>(&mut self, f: impl FnOnce(&mut StepQueue) -> T) -> T {
            assert_eq!(self.queue.deadline(), None);
            f(&mut self.queue)
        }

        fn start_time(&mut self, now_us: u64) -> u64 {
            // The first pulse plus 800 intervals at 75 µs cover the reserve.
            assert_eq!(self.queue.pending(), 801);
            if self.trip {
                self.queue.interlock_lost();
            }
            now_us.wrapping_add(500)
        }
    }

    for trip in [false, true] {
        let mut plan = Motion::new(fine_cartesian_config());
        plan.enqueue_mm([0.1, 0.0], None).unwrap();
        let mut timer = Startup {
            queue: StepQueue::default(),
            trip,
        };
        let now = u64::MAX - 400;
        let result = plan.tick(&mut timer, &mut Pins::default(), now);
        if trip {
            assert_eq!(result, Err(StepFault::Interlock));
            assert_eq!(timer.queue.deadline(), None);
        } else {
            assert_eq!(result, Ok(None));
            assert_eq!(timer.queue.deadline(), Some(now.wrapping_add(500 + 142)));
        }
    }
}

// Fire one pulse to request a refill, then let the timer consume more
// between the progress snapshot and the first push.
fn interrupt_refill(rig: &mut Rig, pulses_after_snapshot: usize) {
    struct Timer<'a> {
        queue: &'a mut StepQueue,
        pulses_after_snapshot: usize,
    }

    impl Stepper<Pins> for Timer<'_> {
        fn access<T>(&mut self, f: impl FnOnce(&mut StepQueue) -> T) -> T {
            let result = f(self.queue);
            for _ in 0..core::mem::take(&mut self.pulses_after_snapshot) {
                let due = self.queue.deadline().unwrap();
                self.queue.interrupt(due, &mut Pins::default(), true, None);
            }
            result
        }
    }

    let now = rig.fire();
    let mut timer = Timer {
        queue: &mut rig.queue,
        pulses_after_snapshot,
    };
    rig.plan
        .tick(&mut timer, &mut Pins::default(), now)
        .unwrap();
}

#[test]
fn refill_restores_the_reserve_after_interrupts_consume_most_of_it() {
    let mut rig = Rig::new(fine_cartesian_config());
    rig.plan.enqueue_mm([0.1, 0.0], None).unwrap();
    rig.tick(0);
    let reserve = rig.queue.pending();
    interrupt_refill(&mut rig, reserve - 2); // Only the final pulse remains.
    assert_eq!(rig.queue.pending(), reserve);
    drain(&mut rig);
    assert_eq!(rig.plan.position, [10_000, 0]);
}

#[test]
fn refill_restarts_the_timer_if_the_previous_move_drains_during_planning() {
    let mut rig = Rig::new(fine_cartesian_config());
    rig.plan.enqueue_mm([0.001, 0.0], None).unwrap();
    rig.tick(0);
    assert_eq!(rig.queue.pending(), 100);
    rig.plan.enqueue_mm([0.1, 0.0], None).unwrap();
    interrupt_refill(&mut rig, 99);
    assert!(rig.queue.deadline().is_some());
    drain(&mut rig);
    assert_eq!(rig.plan.position, [10_000, 0]);
}

fn drain(rig: &mut Rig) -> u64 {
    let min_us = rig.plan.min_interval_us as u64;
    let mut now = 0;
    // Each planned interval can emit at most two pulses.
    let lines = &rig.plan.lines[..rig.plan.len];
    let max_pulses = lines.iter().map(|line| 2 * line.major_steps).sum::<u32>();
    if rig.queue.deadline().is_none() {
        assert_eq!(rig.tick(now), [0, 0]);
    }
    for _ in 0..max_pulses {
        let Some(due) = rig.queue.deadline() else {
            break;
        };
        assert!(due >= now + min_us, "deadline {due} after {now}");
        assert_ne!(rig.tick(due), [0, 0]);
        now = due;
    }
    assert!(!rig.plan.busy());
    assert_eq!(rig.queue.deadline(), None);
    now
}

#[test]
fn jog_phases_give_the_expected_motor_steps() {
    for (xy, expected) in [
        ([1.0, 0.0], [80_i32, 80]),
        ([0.0, 1.0], [80, -80]),
        ([1.0, 1.0], [160, 0]),
        ([1.0, -1.0], [0, 160]),
        ([-0.25, -1.0], [-100, 60]),
    ] {
        let mut rig = Rig::new(motion_config());
        rig.plan.enqueue_mm(xy.map(f64::from), None).unwrap();
        assert_eq!(rig.status().position, [0.0, 0.0]);
        let mut motors = [0_i32; 2];
        let n = expected[0].abs().max(expected[1].abs());
        assert_eq!(rig.tick(0), [0, 0]);
        for _ in 0..expected[0].abs() + expected[1].abs() {
            if !rig.plan.busy() {
                break;
            }
            let step = rig.step();
            assert_ne!(step, [0, 0]);
            for j in 0..2 {
                motors[j] += i32::from(step[j]);
            }
            // Between staggered pulses, the other motor can be one step away.
            assert!((motors[0] * expected[1] - motors[1] * expected[0]).abs() <= n);
        }
        assert_eq!(motors, expected);
        assert_eq!(rig.status().position, xy);
        assert!(!rig.plan.busy());
        rig.plan.enqueue_mm([0.0, 0.0], None).unwrap();
        drain(&mut rig);
        assert_eq!(rig.status().position, [0.0, 0.0]);
    }
}

#[test]
fn cartesian_moves_respect_independent_calibration_rates_and_feed() {
    let config = MotionConfig {
        kinematics: Kinematics::Cartesian,
        steps_per_mm: [40.0, 160.0],
        max_rate: [1200.0, 600.0],
        acceleration: [100.0, 200.0],
    };
    for (xy, feed, steps, rate, duration) in [
        ([10.0, 0.0], None, [400, 0], 1200, 700_000),
        ([0.0, -10.0], None, [0, -1600], 600, 1_050_000),
        // The 50 mm diagonal is limited by Y speed and X acceleration.
        // G1 F600 runs below that limit with no CoreXY feed multiplier.
        ([30.0, -40.0], Some(900.0), [1200, -6400], 750, 4_075_000),
        ([30.0, -40.0], Some(600.0), [1200, -6400], 600, 5_060_000),
    ] {
        let mut rig = Rig::new(config);
        assert_eq!(rig.plan.min_interval_us, 625.0);
        rig.plan.enqueue_mm(xy.map(f64::from), feed).unwrap();
        rig.tick(0);
        rig.advance_to_midpoint();
        assert_eq!(rig.status().position, xy.map(|v| v * 0.5));
        assert_eq!(roundf(rig.status().feed_mm_min) as u32, rate);
        assert!(drain(&mut rig).abs_diff(duration) < 100);
        assert_eq!(rig.plan.position, steps);
        assert_eq!(rig.status().position, xy);
    }
}

#[test]
fn origins_and_targets_share_the_configured_motor_step_bounds() {
    let mut motion = Motion::new(MotionConfig {
        kinematics: Kinematics::Cartesian,
        steps_per_mm: [64.0, 128.0],
        max_rate: [600.0; 2],
        ..motion_config()
    });
    assert!(motion.valid_origin(units([131_072.0, -65_536.0])));
    for xy in [
        units([131_073.0, 0.0]),
        units([0.0, -65_537.0]),
        [i64::MAX, 0],
    ] {
        assert!(!motion.valid_origin(xy));
        assert_eq!(motion.enqueue(xy, None), Err(MotionError::Invalid));
    }
    let corexy = Motion::new(motion_config());
    assert!(corexy.valid_origin(units([60_000.0, 0.0])));
    assert!(!corexy.valid_origin(units([60_000.0, 60_000.0])));
    assert!(!corexy.valid_origin(units([60_000.0, -60_000.0])));
}

#[test]
fn every_short_line_tracks_both_signed_motors_through_half_step_ties() {
    let config = motion_config();
    for a in -16_i32..=16 {
        for b in -16_i32..=16 {
            let major_steps = a.abs().max(b.abs());
            if major_steps == 0 {
                continue;
            }
            let mut line = Line::new(config, [0; 2], [a, b], None);
            let mut position = [0; 2];
            for i in 1..=major_steps {
                let (step, extra) = line.pulses(MIN_STEP_US as u32, 0, 1.0, 1.0);
                assert!(extra.is_none());
                for ((actual, step), delta) in position.iter_mut().zip(step.delta).zip([a, b]) {
                    *actual += i32::from(step);
                    // Compare to the exact rational position i * delta / major_steps.
                    // Rounding ties must favor the starting point in either direction.
                    let error = *actual * major_steps - i * delta;
                    assert!(2 * error.abs() <= major_steps, "A={a} B={b} step={i}");
                    if 2 * error.abs() == major_steps {
                        assert_eq!(error.signum(), -delta.signum(), "A={a} B={b} step={i}");
                    }
                }
            }
            assert_eq!(position, [a, b]);
        }
    }
}

#[test]
fn smoothing_changes_level_only_when_another_halving_fits() {
    // Use a fractional minimum to catch rounding before level selection.
    let min_us = 75.25;
    for (interval_us, level) in [
        (150.49, 0),
        (150.50, 1),
        (300.99, 1),
        (301.00, 2),
        (601.99, 2),
        (602.00, 3),
        (1_000_000.0, 3),
    ] {
        assert_eq!(amass_level(interval_us, min_us), level, "{interval_us} µs");
    }
}

#[test]
fn smoothing_places_each_minor_step_within_half_a_slot_of_its_ideal_time() {
    let config = motion_config();
    let slot_us = MIN_STEP_US as i32;
    for level in 0..=MAX_AMASS_LEVEL {
        let interval_us = slot_us << level;
        for major in 2..=64 {
            for minor in 1..major {
                let mut line = Line::new(config, [0; 2], [major, -minor], None);
                let mut minor_count = 0;
                let mut elapsed_us = 0;
                for interval in 1..=major {
                    let start_speed = if interval == 1 { 0.0 } else { 1.0 };
                    let (first, second) = line.pulses(interval_us as u32, level, start_speed, 1.0);
                    for pulse in core::iter::once(first).chain(second) {
                        assert!(pulse.delay_us >= slot_us as u32);
                        assert_eq!(pulse.from_rest, elapsed_us == 0);
                        elapsed_us += pulse.delay_us as i32;
                        assert_eq!(pulse.line_end, elapsed_us == major * interval_us);
                        assert_ne!(pulse.delta, [0, 0]);
                        if pulse.delta[1] != 0 {
                            assert_eq!(pulse.delta[1], -1);
                            minor_count += 1;
                            // Scale times by 2 * minor to check half-slot ties exactly.
                            let ideal = ((2 * minor_count - 1) * major + minor) * interval_us;
                            let error = 2 * minor * elapsed_us - ideal;
                            let half_slot = slot_us * minor;
                            assert!(error > -half_slot && error <= half_slot);
                        }
                    }
                    assert_eq!(elapsed_us, interval * interval_us);
                    assert_eq!(second.unwrap_or(first).delta[0], 1);
                }
                assert_eq!(minor_count, minor);
            }
        }
    }
}

#[test]
fn changing_resolution_keeps_each_motor_on_path_and_every_interval_intact() {
    let config = motion_config();
    for major in 2..=64 {
        for minor in 1..major {
            let mut line = Line::new(config, [0; 2], [-minor, major], None);
            let mut position = [0_i32; 2];
            let levels = [3, 2, 1, 0, 1, 2, 3, 0];
            for level in levels.into_iter().cycle().take(major as usize) {
                // Force uneven slot lengths when the interval is split.
                let interval_us = ((MIN_STEP_US as u32) << level) + 7;
                let (first, second) = line.pulses(interval_us, level, 1.0, 1.0);
                let mut elapsed_us = 0;
                for pulse in core::iter::once(first).chain(second) {
                    assert!(pulse.delay_us >= MIN_STEP_US as u32);
                    elapsed_us += pulse.delay_us;
                    position[0] += i32::from(pulse.delta[0]);
                    position[1] += i32::from(pulse.delta[1]);
                    let path_error = position[0] * major + position[1] * minor;
                    assert!(path_error.abs() <= major);
                }
                assert_eq!(elapsed_us, interval_us);
            }
            assert_eq!(position, [-minor, major]);
        }
    }
}

#[test]
fn minor_steps_use_finer_timing_at_lower_feeds_without_retiming_the_major_motor() {
    // A:B = 8:3. At cruise, three minor steps span eight major intervals.
    // With eight slots their spacing varies by at most one eighth of an interval.
    for (feed, slots) in [(10_000.0, 1), (3_000.0, 2), (1_500.0, 4), (600.0, 8)] {
        let mut rig = Rig::new(motion_config());
        rig.plan.enqueue_mm([55.0, 25.0], Some(feed)).unwrap();
        rig.tick(0);
        let mut previous = [0; 2];
        let mut shortest = [u64::MAX; 2];
        let mut longest = [0; 2];
        for _ in 0..8_800 {
            let Some(due) = rig.queue.deadline() else {
                break;
            };
            let delta = rig.tick(due);
            for i in 0..2 {
                if delta[i] == 0 {
                    continue;
                }
                if (3000..=3400).contains(&rig.progress().position[0]) {
                    let gap = due - previous[i];
                    shortest[i] = shortest[i].min(gap);
                    longest[i] = longest[i].max(gap);
                }
                previous[i] = due;
            }
        }
        assert_eq!(rig.plan.position, [6400, 2400]);
        assert!(!rig.plan.busy());
        assert!(longest[0] - shortest[0] <= 1);
        let spread = longest[1] - shortest[1];
        assert!(
            spread.abs_diff(shortest[0] / slots) <= 2,
            "F{feed} {spread}"
        );
    }
}

// These CoreXY coordinates give two steps on A and one on B.
fn two_to_one_move(feed: Option<f32>) -> Rig {
    let mut rig = Rig::new(motion_config());
    rig.plan.enqueue_mm([0.019, 0.006], feed).unwrap();
    rig.tick(0);
    rig
}

#[test]
fn stopping_discards_the_rest_of_a_split_interval() {
    for (count, expected) in [(0, [1, 1]), (2, [2, 2])] {
        // At F4 the gap from A to B exceeds 60 ms, leaving the last A pending.
        let mut rig = two_to_one_move(Some(4.0));
        assert_eq!(rig.queue.pending(), 2);
        assert_eq!(rig.plan.prepared_lines, 0);
        for _ in 0..count {
            rig.step();
        }
        rig.stop();
        let [x, y] = rig.plan.resume_position();
        rig.plan.enqueue_mm([x + 0.0125, y], None).unwrap();
        assert_eq!(drain(&mut rig), 7071);
        assert_eq!(rig.plan.position, expected);
    }
}

#[test]
fn split_pulses_preserve_position_with_or_without_a_refill() {
    for (feed, queued) in [(None, 3), (Some(4.0), 2)] {
        let mut rig = two_to_one_move(feed);
        assert_eq!(rig.queue.pending(), queued);
        assert_eq!(rig.step(), [1, 0]);
        assert_eq!(rig.step(), [0, 1]);
        assert!(rig.plan.busy());
        assert_eq!(rig.step(), [1, 0]);
        assert_eq!(rig.plan.position, [2, 1]);
        assert!(!rig.plan.busy());
        rig.plan.enqueue_mm([0.050, 0.013], None).unwrap();
        drain(&mut rig);
        assert_eq!(rig.plan.position, [5, 3]);
        // The Y coordinate rounds to 0.012 here, while 2 / 160 rounds to 0.013.
        assert_eq!(rig.status().position, [0.050, 0.012_499_999]);
    }
}

#[test]
fn slow_single_motor_move_preserves_integral_microsecond_delays() {
    let mut rig = Rig::new(MotionConfig {
        steps_per_mm: [1.0; 2],
        ..motion_config()
    });
    // Two symmetric intervals, each longer than 2^23 microseconds.
    rig.plan.enqueue_mm([1.0, 1.0], Some(4.2)).unwrap();
    rig.tick(0);
    let first = rig.queue.deadline().unwrap();
    assert_eq!(rig.tick(first), [1, 0]);
    let last = rig.queue.deadline().unwrap();
    assert_eq!(first, last - first);
    assert_eq!(rig.tick(last), [1, 0]);
    assert!(!rig.plan.busy());
}

#[test]
fn long_high_resolution_ramps_keep_smooth_intervals() {
    let mut rig = Rig::new(MotionConfig {
        kinematics: Kinematics::CoreXY,
        steps_per_mm: [4000.0; 2],
        max_rate: [200.0; 2],
        acceleration: [0.001; 2],
    });
    // A symmetric triangular move. Peak velocity is sqrt(a * 200).
    rig.plan.enqueue_mm([200.0, 0.0], None).unwrap();
    let mut now = 0;
    assert_eq!(rig.tick(now), [0, 0]);
    for _ in 0..800_000 {
        let due = rig.queue.deadline().unwrap();
        // No step may be faster than the 559.017 µs peak interval.
        assert!(due >= now + 559);
        assert_eq!(rig.tick(due), [1, 1]);
        now = due;
    }
    assert!(!rig.plan.busy());
    // 2 * sqrt(200 / 0.001) seconds, within 0.1 ms.
    assert!(now.abs_diff(894_427_191) <= 100, "{now}");
}

#[test]
fn intervals_match_motor_limits_and_cartesian_feed() {
    for (xy, feed, duration) in [
        // 100 mm at 166.67 mm/s plus a 166.67 ms ramp penalty.
        ([100.0, 0.0], None, 766_667),
        ([100.0, 0.0], Some(60_000.0), 766_667),
        // At 45° one motor has to travel twice as far.
        ([50.0, 50.0], None, 766_667),
        // F3000 = 50 mm/s on a 50 mm path. The faster motor travels
        // 70 mm and reaches 70 mm/s, giving 70 ms of ramp penalty.
        ([30.0, 40.0], Some(3000.0), 1_070_000),
        ([0.0125, 0.0], None, 7071),
    ] {
        let mut rig = Rig::new(motion_config());
        rig.plan.enqueue_mm(xy, feed).unwrap();
        let elapsed = drain(&mut rig);
        assert!(elapsed.abs_diff(duration) < 2000, "{xy:?}, {elapsed}");
    }
}

#[test]
fn reported_feed_uses_the_motor_space_rate_after_corexy_scaling_and_limits() {
    // Both the synchronized and staggered F600 moves report FS:849,0.
    // On a rapid, X drives both motors, while X=Y drives only A.
    for (target, feed, expected) in [
        ([20.0, 0.0], Some(600.0), 849),
        ([30.0, 10.0], Some(600.0), 849),
        ([100.0, 0.0], None, 14_142),
        ([50.0, 50.0], Some(60_000.0), 10_000),
    ] {
        let mut rig = Rig::new(motion_config());
        rig.plan.enqueue_mm(target, feed).unwrap();
        rig.tick(0);
        rig.advance_to_midpoint();
        assert_eq!(roundf(rig.status().feed_mm_min) as u32, expected);
        drain(&mut rig);
        assert_eq!(rig.status().feed_mm_min, 0.0);
    }
}

#[test]
fn changed_profile_retimes_and_rescales_each_motor() {
    let config = MotionConfig {
        kinematics: Kinematics::CoreXY,
        steps_per_mm: [40.0; 2],
        max_rate: [1200.0, 600.0], // A 20 mm/s, B 10 mm/s
        acceleration: [100.0, 200.0],
    };
    for (xy, steps, duration) in [
        // Each diagonal drives only one motor. Add v/a to distance/v
        // to account for acceleration and deceleration.
        ([5.0, 5.0], [400, 0], 700_000),
        ([5.0, -5.0], [0, 400], 1_050_000),
        // B limits speed and A limits acceleration, even on a line
        // where B takes fewer steps than A.
        ([10.0, 0.0], [400, 400], 1_100_000),
        ([8.0, 2.0], [400, 240], 766_667),
    ] {
        let mut rig = Rig::new(config);
        rig.plan.enqueue_mm(xy.map(f64::from), None).unwrap();
        let elapsed = drain(&mut rig);
        assert!(elapsed.abs_diff(duration) < 100, "{xy:?}, {elapsed}");
        assert_eq!(rig.plan.position, steps);
        assert_eq!(rig.status().position, xy);
    }
    // A right turn from +X to -Y reverses only motor A. Its own
    // acceleration therefore governs the speed at this junction.
    let mut motion = Motion::new(config);
    motion.enqueue_mm([10.0, 0.0], None).unwrap();
    motion.enqueue_mm([10.0, -10.0], None).unwrap();
    assert!((motion.lines[0].exit_sq - 2.4142).abs() < 0.001);
}

#[test]
fn resuming_a_cartesian_move_keeps_an_omitted_axis_stationary() {
    let mut rig = Rig::new(fine_cartesian_config());
    rig.plan.position = [6_405_000, 0];
    rig.queue.set_position(rig.plan.position);
    let [x, _] = rig.plan.resume_position();
    rig.plan.enqueue_mm([x, 0.1], None).unwrap();
    drain(&mut rig);
    assert_eq!(rig.plan.position, [6_405_000, 10_000]);
}

#[test]
fn a_substep_jog_at_a_large_position_stays_below_half_a_step() {
    let config = fine_cartesian_config();
    for sign in [-1, 1] {
        let steps = |mm| {
            config
                .motor_steps(units([f64::from(sign) * mm, 0.0]))
                .unwrap()[0]
        };
        assert_eq!(steps(80.000_004), sign * 8_000_000);
        assert_eq!(steps(80.000_006), sign * 8_000_001);
    }
}

#[test]
fn junction_speed_respects_asymmetric_acceleration_at_shallow_turns_and_near_reversals() {
    for (a, accel_b) in [(713, 0.5), (-713, 0.5), (1000, 0.1)] {
        let config = MotionConfig {
            acceleration: [1000.0, accel_b],
            ..motion_config()
        };
        let incoming = Line::new(config, [-80, 0], [0, 0], None);
        let outgoing = Line::new(config, [0, 0], [a, 1], None);
        // Independent reference from the turn angle. The normal has
        // components (-sin(half), cos(half)) for an incoming +A move.
        let half = 0.5 * 1.0_f64.atan2(f64::from(a));
        let radius = 0.01 * half.cos() / (1.0 - half.cos());
        let acceleration = (1000.0 / half.sin()).min(f64::from(accel_b) / half.cos());
        let expected_sq = radius * acceleration;
        let speed_sq = f64::from(incoming.junction_sq(&outgoing, config.acceleration));
        assert!(
            (speed_sq / expected_sq - 1.0).abs() < 0.000_1,
            "{a}: {speed_sq} vs {expected_sq}"
        );
    }
}

#[test]
fn lookahead_slows_for_a_one_in_a_thousand_change_in_direction() {
    let mut rig = Rig::new(MotionConfig {
        acceleration: [1000.0, 0.1],
        ..motion_config()
    });
    // Motor A moves 100 mm on each line. B moves only on the second.
    rig.plan.enqueue_mm([50.0, 50.0], None).unwrap();
    rig.plan.enqueue_mm([100.05, 99.95], None).unwrap();
    // At this angle the 0.01 mm junction deviation allows about 89.44 mm/s.
    assert!((rig.plan.lines[0].exit_sq.sqrt() - 89.44).abs() < 0.01);
    drain(&mut rig);
    assert_eq!(rig.plan.position, [16_000, 8]);
}

#[test]
fn lookahead_brakes_before_a_reversal_but_blends_straight_segments() {
    let config = motion_config();
    let mut whole = Rig::new(config);
    whole.plan.enqueue_mm([60.0, 0.0], None).unwrap();
    let mut split = Rig::new(config);
    for x in [10.0, 30.0, 59.0, 60.0] {
        split.plan.enqueue_mm([x, 0.0], None).unwrap();
    }
    assert!(drain(&mut split).abs_diff(drain(&mut whole)) < 100);
    let mut back = Rig::new(config);
    for x in [59.0, 60.0, 0.0] {
        back.plan.enqueue_mm([x, 0.0], None).unwrap();
    }
    // One millimeter before the reversal, only 2*a*distance remains.
    assert!((back.plan.lines[0].exit_sq - 4000.0).abs() < 0.1);
    assert_eq!(back.plan.lines[1].exit_sq, 0.0);
    assert!(drain(&mut back).abs_diff(2 * 526_667) < 1000);
}

#[test]
fn appending_a_corner_preserves_the_scheduled_step_and_limits_exit_speed() {
    let mut rig = Rig::new(motion_config());
    rig.plan.enqueue_mm([25.0, 0.0], None).unwrap();
    rig.tick(0);
    for _ in 0..800 {
        rig.step();
    }
    assert_eq!(rig.status().position, [10.0, 0.0]);
    let due = rig.queue.deadline();
    rig.plan.enqueue_mm([25.0, 25.0], None).unwrap();
    assert_eq!(rig.queue.deadline(), due);
    // A right-angle turn reverses B while A continues forward. The
    // allowable motor-plane speed is √(1000 * 0.01 * (1 + √2)) mm/s.
    assert!((rig.plan.lines[0].exit_sq - 24.142).abs() < 0.001);
    drain(&mut rig);
    assert_eq!(rig.status().position, [25.0, 25.0]);
}

#[test]
fn late_ticks_do_not_burst_and_abort_keeps_emitted_position() {
    let mut rig = Rig::new(motion_config());
    rig.plan.enqueue_mm([10.0, 10.0], None).unwrap();
    rig.plan.enqueue_mm([0.0, 0.0], None).unwrap();
    assert_eq!(rig.tick(0), [0, 0]);
    assert_eq!(rig.tick(1), [0, 0]);
    assert_eq!(rig.tick(999_999), [1, 0]);
    assert_eq!(rig.tick(1_000_000), [0, 0]);
    rig.stop();
    assert!(!rig.plan.busy());
    assert_eq!(rig.tick(2_000_000), [0, 0]);
    assert_eq!(rig.status().position, [0.00625, 0.00625]);
    rig.plan.enqueue_mm([0.0, 0.0], None).unwrap();
    assert_eq!(drain(&mut rig), 7071);
    assert_eq!(rig.status().position, [0.0, 0.0]);
}

#[test]
fn failed_last_pulse_discards_an_already_scheduled_following_line() {
    let mut rig = Rig::new(motion_config());
    rig.plan.enqueue_mm([0.0125, 0.0], None).unwrap();
    rig.plan.enqueue_mm([1.0, 0.0], None).unwrap();
    rig.tick(0);
    let mut pins = Pins {
        fail: true,
        ..Pins::default()
    };
    let due = rig.queue.deadline().unwrap();
    assert_eq!(
        rig.plan.tick(&mut rig.queue, &mut pins, due),
        Err(StepFault::Driver)
    );
    assert_eq!(pins.last, [1, 1]);
    assert_eq!(rig.queue.fault(), Some(StepFault::Driver));
    rig.stop();
    assert_eq!(rig.status().position, [0.0; 2]);
    assert_eq!(rig.queue.deadline(), None);
    assert_eq!(rig.status().feed_mm_min, 0.0);
    assert!(!rig.plan.busy());
}

#[test]
fn refused_moves_and_substep_targets_cannot_corrupt_the_queue() {
    let mut rig = Rig::new(motion_config());
    for invalid in [i64::MIN, i64::MAX, i64::MAX / 2] {
        assert_eq!(
            rig.plan.enqueue([invalid, 1], None),
            Err(MotionError::Invalid)
        );
    }
    for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(
            rig.plan.enqueue_mm([1.0; 2], Some(invalid)),
            Err(MotionError::Invalid)
        );
    }
    rig.plan.enqueue_mm([0.001; 2], None).unwrap();
    assert!(!rig.plan.busy());
    for x in 1..=LINE_CAPACITY {
        rig.plan.enqueue_mm([x as f64, 0.0], None).unwrap();
    }
    assert!(rig.plan.full());
    assert_eq!(rig.plan.enqueue_mm([0.0; 2], None), Err(MotionError::Full));
    drain(&mut rig);
    assert_eq!(rig.status().position, [LINE_CAPACITY as f32, 0.0]);
}
