extern crate std;
use super::*;
use crate::{
    config::{self, Engine, MIN_STEP_US},
    fixtures::MKS,
};
use std::{collections::VecDeque, format};

const FRAMES_PER_STEP: usize = (MIN_STEP_US / FRAME_US as u64) as usize;

fn profile(yaml: &str) -> (Config, ShiftConfig) {
    let cfg = config::parse(yaml).unwrap();
    let Engine::I2sStatic(wiring) = cfg.engine else {
        panic!("expected static shift register wiring")
    };
    (cfg, wiring)
}

fn timed_profile(setup: u8, width: u8) -> (Config, ShiftConfig) {
    let yaml = MKS
        .replace("dir_delay_us: 1", &format!("dir_delay_us: {setup}"))
        .replace("pulse_us: 4", &format!("pulse_us: {width}"));
    let (cfg, wiring) = profile(&yaml);
    assert_eq!((cfg.dir_delay_us(), cfg.pulse_us()), (setup, width));
    (cfg, wiring)
}

fn run() -> Outputs {
    Outputs {
        armed: true,
        enabled: true,
        ..Outputs::default()
    }
}

#[derive(Default)]
struct Fifo {
    words: VecDeque<u8>,
    shifting: u8,
    latched: u8,
    running: bool,
    low_water: bool,
    fault: bool,
    fail_start: bool,
    stale_completion: bool,
}

impl Fifo {
    fn expect_frames(&mut self, image: u8, count: usize) {
        for _ in 0..count {
            assert_eq!(self.advance(), image);
        }
    }

    fn advance(&mut self) -> u8 {
        assert!(self.running);
        // The serializer holds a word outside the FIFO and repeats it on empty.
        self.latched = self.shifting;
        if let Some(word) = self.words.pop_front() {
            self.shifting = word;
        }
        self.low_water |= self.words.len() < usize::from(WATERMARK);
        self.latched
    }
}

impl Bus for Fifo {
    fn prime(&mut self) -> Option<u32> {
        assert!(!self.running && self.words.is_empty());
        self.running = true;
        self.shifting = 0;
        (!self.fail_start).then_some(40)
    }

    fn enable(&mut self) -> bool {
        assert!(self.running);
        self.latched = self.shifting;
        self.low_water = true;
        self.healthy()
    }

    fn disable(&mut self, image: u8) {
        self.running = false;
        self.words.clear();
        self.latched = image;
    }

    fn write(&mut self, image: u8, frames: u8) {
        assert!(self.running);
        self.words
            .extend(core::iter::repeat_n(image, frames.into()));
        assert!(self.words.len() <= 64);
    }

    fn finish(&mut self) -> bool {
        // The previous low-water indication sticks until explicitly cleared.
        self.low_water = self.stale_completion || self.words.len() < usize::from(WATERMARK);
        self.busy()
    }

    fn busy(&self) -> bool {
        self.running && !self.low_water
    }

    fn healthy(&self) -> bool {
        !self.running || !self.fault
    }
}

fn enable(motors: &mut Motors<Fifo>) {
    assert_eq!(motors.prepare_enable(), Some(40));
    assert!(motors.apply(run()));
}

#[test]
fn a_cutoff_while_priming_leaves_disable_latched_and_cancels_the_handoff() {
    let (cfg, wiring) = profile(MKS);
    let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
    let disabled = 1 << wiring.disable;
    for _ in 0..100 {
        assert_eq!(motors.prepare_enable(), Some(40));
        assert_eq!(motors.bus.latched, disabled);
        assert!(!motors.pulse([1, 1]));
        assert!(motors.apply(Outputs {
            alarm: true,
            ..Outputs::default()
        }));
        assert!(!motors.bus.running);
        assert!(!motors.apply(run())); // The interrupted handoff cannot resume.
        assert_eq!(motors.bus.latched, disabled);
    }
    enable(&mut motors);
    check_pulse(&mut motors, [1, 0], 0x04, 0x06, [1, 1]);
}

#[test]
fn a_failed_prime_never_hands_off_the_latch() {
    let (cfg, wiring) = profile(MKS);
    let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
    motors.bus.fail_start = true;
    assert_eq!(motors.prepare_enable(), None);
    assert!(!motors.bus.running);
    assert!(!motors.apply(run()));
    assert_eq!(motors.bus.latched, 1 << wiring.disable);
}

// Follow the serializer through one minimum step interval. The first
// frame still holds the previous word, then DIR, STEP high, and STEP low.
fn check_pulse(
    motors: &mut Motors<Fifo>,
    steps: [i8; 2],
    rest: u8,
    active: u8,
    [setup, width]: [usize; 2],
) {
    let previous = motors.bus.latched;
    assert!(motors.pulse(steps));
    assert!(motors.busy());
    assert_eq!(motors.bus.advance(), previous);
    motors.bus.expect_frames(rest, setup);
    motors.bus.expect_frames(active, width);
    assert!(motors.busy());
    let remaining = FRAMES_PER_STEP - 1 - setup - width;
    motors.bus.expect_frames(rest, remaining);
    assert!(motors.bus.words.is_empty());
    assert!(motors.healthy());
    assert!(!motors.busy());
}

#[test]
fn bit_assignments_follow_config() {
    let (cfg, mut wiring) = profile(MKS);
    wiring.disable = 7;
    wiring.step.swap(0, 1);
    wiring.direction.swap(0, 1);
    let mut bus = Fifo::default();
    disable(&mut bus, wiring);
    assert_eq!(bus.latched, 0x80);
    let mut motors = Motors::new(bus, &cfg, wiring);
    assert_eq!(motors.bus.latched, 0x80);
    enable(&mut motors);
    check_pulse(&mut motors, [1, 0], 0x40, 0x60, [1, 1]);
    assert!(motors.apply(Outputs::default()));
    assert_eq!(motors.bus.latched, 0x80);
}

#[test]
fn idle_repeats_only_rest_and_the_next_pulse_needs_a_fresh_crossing() {
    let (cfg, wiring) = profile(MKS);
    let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
    assert!(!motors.pulse([1, 1]));
    enable(&mut motors);
    assert_eq!(motors.prepare_enable(), Some(0));
    assert!(motors.apply(run()));
    assert!(motors.pulse([0, 0]));
    assert!(motors.bus.words.is_empty());
    for (steps, rest, active) in [
        ([1, 1], 0x44, 0x66),
        ([1, -1], 0x04, 0x26),
        ([0, -1], 0x04, 0x24),
        ([-1, 0], 0, 0x02),
    ] {
        check_pulse(&mut motors, steps, rest, active, [1, 1]);
        motors.bus.expect_frames(rest, 100_000);
    }
}

#[test]
fn completion_waits_for_the_trailing_edge_for_every_timing() {
    for setup in 1..=10 {
        for width in 1..=10 {
            let (cfg, wiring) = timed_profile(setup, width);
            let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
            enable(&mut motors);
            let frames = [setup, width].map(|us| usize::from(us.div_ceil(FRAME_US)));
            check_pulse(&mut motors, [1, -1], 0x04, 0x26, frames);
        }
    }
}

#[test]
fn longest_pulses_fit_the_fastest_step_interval_across_direction_changes() {
    let (cfg, wiring) = timed_profile(10, 10);
    let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
    enable(&mut motors);
    let directions = [
        ([1, 1], 0x44),
        ([-1, 1], 0x40),
        ([1, -1], 0x04),
        ([-1, -1], 0),
    ];
    // Include every ordered pair, including unchanged directions.
    let pairs = directions
        .into_iter()
        .flat_map(|from| directions.map(|to| [from, to]));
    for (steps, rest) in pairs.flatten().cycle().take(4096) {
        check_pulse(&mut motors, steps, rest, rest | 0x22, [3, 3]);
    }
}

#[test]
fn releasing_the_motors_reports_a_fault_before_the_bus_resets() {
    let (cfg, wiring) = profile(MKS);
    let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
    enable(&mut motors);
    motors.bus.fault = true;
    assert!(!motors.apply(Outputs {
        enabled: false,
        ..run()
    }));
    assert!(!motors.bus.running);
    assert_eq!(motors.bus.latched, 1 << wiring.disable);
}

#[test]
fn failed_enable_reclaims_the_latch_before_returning() {
    let (cfg, wiring) = profile(MKS);
    let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
    assert_eq!(motors.prepare_enable(), Some(40));
    motors.bus.fault = true;
    assert!(!motors.apply(run()));
    assert!(!motors.bus.running);
    assert_eq!(motors.bus.latched, 1 << wiring.disable);
    assert!(!motors.pulse([1, 0]));
}

#[test]
fn a_stale_low_water_flag_cannot_confirm_a_new_pulse() {
    let (cfg, wiring) = profile(MKS);
    let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
    enable(&mut motors);
    motors.bus.stale_completion = true;
    assert!(!motors.pulse([1, 0]));
    assert!(!motors.bus.words.is_empty());
    assert!(motors.apply(Outputs::default()));
    assert!(motors.bus.words.is_empty());
}

#[test]
fn stalled_transfer_is_never_replayed_and_disable_cancels_the_active_step() {
    let (cfg, wiring) = profile(MKS);
    let mut motors = Motors::new(Fifo::default(), &cfg, wiring);
    enable(&mut motors);
    assert!(motors.pulse([1, 1]));
    let queued = motors.bus.words.clone();
    for _ in 0..100 {
        assert!(motors.busy());
        assert!(!motors.pulse([-1, -1]));
    }
    assert_eq!(motors.bus.words, queued);
    for _ in 0..3 {
        motors.bus.advance();
    }
    assert_eq!(motors.bus.latched, 0x66);
    motors.bus.fault = true;
    assert!(!motors.healthy());
    assert!(!motors.apply(run()));
    assert!(motors.apply(Outputs {
        alarm: true,
        ..run()
    }));
    assert_eq!(motors.bus.latched, 1);
    assert!(!motors.busy());
    assert!(motors.bus.words.is_empty());
    assert!(!motors.pulse([1, 1]));

    motors.bus.fault = false;
    enable(&mut motors);
    motors.bus.expect_frames(0, FRAMES_PER_STEP);
    assert!(motors.pulse([-1, -1]));
}
