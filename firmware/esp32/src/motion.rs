//! Cartesian and `CoreXY` line planner. The planner owns *logical* motor
//! steps. Only the board driver knows the electrical direction polarities.
//!
//! `enqueue` converts XY to motor steps and works backward from the queue
//! tail to find safe junction speeds. `next_pulse` works forward, handing one
//! pulse at a time to the queue. Each `Line` sets the speed profile and
//! distributes the steps between the two motors.
//!
//! Feed enters and leaves in mm/min. The planner uses motor-space mm and
//! seconds internally. Fields ending in `_sq` store squared speeds.

mod line;

use crate::{
    config::{Kinematics, MIN_STEP_US, MotionConfig},
    stepper::{Progress, Step, StepFault, Stepper, refill},
};
use libm::roundf;
use line::Line;

const LINE_CAPACITY: usize = 8;
const MAX_AMASS_LEVEL: u32 = 3;
// Opposite endpoints can be 2²⁴ steps apart, the largest range where
// the f32 speed planner represents every integer step count exactly.
const MAX_MOTOR_STEPS: f64 = (1 << 23) as f64;

/// Adaptive multi-axis step smoothing (AMASS) splits an interval into
/// 1, 2, 4 or 8 timing slots. Each slot must still fit a motor pulse.
fn amass_level(interval_us: f32, min_interval_us: f32) -> u32 {
    let mut slot_us = interval_us;
    let mut level = 0;
    while level < MAX_AMASS_LEVEL && slot_us >= 2.0 * min_interval_us {
        slot_us *= 0.5;
        level += 1;
    }
    level
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MotionError {
    Full,
    Invalid,
}

impl MotionConfig {
    fn motor_steps(&self, [x, y]: [i64; 2]) -> Result<[i32; 2], MotionError> {
        let [a, b] = match self.kinematics {
            Kinematics::Cartesian => [x, y],
            Kinematics::CoreXY => [
                x.checked_add(y).ok_or(MotionError::Invalid)?,
                x.checked_sub(y).ok_or(MotionError::Invalid)?,
            ],
        };
        // Keep the decimal coordinates exact through the CoreXY projection.
        // Scale before dividing so a half-step tie rounds away from zero.
        let [scale_a, scale_b] = self.steps_per_mm.map(f64::from);
        let steps = [a as f64 * scale_a, b as f64 * scale_b]
            .map(|v| libm::round(v / f64::from(crate::UNITS_PER_MM)));
        if !steps.iter().all(|v| v.abs() <= MAX_MOTOR_STEPS) {
            return Err(MotionError::Invalid);
        }
        Ok(steps.map(|v| v as i32))
    }

    fn motor_mm(&self, [a, b]: [i32; 2]) -> [f32; 2] {
        [
            a as f32 / self.steps_per_mm[0],
            b as f32 / self.steps_per_mm[1],
        ]
    }
}

pub(crate) struct MotionStatus {
    pub position: [f32; 2],
    pub feed_mm_min: f32,
    pub moving: bool,
}

pub(crate) struct Motion {
    config: MotionConfig,
    min_interval_us: f32,
    // Start of the next plan when idle. StepQueue owns the live position.
    position: [i32; 2],
    lines: [Line; LINE_CAPACITY],
    len: usize,
    // Number of fully queued lines still awaiting confirmation from the driver.
    prepared_lines: usize,
    pending_major: Option<Step>,
    next_speed: f32,
    rounding_error_us: f32,
}

impl Motion {
    pub fn new(config: MotionConfig) -> Self {
        // Bound the shortest pulse spacing directly in motor units. This
        // avoids losing a timer tick to roundoff in the path projections.
        let [rate_a, rate_b] = config.max_rate;
        let [steps_a, steps_b] = config.steps_per_mm;
        let max_steps_per_min = (rate_a * steps_a).max(rate_b * steps_b);
        let min_interval_us = 60_000_000.0 / max_steps_per_min;
        Self {
            config,
            min_interval_us: min_interval_us.max(MIN_STEP_US as f32),
            position: [0; 2],
            lines: [Line::default(); LINE_CAPACITY],
            len: 0,
            prepared_lines: 0,
            pending_major: None,
            next_speed: 0.0,
            rounding_error_us: 0.0,
        }
    }

    pub fn busy(&self) -> bool {
        self.len != 0
    }

    pub fn full(&self) -> bool {
        self.len == LINE_CAPACITY
    }

    /// Report confirmed steps without retiring lines or changing the planner.
    pub fn status(&self, progress: Progress) -> MotionStatus {
        // Convert each motor to mm before undoing CoreXY. This rounding
        // order matters for three-decimal status at half-thousandths.
        let [a, b] = self.config.motor_mm(progress.position);
        let position = match self.config.kinematics {
            Kinematics::Cartesian => [a, b],
            Kinematics::CoreXY => [0.5 * (a + b), 0.5 * (a - b)],
        };
        MotionStatus {
            position,
            // CoreXY feed is already scaled into motor space.
            feed_mm_min: progress.speed * 60.0,
            moving: self.len > progress.finished_lines,
        }
    }

    /// Rebuild the programmed endpoint after a stop. The single-precision
    /// status coordinates are for display and can lose a step on conversion.
    pub fn resume_position(&self) -> [f64; 2] {
        let [a, b] = core::array::from_fn(|i| {
            f64::from(self.position[i]) / f64::from(self.config.steps_per_mm[i])
        });
        match self.config.kinematics {
            Kinematics::Cartesian => [a, b],
            Kinematics::CoreXY => [0.5 * (a + b), 0.5 * (a - b)],
        }
    }

    /// A G92 work origin must fit the same motor step range as a target.
    pub(crate) fn valid_origin(&self, xy: [i64; 2]) -> bool {
        self.config.motor_steps(xy).is_ok()
    }

    /// Append an absolute target in 10⁻⁸ mm. `None` selects a rapid move.
    pub fn enqueue(
        &mut self,
        target_units: [i64; 2],
        feed_mm_min: Option<f32>,
    ) -> Result<(), MotionError> {
        if feed_mm_min.is_some_and(|f| !f.is_finite() || f <= 0.0) {
            return Err(MotionError::Invalid);
        }
        let target = self.config.motor_steps(target_units)?;
        let previous = self.lines[..self.len].last();
        let start = previous.map_or(self.position, |line| line.target);
        if start == target {
            return Ok(());
        }
        if self.full() {
            return Err(MotionError::Full);
        }

        let mut line = Line::new(self.config, start, target, feed_mm_min);
        if let Some(prev) = previous {
            line.entry_limit_sq = prev.junction_sq(&line, self.config.acceleration);
        }
        self.lines[self.len] = line;
        self.len += 1;

        // Work back from the new stop. Already prepared pulses cannot change.
        for i in (self.prepared_lines + 1..self.len).rev() {
            self.lines[i - 1].exit_sq = self.lines[i].max_entry_sq();
        }
        Ok(())
    }

    /// Abort all motion. Subsequent moves start at the last confirmed step.
    pub fn stop(&mut self, position: [i32; 2]) {
        self.position = position;
        self.len = 0;
        self.prepared_lines = 0;
        self.pending_major = None;
        self.next_speed = 0.0;
        self.rounding_error_us = 0.0;
    }

    /// Service the timer on every tick. Only a completion or a low reserve
    /// needs planner work. Return the last pulse time on transition to idle.
    pub fn tick<D>(
        &mut self,
        stepper: &mut impl Stepper<D>,
        device: &mut D,
        now_us: u64,
    ) -> Result<Option<u64>, StepFault> {
        stepper.poll(now_us, device);
        let can_refill = self.prepared_lines < self.len;
        let update = stepper.access(move |queue| queue.service(now_us, can_refill))?;
        let Some(update) = update else {
            return Ok(None);
        };

        let finished = update.finished_lines;
        if finished != 0 {
            self.lines.copy_within(finished..self.len, 0);
            self.len -= finished;
            self.prepared_lines -= finished;
        }
        if self.len == 0 {
            self.position = update.position;
            return Ok(update.last_us);
        }
        if update.refill {
            refill(stepper, now_us, || self.next_pulse())?;
        }
        Ok(None)
    }

    /// Return one pulse and whether it ends the current plan.
    fn next_pulse(&mut self) -> (Step, bool) {
        // A refill may pause after the minor pulse. Send the matching
        // major pulse before advancing the speed profile again.
        let (step, pending_major) = match self.pending_major {
            Some(major) => (major, None),
            None => self.prepare_interval(),
        };
        self.pending_major = pending_major;
        if step.line_end {
            self.prepared_lines += 1;
        }
        let end_of_plan = self.prepared_lines == self.len;
        if end_of_plan {
            self.rounding_error_us = 0.0;
        }
        (step, end_of_plan)
    }

    fn prepare_interval(&mut self) -> (Step, Option<Step>) {
        let line = &mut self.lines[self.prepared_lines];
        let start_speed = self.next_speed;
        let (seconds, end_speed) = line.interval(start_speed);
        self.next_speed = end_speed;

        // Choose the resolution before rounding so a 1 µs variation in
        // delay cannot switch levels at a constant feed.
        let interval_us = (seconds * 1_000_000.0).max(self.min_interval_us);
        let level = amass_level(interval_us, self.min_interval_us);

        // Carry the rounding error forward to preserve average feed. Use
        // roundf because adding 0.5 can shift long intervals by a whole µs.
        let carried_us = interval_us + self.rounding_error_us;
        let delay_us = roundf(carried_us);
        self.rounding_error_us = carried_us - delay_us;
        line.pulses(delay_us as u32, level, start_speed, end_speed)
    }
}

#[cfg(test)]
#[path = "../tests/unit/motion.rs"]
mod tests;
