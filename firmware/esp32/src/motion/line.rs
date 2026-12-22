//! The motor with more steps on this line is the major motor. It steps
//! at the end of every interval. The minor motor can skip an interval,
//! step at the same time, or step earlier on its own.
//!
//! For example, a 2:1 move with 800 µs intervals and two timing slots
//! steps A at 800 µs, B at 1200 µs, then A at 1600 µs.
use crate::{
    config::{Kinematics, MotionConfig},
    stepper::Step,
};
use core::f32::consts::SQRT_2;
use libm::sqrtf;

const JUNCTION_DEVIATION_MM: f32 = 0.01;

// A path speed v calls for v * |unit[i]| from motor i. The tighter of
// the two motor constraints wins. A stationary motor imposes no limit.
fn projected_limit(limits: [f32; 2], unit: [f32; 2]) -> f32 {
    limits
        .into_iter()
        .zip(unit)
        .filter(|&(_, component)| component != 0.0)
        .map(|(limit, component)| limit / component.abs())
        .fold(f32::INFINITY, f32::min)
}

// Return the direction and length of a nonzero vector.
fn normalize([a, b]: [f32; 2]) -> ([f32; 2], f32) {
    let length = sqrtf(a * a + b * b);
    let scale = 1.0 / length;
    ([a * scale, b * scale], length)
}

#[derive(Clone, Copy, Default)]
pub(super) struct Line {
    pub(super) target: [i32; 2],
    direction: [i8; 2],
    pub(super) major_steps: u32,
    major_steps_left: u32,
    minor_motor: usize,
    minor_steps: i32,
    // Twice the difference between ideal and planned minor steps,
    // scaled by the number of major steps.
    minor_error: i32,

    unit: [f32; 2],
    mm_per_step: f32,
    acceleration: f32,
    cruise_speed: f32,
    cruise_seconds: f32,

    // The corner sets the entry limit. Look-ahead sets the exit speed.
    pub(super) entry_limit_sq: f32,
    pub(super) exit_sq: f32,
    ramp_start_sq: f32,
    ramp_steps: u32,
}

impl Line {
    pub(super) fn new(
        config: MotionConfig,
        start: [i32; 2],
        target: [i32; 2],
        feed_mm_min: Option<f32>,
    ) -> Self {
        debug_assert_ne!(start, target);
        let delta = [target[0] - start[0], target[1] - start[1]];
        let steps = delta.map(i32::unsigned_abs);
        let major_steps = steps[0].max(steps[1]);
        let minor_motor = if steps[0] > steps[1] { 1 } else { 0 };
        let (unit, length_mm) = normalize(config.motor_mm(delta));
        let mm_per_step = length_mm / major_steps as f32;

        // A rapid runs at the motor limit. CoreXY stretches the path by √2,
        // so it needs the same factor on the requested linear feed.
        let max_rate = projected_limit(config.max_rate, unit);
        let requested_rate = match (feed_mm_min, config.kinematics) {
            (None, _) => max_rate,
            (Some(feed), Kinematics::Cartesian) => feed,
            (Some(feed), Kinematics::CoreXY) => feed * SQRT_2,
        };
        // Apply the 1 mm/min minimum feed after kinematic conversion.
        let cruise_speed = requested_rate.min(max_rate).max(1.0) / 60.0;
        Self {
            target,
            direction: delta.map(|d| d.signum() as i8),
            major_steps,
            major_steps_left: major_steps,
            minor_motor,
            minor_steps: steps[minor_motor] as i32,
            unit,
            mm_per_step,
            acceleration: projected_limit(config.acceleration, unit),
            cruise_speed,
            cruise_seconds: mm_per_step / cruise_speed,
            ..Self::default()
        }
    }

    // Limit speed across a turn by the centripetal acceleration of a tangent
    // arc within the junction deviation. The step path still hits the corner.
    pub(super) fn junction_sq(&self, next: &Self, acceleration: [f32; 2]) -> f32 {
        let [a_in, b_in] = self.unit;
        let [a_out, b_out] = next.unit;
        let limit = self.cruise_speed.min(next.cruise_speed);
        if self.unit == next.unit {
            return limit * limit;
        }
        // Keep a full stop at reversals, including nearly opposite moves.
        if a_in * a_out + b_in * b_out < -0.999_999 {
            return 0.0;
        }

        // The difference and sum of the unit vectors have lengths
        // 2 sin(θ/2) and 2 cos(θ/2). Use the chord to avoid subtracting
        // nearly equal numbers in 1 - cos(θ/2) on shallow turns.
        let (normal, chord) = normalize([a_out - a_in, b_out - b_in]);
        let a = a_in + a_out;
        let b = b_in + b_out;
        let cos_half = 0.5 * sqrtf(a * a + b * b);
        let radius = 4.0 * JUNCTION_DEVIATION_MM * cos_half * (1.0 + cos_half) / (chord * chord);
        (radius * projected_limit(acceleration, normal)).min(limit * limit)
    }

    // v² changes by at most 2 a Δx per major step, in either direction.
    fn delta_speed_sq(&self) -> f32 {
        2.0 * self.acceleration * self.mm_per_step
    }

    // The preceding line can exit only as fast as this line can enter.
    // Respect both the corner limit and the distance available to brake.
    pub(super) fn max_entry_sq(&self) -> f32 {
        let braking_sq = self.exit_sq + self.delta_speed_sq() * self.major_steps as f32;
        self.entry_limit_sq.min(braking_sq)
    }

    /// Return (duration in seconds, end speed in mm/s) for one major step.
    pub(super) fn interval(&mut self, start: f32) -> (f32, f32) {
        // After this step we must still be able to brake to the exit speed.
        let change_sq = self.delta_speed_sq();
        let steps_after = self.major_steps_left - 1;
        let braking_sq = self.exit_sq + change_sq * steps_after as f32;
        let cruise_sq = self.cruise_speed * self.cruise_speed;
        if start == self.cruise_speed && braking_sq >= cruise_sq {
            return (self.cruise_seconds, self.cruise_speed);
        }

        // Count from the start of each ramp. Repeatedly squaring the
        // previous rounded speed accumulates drift on high-resolution axes.
        if self.ramp_steps == 0 {
            self.ramp_start_sq = start * start;
        }
        self.ramp_steps += 1;
        let accelerating_sq = self.ramp_start_sq + change_sq * self.ramp_steps as f32;
        let end_limit_sq = braking_sq.min(cruise_sq);
        if accelerating_sq < end_limit_sq {
            // Accelerate for the full interval. Duration is distance / mean speed.
            let end = sqrtf(accelerating_sq);
            return (2.0 * self.mm_per_step / (start + end), end);
        }
        self.ramp_steps = 0;

        // The acceleration and braking ramps can meet *inside* an interval,
        // even on a one-step move from rest to rest. Clip their intersection
        // to the feed limit and traverse any leftover distance at that speed.
        let end = if end_limit_sq == cruise_sq {
            self.cruise_speed
        } else {
            sqrtf(end_limit_sq)
        };
        let peak_sq = (start * start + end_limit_sq + change_sq) * 0.5;
        let seconds = if peak_sq > cruise_sq {
            // A trapezoidal profile adds the time lost on each ramp to the cruise time.
            let up = self.cruise_speed - start;
            let down = self.cruise_speed - end;
            self.cruise_seconds
                + (up * up + down * down) / (2.0 * self.acceleration * self.cruise_speed)
        } else {
            // For a triangle, rationalize (2 * peak - start - end) / acceleration
            // to avoid subtracting nearly equal speeds.
            let delta = start - end;
            (4.0 * self.mm_per_step + delta * delta / self.acceleration)
                / (2.0 * sqrtf(peak_sq) + start + end)
        };
        (seconds.max(self.cruise_seconds), end)
    }

    /// Return pulses in time order. Only an early minor step needs two
    /// queue entries. Their delays must add up to the original interval.
    pub(super) fn pulses(
        &mut self,
        interval_us: u32,
        level: u32,
        start_speed: f32,
        end_speed: f32,
    ) -> (Step, Option<Step>) {
        self.major_steps_left -= 1;
        let mut major_pulse = Step {
            delay_us: interval_us,
            delta: self.direction,
            from_rest: start_speed == 0.0,
            line_end: self.major_steps_left == 0,
            end_speed_bits: end_speed.to_bits(),
        };
        let major = self.major_steps as i32;
        let minor = self.minor_steps;
        if minor == 0 || minor == major {
            return (major_pulse, None);
        }

        // Numbering from 1, minor step j falls at 1/2 + (j - 1/2) * major/minor
        // intervals. Scale its lead over the interval end by 2 * minor to
        // compare whole numbers even at half-slot ties. Ties go later.
        let slots = 1 << level;
        self.minor_error += 2 * minor;
        let scaled_lead = (self.minor_error - major - minor) * slots;
        let half_slot = minor;
        if scaled_lead <= -half_slot {
            // The next minor step belongs to a later interval.
            major_pulse.delta[self.minor_motor] = 0;
            return (major_pulse, None);
        }

        self.minor_error -= 2 * major;
        if slots == 1 || scaled_lead <= half_slot {
            // Both motors step at the interval end.
            return (major_pulse, None);
        }

        // Keep the early pulse inside this interval even if the level changed.
        let lead_slots = ((scaled_lead + half_slot - 1) / (2 * minor)).min(slots - 1);
        let gap_us = ((u64::from(interval_us) * lead_slots as u64) >> level) as u32;

        let mut minor_pulse = major_pulse;
        minor_pulse.delay_us = interval_us - gap_us;
        minor_pulse.delta[1 - self.minor_motor] = 0;
        minor_pulse.line_end = false;

        major_pulse.delay_us = gap_us;
        major_pulse.delta[self.minor_motor] = 0;
        major_pulse.from_rest = false;
        (minor_pulse, Some(major_pulse))
    }
}
