//! Resolve G-code coordinates and modes before handing a move to the planner.
//!
//! A queued move starts at the previous programmed endpoint. The physical
//! position can lag behind it and is rounded to whole motor steps. Keep the
//! programmed endpoint in the same fixed-point units as the serial commands.
use crate::{
    command::{AxisWords, DistanceMode, ErrorCode, MotionMode, MoveWords},
    motion::{Motion, MotionError},
};

#[derive(Default)]
pub(crate) struct GCodeState {
    distance: DistanceMode,
    mode: MotionMode,
    feed_mm_min: f32,
    target: [i64; 2],
    work_offset: [i64; 2],
}

impl GCodeState {
    pub fn work_offset_mm(&self) -> [f64; 2] {
        self.work_offset
            .map(|v| v as f64 / f64::from(crate::UNITS_PER_MM))
    }

    /// An interrupted move loses its queued endpoint. Keep the existing
    /// work offset and modes until a soft reset or an explicit change.
    pub fn resync(&mut self, position_mm: [f64; 2]) {
        self.target = position_mm.map(|mm| libm::round(mm * f64::from(crate::UNITS_PER_MM)) as i64);
    }

    pub fn reset(&mut self) {
        *self = Self {
            target: self.target,
            ..Self::default()
        };
    }

    pub fn set_modes(&mut self, distance: Option<DistanceMode>, feed_mm_min: Option<f32>) {
        self.distance = distance.unwrap_or(self.distance);
        self.feed_mm_min = feed_mm_min.unwrap_or(self.feed_mm_min);
    }

    /// Validate before waiting for space. A full queue must never postpone an
    /// error while the coil is powered. Only a valid move can return Ok(false).
    pub fn try_enqueue(
        &mut self,
        words: MoveWords,
        motion: &mut Motion,
    ) -> Result<bool, ErrorCode> {
        let distance = words.distance.unwrap_or(self.distance);
        let mode = words.mode.unwrap_or(self.mode);
        let feed_mm_min = words.feed_mm_min.unwrap_or(self.feed_mm_min);
        let planner_feed = match mode {
            MotionMode::Rapid => None,
            MotionMode::Linear if feed_mm_min == 0.0 => return Err(ErrorCode::UndefinedFeedRate),
            MotionMode::Linear => Some(feed_mm_min),
        };

        let base = match distance {
            DistanceMode::Absolute => self.work_offset,
            DistanceMode::Relative => self.target,
        };
        let mut target = self.target;
        for (axis, value) in words.xy.into_iter().enumerate() {
            if let Some(units) = value {
                target[axis] = base[axis] + units;
            }
        }

        // A rejected block must leave the next coordinate-only line unchanged.
        match motion.enqueue(target, planner_feed) {
            Err(MotionError::Invalid) => return Err(ErrorCode::InvalidTarget),
            Err(MotionError::Full) => return Ok(false),
            Ok(()) => {}
        }
        self.target = target;
        self.distance = distance;
        self.mode = mode;
        self.feed_mm_min = feed_mm_min;
        Ok(true)
    }

    /// G92 assigns a work coordinate to the current programmed endpoint.
    /// An omitted axis keeps its exact offset, including fractional steps.
    pub fn try_set_origin(&mut self, xy: AxisWords, motion: &Motion) -> Result<bool, ErrorCode> {
        let work = core::array::from_fn(|axis| {
            xy[axis].unwrap_or(self.target[axis] - self.work_offset[axis])
        });
        if !motion.valid_origin(work) {
            return Err(ErrorCode::InvalidTarget);
        }
        if motion.busy() {
            return Ok(false);
        }
        self.work_offset = core::array::from_fn(|axis| self.target[axis] - work[axis]);
        Ok(true)
    }
}
