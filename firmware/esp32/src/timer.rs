//! All durations use the caller's wrapping microsecond clock. Compare elapsed
//! time so a poll can skip the rollover tick without missing a deadline.

#[derive(Clone, Copy, Default)]
pub(crate) struct Timer {
    start: u64,
    duration: u64,
}

impl Timer {
    pub(crate) fn new(start: u64, duration: u64) -> Self {
        Self { start, duration }
    }

    pub(crate) fn expired(self, now: u64) -> bool {
        now.wrapping_sub(self.start) >= self.duration
    }

    /// Deadlines are at most `u32::MAX` milliseconds ahead. Signed differences
    /// keep their order even when one falls just after clock rollover.
    pub(crate) fn reached(now: u64, deadline: u64) -> bool {
        now.wrapping_sub(deadline).cast_signed() >= 0
    }

    /// An interrupt can finish a pulse after the foreground sampled the clock.
    pub(crate) fn later(a: u64, b: u64) -> u64 {
        if Self::reached(a, b) { a } else { b }
    }

    pub(crate) fn earlier(a: Option<u64>, b: Option<u64>) -> Option<u64> {
        match (a, b) {
            (Some(x), Some(y)) if Self::reached(y, x) => a,
            _ => b.or(a),
        }
    }

    pub(crate) fn deadline(self) -> u64 {
        self.start.wrapping_add(self.duration)
    }
}
