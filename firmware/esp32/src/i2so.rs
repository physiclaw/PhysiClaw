//! One FIFO burst per coordinated step. I²S repeats the final inactive
//! word between bursts, even if the foreground stalls.
use crate::{
    Outputs,
    config::{Config, ShiftConfig},
};

// One 32-bit word at 8 MHz. A WS rising edge latches the low byte.
pub const FRAME_US: u8 = 4;
pub const WATERMARK: u8 = 2;

pub trait Bus {
    /// Start transmitting with the latch still disabled. Return the wait
    /// in microseconds before handoff, or None if startup failed.
    fn prime(&mut self) -> Option<u32>;
    /// Hand the latch to I²S only after a complete inactive frame.
    #[must_use]
    fn enable(&mut self) -> bool;
    /// Reclaim the latch and disable immediately, discarding buffered frames.
    fn disable(&mut self, image: u8);
    fn write(&mut self, image: u8, frames: u8);
    /// Arm a fresh low-water event after all words have been queued.
    #[must_use]
    fn finish(&mut self) -> bool;
    fn busy(&self) -> bool;
    fn healthy(&self) -> bool;
}

/// Also usable when the profile has valid wiring but rejected timing.
pub fn disable(bus: &mut impl Bus, pins: ShiftConfig) {
    bus.disable(1 << pins.disable);
}

#[derive(PartialEq, Eq)]
enum State {
    Disabled,
    Priming,
    Enabled,
}

pub struct Motors<B> {
    bus: B,
    state: State,
    rest: u8,
    disable: u8,
    step: [u8; 2],
    dir: [u8; 2],
    invert_dir: [bool; 2],
    setup_frames: u8,
    pulse_frames: u8,
}

impl<B: Bus> Motors<B> {
    pub fn new(mut bus: B, cfg: &Config, pins: ShiftConfig) -> Self {
        let disable = 1 << pins.disable;
        bus.disable(disable);
        Self {
            bus,
            state: State::Disabled,
            rest: 0,
            disable,
            step: pins.step.map(|n| 1 << n),
            dir: pins.direction.map(|n| 1 << n),
            invert_dir: cfg.invert_dir,
            setup_frames: cfg.dir_delay_us().div_ceil(FRAME_US),
            pulse_frames: cfg.pulse_us().div_ceil(FRAME_US),
        }
    }

    /// Wait outside the timer lock. A stop during the wait must reclaim
    /// the bus even though the motors have never been enabled.
    pub fn prepare_enable(&mut self) -> Option<u32> {
        match self.state {
            State::Enabled => return Some(0),
            State::Priming => return None,
            State::Disabled => {}
        }
        let Some(wait_us) = self.bus.prime() else {
            self.bus.disable(self.disable);
            return None;
        };
        self.state = State::Priming;
        self.rest = 0;
        Some(wait_us)
    }

    #[must_use]
    pub fn apply(&mut self, state: Outputs) -> bool {
        let enable = state.motors_enabled();
        if self.state == State::Disabled {
            return !enable;
        }
        if enable && self.state == State::Enabled {
            return self.healthy();
        }
        if enable && self.bus.enable() {
            self.state = State::Enabled;
            return true;
        }
        // Disabling resets the transmitter and clears its fault flags.
        // Report a fault on normal release, but always latch DISABLE.
        let released_cleanly = !enable && (state.alarm || self.healthy());
        self.state = State::Disabled;
        self.bus.disable(self.disable);
        released_cleanly
    }

    #[inline(always)]
    pub fn busy(&self) -> bool {
        self.bus.busy()
    }

    #[inline(always)]
    pub fn healthy(&self) -> bool {
        self.bus.healthy()
    }

    #[inline(always)]
    #[must_use]
    pub fn pulse(&mut self, steps: [i8; 2]) -> bool {
        if self.state != State::Enabled || self.busy() || !self.healthy() {
            return false;
        }
        let mut mask = 0;
        for (i, step) in steps.into_iter().enumerate() {
            if step == 0 {
                continue;
            }
            mask |= self.step[i];
            if (step < 0) ^ self.invert_dir[i] {
                self.rest |= self.dir[i];
            } else {
                self.rest &= !self.dir[i];
            }
        }
        if mask == 0 {
            return true;
        }
        self.bus.write(self.rest, self.setup_frames);
        self.bus.write(self.rest | mask, self.pulse_frames);
        // At the next low-water event the trailing STEP-low word has
        // cleared both the serializer and the external latch.
        self.bus.write(self.rest, WATERMARK + 3);
        self.bus.finish() && self.healthy()
    }
}

#[cfg(test)]
#[path = "../tests/unit/i2so.rs"]
mod tests;
