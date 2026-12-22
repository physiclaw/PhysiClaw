//! Shared controller for the ESP32 and the desktop simulator.
//!
//! At boot, [`storage::load`] reads the profile and [`config`] validates the
//! wiring and motion limits. Each binary supplies a clock and a [`Device`].
//!
//! To follow a move such as `G1 X10 F600`, start at [`Controller::receive`].
//! `command` decodes the line, `gcode` resolves the missing Y coordinate,
//! and `motion` queues the move. [`Controller::tick`] prepares pulses
//! for the timer to issue via [`stepper::StepQueue`].
#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

mod coil;
mod command;
pub mod config;
mod controller;
mod gcode;
pub mod i2so;
mod motion;
pub mod stepper;
pub mod storage;
mod timer;
pub mod tmc2209;

#[cfg(test)]
#[path = "../tests/fixtures/mod.rs"]
mod fixtures;

pub use controller::Controller;

// Coordinate resolution shared by the serial decoder and motor projection.
const UNITS_PER_MM: u32 = 100_000_000;

/// Outputs held low at startup, derived from the profiles in build.rs.
pub const STARTUP_PINS: config::StartupPins<'static> = config::StartupPins {
    pwm: include_bytes!(concat!(env!("OUT_DIR"), "/startup_pwm.bin")),
    arm: include_bytes!(concat!(env!("OUT_DIR"), "/startup_arm.bin")),
};

/// Grbl's real-time Ctrl-X command, recognized even inside a line.
pub const SOFT_RESET: u8 = 0x18;

/// Silence required after an abort or reset before accepting fresh commands.
pub const INPUT_QUIET_US: u64 = 2_000;

/// Stay locked if input never goes quiet within this window.
pub const INPUT_DRAIN_TIMEOUT_US: u64 = 100_000;

/// Snapshot sent to the hardware after a state change. Motors can stay
/// enabled during an idle hold. The coil has independent time limits.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Outputs {
    pub armed: bool,
    pub enabled: bool,
    pub pwm: u16,
    /// Absolute deadline on the shared clock, present while PWM is active.
    pub cutoff_us: Option<u64>,
    pub idle: bool,
    pub alarm: bool,
}

impl Outputs {
    pub fn motors_enabled(self) -> bool {
        self.armed && self.enabled && !self.alarm
    }
}

/// The controller writes serial replies through [`core::fmt::Write`].
/// The separate [`stepper::PulseSink`] owns the physical step signals.
pub trait Device: core::fmt::Write {
    /// Update the enable, PWM and interlock signals together.
    fn apply(&mut self, state: Outputs);

    /// Read the physical ARM level on an interlocked machine.
    fn gate_high(&self) -> bool;

    /// Drop queued and in-flight input before announcing a stop or reset.
    /// Unbuffered devices have nothing to drain. Return false if the input
    /// cannot be synchronized, so the controller remains disarmed.
    #[must_use]
    fn discard_input(&mut self) -> bool {
        true
    }

    /// Verify retained driver settings with ARM low, before recovering from a stop.
    /// Devices without programmable drivers have no settings to verify.
    #[must_use]
    fn ready_to_rearm(&mut self) -> bool {
        true
    }
}
