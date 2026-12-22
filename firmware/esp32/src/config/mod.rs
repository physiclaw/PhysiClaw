//! Read a machine profile in two passes. Validate all pin assignments before
//! checking motion limits and timing. This lets boot disable a shift register
//! with valid wiring even if its tuning is invalid.
//!
//! The engine and wiring select peripherals. The board label is for reporting.

mod wiring;
mod yaml;

use core::fmt;
pub use wiring::StartupPins;
use wiring::{EngineKind, MotorWiring};
use yaml::Map;

/// A validated machine profile. The label is only used for serial reporting.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Config {
    pub label: Label,
    pub motion: MotionConfig,
    pub engine: Engine,
    pub interlock: Option<Interlock>,
    /// Motor idle delay in milliseconds. Only 255 disables automatic release.
    pub idle_ms: u32,
    pulse_us: u8,
    dir_delay_us: u8,
    pub pwm_pin: u8,
    pwm_hz: u32,
    pub coil: CoilLimits,
    pub invert_dir: [bool; 2],
}

impl Config {
    /// Validated STEP width, in microseconds.
    pub const fn pulse_us(&self) -> u8 {
        self.pulse_us
    }

    /// Minimum DIR setup time before STEP, in microseconds.
    pub const fn dir_delay_us(&self) -> u8 {
        self.dir_delay_us
    }

    pub const fn pwm_hz(&self) -> u32 {
        self.pwm_hz
    }

    /// Wait one full PWM cycle for LEDC to latch the new duty, plus one
    /// tick to cover the fractional phase of the microsecond clock.
    pub const fn pwm_latch_us(&self) -> u32 {
        1_000_000_u32.div_ceil(self.pwm_hz) + 1
    }
}

// The default value of 255 keeps motors enabled. Larger delays are finite.
pub(crate) const NEVER_DISABLE_MS: u32 = 255;

/// Fastest supported step interval, also used to size the pulse reserve.
pub(crate) const MIN_STEP_US: u64 = 75;

/// Independent time limits for continuous solenoid activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoilLimits {
    /// Time above S750.
    pub max_strike_ms: u32,
    /// Total time above S0, including any strike.
    pub max_contact_ms: u32,
}

impl Default for CoilLimits {
    fn default() -> Self {
        Self {
            max_strike_ms: 6_000,
            max_contact_ms: 30_000,
        }
    }
}

impl CoilLimits {
    fn read(text: &str) -> Result<Self, Error> {
        let mut settings = Map::read(text, false)?;
        let mut limits = Self::default();
        if settings.has("max_strike_ms") {
            limits.max_strike_ms = settings.number("max_strike_ms", 1..=u32::MAX)?;
        }
        if settings.has("max_contact_ms") {
            limits.max_contact_ms = settings.number("max_contact_ms", 1..=u32::MAX)?;
        }
        settings.finish()?;
        Ok(limits)
    }
}

/// Owned because the filesystem buffer is released at the end of boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Label([u8; 64]);

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = core::str::from_utf8(&self.0).map_err(|_| fmt::Error)?;
        f.write_str(s.trim_end_matches('\0'))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kinematics {
    CoreXY,
    Cartesian,
}

/// Each pair follows the motor order in the profile. Rates are in mm/min
/// and acceleration is in mm/s². CoreXY converts X and Y into motor space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionConfig {
    pub kinematics: Kinematics,
    pub steps_per_mm: [f32; 2],
    pub max_rate: [f32; 2],
    pub acceleration: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DriverConfig {
    pub address: u8,
    pub run_amps: f32,
    pub hold_amps: f32,
    pub microsteps: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShiftConfig {
    pub clock: u8,
    pub latch: u8,
    pub data: u8,
    pub(crate) disable: u8,
    pub(crate) step: [u8; 2],
    pub(crate) direction: [u8; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmtConfig {
    pub tx: u8,
    pub rx: u8,
    pub disable: u8,
    pub step: [u8; 2],
    pub direction: [u8; 2],
    pub drivers: [DriverConfig; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Engine {
    I2sStatic(ShiftConfig),
    Rmt(RmtConfig),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Interlock {
    pub arm: u8,
    pub idle: u8,
    pub alarm: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Syntax,
    Missing(&'static str),
    Unexpected,
    Value(&'static str),
    MismatchedAxes,
    PinConflict,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax => f.write_str("invalid YAML syntax or file size"),
            Self::Missing(key) => write!(f, "missing setting {key}"),
            Self::Unexpected => f.write_str("unexpected configuration entry"),
            Self::Value(key) => write!(f, "invalid value for {key}"),
            Self::MismatchedAxes => f.write_str("incompatible axis settings"),
            Self::PinConflict => f.write_str("conflicting pin assignments"),
        }
    }
}

impl core::error::Error for Error {}

pub const MAX_CONFIG_BYTES: usize = 4096;

/// Validate a source profile without reserving pins from other profiles.
///
/// # Errors
/// Returns the first syntax, wiring or tuning error.
pub fn parse(text: &str) -> Result<Config, Error> {
    StartupPins::default().parse(text)
}

/// A static register can retain an enable bit across an MCU reset. Preserve
/// disable-only wiring on a tuning failure, never on ambiguous wiring.
#[derive(Debug)]
pub(crate) struct BootError {
    pub reason: Error,
    pub disable_only: Option<ShiftConfig>,
}

impl From<Error> for BootError {
    fn from(reason: Error) -> Self {
        Self {
            reason,
            disable_only: None,
        }
    }
}

impl StartupPins<'_> {
    /// Validate a source profile against the startup pins of a shared image.
    ///
    /// # Errors
    /// Returns the first configuration error, including conflicting pin roles.
    pub fn parse(self, text: &str) -> Result<Config, Error> {
        self.parse_for_boot(text).map_err(|error| error.reason)
    }

    pub(crate) fn parse_for_boot(self, text: &str) -> Result<Config, BootError> {
        // Once every pin is known, a later tuning error may still leave a
        // safe way to disable the motors. A wiring error never does.
        let profile = Profile::read_wiring(text, self)?;
        let disable_only = match profile.motors.engine {
            Engine::I2sStatic(bus) => Some(bus),
            Engine::Rmt(_) => None,
        };
        profile.validate_tuning().map_err(|reason| BootError {
            reason,
            disable_only,
        })
    }
}

// Borrow motion and timing settings until every pin assignment is validated.
struct Profile<'a> {
    label: Label,
    solenoid: Result<Option<&'a str>, Error>,
    kinematics: Result<Option<&'a str>, Error>,
    motors: MotorWiring<'a>,
    interlock: Option<Interlock>,
    pwm_pin: u8,
    pwm: Map<'a>,
    stepping: Map<'a>,
}

impl<'a> Profile<'a> {
    fn read_wiring(text: &'a str, startup: StartupPins<'_>) -> Result<Self, Error> {
        if text.len() > MAX_CONFIG_BYTES {
            return Err(Error::Syntax);
        }
        let mut root = Map::read(text, true)?;
        let label = Label::read(root.value("board")?)?;
        root.value("name")?;
        // A scalar in place of either section is a tuning error. Finish
        // validating the wiring before deciding whether DISABLE is safe.
        let solenoid = root.optional_body("solenoid");
        let kinematics = root.optional_body("kinematics");
        let mut stepping = root.section("stepping")?;
        let kind = EngineKind::parse(stepping.value("engine")?)?;

        let mut pins = wiring::Pins::new(startup);
        let mut pwm = root.section("pwm")?;
        let pwm_pin = pins.pwm(&mut pwm)?;
        let motors = wiring::engine(&mut root, &mut pins, kind)?;
        let interlock = if kind == EngineKind::Rmt || root.has("interlock") {
            Some(wiring::interlock(&mut root, &mut pins)?)
        } else {
            None
        };
        root.finish()?;
        Ok(Self {
            label,
            solenoid,
            kinematics,
            motors,
            interlock,
            pwm_pin,
            pwm,
            stepping,
        })
    }

    fn validate_tuning(mut self) -> Result<Config, Error> {
        let kinematics = Kinematics::read(self.kinematics?)?;
        let motion = motion_limits(kinematics, self.motors.axes)?;

        let idle_ms = idle_delay(&mut self.stepping)?;
        let pulse_us = self.stepping.number("pulse_us", 1..=10)?;
        let dir_delay_us = self.stepping.number("dir_delay_us", 1..=10)?;
        self.stepping.finish()?;

        let pwm_hz = self.pwm.number("pwm_hz", 100..=10_000)?;
        self.pwm.finish()?;

        Ok(Config {
            label: self.label,
            motion,
            engine: self.motors.engine,
            interlock: self.interlock,
            idle_ms,
            pulse_us,
            dir_delay_us,
            pwm_pin: self.pwm_pin,
            pwm_hz,
            coil: CoilLimits::read(self.solenoid?.unwrap_or_default())?,
            invert_dir: self.motors.invert_dir,
        })
    }
}

impl Label {
    fn read(text: &str) -> Result<Self, Error> {
        let mut label = Self([0; 64]);
        if text.is_empty()
            || text.len() > label.0.len()
            || !text.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
        {
            return Err(Error::Value("board"));
        }
        label.0[..text.len()].copy_from_slice(text.as_bytes());
        Ok(label)
    }
}

impl Kinematics {
    fn read(body: Option<&str>) -> Result<Self, Error> {
        // Default to Cartesian. An explicit section must select
        // exactly one supported system, so a typo can't change the motion.
        let Some(text) = body else {
            return Ok(Self::Cartesian);
        };
        let mut section = Map::read(text, false)?;
        let system = if section.has("CoreXY") {
            let mut corexy = section.section("CoreXY")?;
            corexy.optional("x_scaler", "1.0")?;
            corexy.finish()?;
            Self::CoreXY
        } else if section.has("Cartesian") {
            section.section("Cartesian")?.finish()?;
            Self::Cartesian
        } else {
            return Err(Error::Value("kinematics"));
        };
        section.finish()?;
        Ok(system)
    }
}

fn idle_delay(stepping: &mut Map<'_>) -> Result<u32, Error> {
    const KEY: &str = "idle_ms";
    if !stepping.has(KEY) {
        return Ok(NEVER_DISABLE_MS);
    }
    // f64 represents every u32 millisecond value exactly, including in
    // decimal and scientific notation. Reject negative zero as well.
    let value = stepping.number::<f64>(KEY, 0.0..=f64::from(u32::MAX))?;
    if value.is_sign_negative() {
        return Err(Error::Value(KEY));
    }
    Ok(libm::round(value) as u32)
}

fn motion_limits(kinematics: Kinematics, axes: [Map<'_>; 2]) -> Result<MotionConfig, Error> {
    let mut steps = [0.0; 2];
    let mut max_rate = [0.0; 2];
    let mut acceleration = [0.0; 2];
    for (i, mut axis) in axes.into_iter().enumerate() {
        steps[i] = axis.number("steps_per_mm", 1.0..=100_000.0)?;
        max_rate[i] = axis.number("max_rate_mm_per_min", 1.0..=10_000.0)?;
        acceleration[i] = axis.number("acceleration_mm_per_sec2", 0.001..=1_000.0)?;
        if steps[i] * max_rate[i] > 60_000_000.0 / MIN_STEP_US as f32 {
            return Err(Error::Value("max_rate_mm_per_min"));
        }
        axis.number::<f32>("max_travel_mm", 0.001..=100_000.0)?;
        // Both motors share one physical enable line.
        axis.optional("idle_disable", "true")?;
        axis.check("soft_limits", "false")?;
        axis.finish()?;
    }
    if kinematics == Kinematics::CoreXY && steps[0] != steps[1] {
        return Err(Error::MismatchedAxes);
    }
    Ok(MotionConfig {
        kinematics,
        steps_per_mm: steps,
        max_rate,
        acceleration,
    })
}

#[cfg(test)]
#[path = "../../tests/unit/config.rs"]
mod tests;
