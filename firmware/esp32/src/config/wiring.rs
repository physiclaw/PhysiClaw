//! Validate every pin before initialization. Motor tuning is checked
//! separately so a bad speed can still leave a static shift register off.
use super::{DriverConfig, Engine, Error, Interlock, Map, RmtConfig, ShiftConfig};

/// Early startup drives these pins low, before the filesystem is mounted.
/// A replacement profile may move an actuator to a free GPIO, but must
/// never turn a protected output into a bus, indicator or other actuator.
#[derive(Clone, Copy, Default)]
pub struct StartupPins<'a> {
    pub pwm: &'a [u8],
    pub arm: &'a [u8],
}

impl StartupPins<'_> {
    #[must_use]
    pub fn holds_low(self, pin: u8) -> bool {
        self.pwm.contains(&pin) || self.arm.contains(&pin)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Gpio,
    ShiftBit,
    Pwm,
    Arm,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EngineKind {
    I2sStatic,
    Rmt,
}

impl EngineKind {
    pub(super) fn parse(value: &str) -> Result<Self, Error> {
        match value {
            "I2S_STATIC" => Ok(Self::I2sStatic),
            "RMT" => Ok(Self::Rmt),
            _ => Err(Error::Value("engine")),
        }
    }

    fn motor_pin_role(self) -> Role {
        match self {
            Self::I2sStatic => Role::ShiftBit,
            Self::Rmt => Role::Gpio,
        }
    }
}

/// One set of pin claims for the entire profile, including the bus and interlock.
pub(super) struct Pins<'a> {
    startup: StartupPins<'a>,
    used_gpio: u64,
    used_shift_bits: u64,
}

impl<'a> Pins<'a> {
    pub(super) fn new(startup: StartupPins<'a>) -> Self {
        Self {
            startup,
            used_gpio: 0,
            used_shift_bits: 0,
        }
    }

    fn claim(&mut self, key: &'static str, value: &str, role: Role) -> Result<u8, Error> {
        let prefix = if role == Role::ShiftBit {
            "I2SO."
        } else {
            "gpio."
        };
        let number = value
            .strip_prefix(prefix)
            .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse::<u8>().ok())
            .ok_or(Error::Value(key))?;
        // Shift-register bits and GPIOs have separate numbering spaces.
        let used = match (role, number) {
            (Role::ShiftBit, 0..=7) => &mut self.used_shift_bits,
            (Role::ShiftBit, _) => return Err(Error::Value(key)),
            // Exclude boot straps, flash, UART0, absent and input-only pads.
            (_, 13 | 14 | 16..=19 | 21..=23 | 25..=27 | 32 | 33) => {
                if (role != Role::Pwm && self.startup.pwm.contains(&number))
                    || (role != Role::Arm && self.startup.arm.contains(&number))
                {
                    return Err(Error::PinConflict);
                }
                &mut self.used_gpio
            }
            _ => return Err(Error::Value(key)),
        };
        let bit = 1u64 << number;
        if *used & bit != 0 {
            return Err(Error::PinConflict);
        }
        *used |= bit;
        Ok(number)
    }

    pub(super) fn pwm(&mut self, map: &mut Map<'_>) -> Result<u8, Error> {
        self.claim("output_pin", map.value("output_pin")?, Role::Pwm)
    }

    fn gpio(&mut self, map: &mut Map<'_>, key: &'static str) -> Result<u8, Error> {
        self.claim(key, map.value(key)?, Role::Gpio)
    }
}

pub(super) fn interlock(root: &mut Map<'_>, pins: &mut Pins<'_>) -> Result<Interlock, Error> {
    let mut section = root.section("interlock")?;
    let arm = pins.claim("arm_pin", section.value("arm_pin")?, Role::Arm)?;
    let idle = pins.gpio(&mut section, "idle_pin")?;
    let alarm = pins.gpio(&mut section, "alarm_pin")?;
    section.finish()?;
    Ok(Interlock { arm, idle, alarm })
}

fn tmc_settings(tmc: &mut Map<'_>) -> Result<DriverConfig, Error> {
    let address = tmc.number("addr", 0..=3)?;
    let run_amps = tmc.number("run_amps", 0.05..=0.4)?;
    let hold_amps = tmc.number("hold_amps", 0.05..=run_amps)?;
    let microsteps = tmc.number("microsteps", 1_u16..=256)?;
    if !microsteps.is_power_of_two() {
        return Err(Error::Value("microsteps"));
    }
    tmc.check("uart_num", "1")?;
    tmc.check("r_sense_ohms", "0.100")?;
    tmc.check("run_mode", "StealthChop")?;
    tmc.check("use_enable", "false")?;
    Ok(DriverConfig {
        address,
        run_amps,
        hold_amps,
        microsteps,
    })
}

struct AxisMotor {
    step: u8,
    direction: u8,
    invert_dir: bool,
    driver: Option<DriverConfig>,
}

// Consume only motor0 here. The caller validates the remaining axis tuning
// after all pins in the profile have been claimed.
fn axis_motor(
    axis: &mut Map<'_>,
    pins: &mut Pins<'_>,
    kind: EngineKind,
) -> Result<AxisMotor, Error> {
    let mut motor = axis.section("motor0")?;
    let (mut settings, driver) = match kind {
        EngineKind::I2sStatic => {
            motor.check("hard_limits", "false")?;
            (motor.section("stepstick")?, None)
        }
        EngineKind::Rmt => {
            let mut tmc = motor.section("tmc_2209")?;
            let driver = tmc_settings(&mut tmc)?;
            (tmc, Some(driver))
        }
    };

    let role = kind.motor_pin_role();
    let step = pins.claim("step_pin", settings.value("step_pin")?, role)?;
    let raw = settings.value("direction_pin")?;
    let (pin, invert_dir) = match raw.split_once(':') {
        None => (raw, false),
        Some((pin, "high")) => (pin, false),
        Some((pin, "low")) => (pin, true),
        _ => return Err(Error::Value("direction_pin")),
    };
    let direction = pins.claim("direction_pin", pin, role)?;
    settings.finish()?;
    motor.finish()?;
    Ok(AxisMotor {
        step,
        direction,
        invert_dir,
        driver,
    })
}

pub(super) struct MotorWiring<'a> {
    pub engine: Engine,
    pub axes: [Map<'a>; 2],
    pub invert_dir: [bool; 2],
}

pub(super) fn engine<'a>(
    root: &mut Map<'a>,
    pins: &mut Pins<'_>,
    kind: EngineKind,
) -> Result<MotorWiring<'a>, Error> {
    const DISABLE: &str = "shared_stepper_disable_pin";
    let mut section = root.section("axes")?;
    let raw = section.value(DISABLE)?;
    let disable = pins.claim(
        DISABLE,
        raw.strip_suffix(":high").unwrap_or(raw),
        kind.motor_pin_role(),
    )?;
    let mut axes = [section.section("x")?, section.section("y")?];
    section.finish()?;

    let x = axis_motor(&mut axes[0], pins, kind)?;
    let y = axis_motor(&mut axes[1], pins, kind)?;
    let step = [x.step, y.step];
    let direction = [x.direction, y.direction];
    let engine = match (x.driver, y.driver) {
        (None, None) => {
            let mut bus = root.section("i2so")?;
            let config = ShiftConfig {
                clock: pins.gpio(&mut bus, "bck_pin")?,
                data: pins.gpio(&mut bus, "data_pin")?,
                latch: pins.gpio(&mut bus, "ws_pin")?,
                disable,
                step,
                direction,
            };
            bus.finish()?;
            Engine::I2sStatic(config)
        }
        (Some(x_driver), Some(y_driver)) => {
            if x_driver.address == y_driver.address || x_driver.microsteps != y_driver.microsteps {
                return Err(Error::MismatchedAxes);
            }
            let mut uart = root.section("uart1")?;
            let config = RmtConfig {
                tx: pins.gpio(&mut uart, "txd_pin")?,
                rx: pins.gpio(&mut uart, "rxd_pin")?,
                disable,
                step,
                direction,
                drivers: [x_driver, y_driver],
            };
            uart.check("baud", "115200")?;
            uart.check("mode", "8N1")?;
            uart.finish()?;
            Engine::Rmt(config)
        }
        _ => return Err(Error::MismatchedAxes),
    };
    Ok(MotorWiring {
        engine,
        axes,
        invert_dir: [x.invert_dir, y.invert_dir],
    })
}
