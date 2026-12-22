//! Select the configured motor driver once at boot. Both engines expose
//! the same enable, pulse and health checks to the timer.
use crate::{i2s_static, pins::Pins, rmt};
use esp_hal::peripherals::{I2S0, RMT, UART1};
use paw::{
    Outputs,
    config::{Config, Engine},
    stepper::PulseSink,
};

pub enum Motors {
    Rmt(rmt::Motors),
    I2sStatic(i2s_static::Motors),
    Disabled,
}

impl Motors {
    pub fn init(
        profile: Option<&Config>,
        pins: &mut Pins,
        rmt: RMT<'static>,
        uart: UART1<'static>,
        i2s: I2S0<'static>,
        gate_low: bool,
    ) -> (Self, Option<rmt::Drivers>) {
        let Some(cfg) = profile else {
            return (Self::Disabled, None);
        };
        match cfg.engine {
            Engine::Rmt(wiring) => rmt::Motors::init(rmt, uart, pins, cfg, wiring, gate_low)
                .map_or((Self::Disabled, None), |(motors, drivers)| {
                    (Self::Rmt(motors), Some(drivers))
                }),
            Engine::I2sStatic(wiring) => {
                let bus = i2s_static::Bus::init(i2s, pins, wiring);
                let motors = i2s_static::Motors::new(bus, cfg, wiring);
                (Self::I2sStatic(motors), None)
            }
        }
    }

    #[must_use]
    pub fn ready_to_rearm(&self) -> bool {
        match self {
            Self::Rmt(m) => m.ready_to_rearm(),
            Self::I2sStatic(m) => m.healthy(),
            Self::Disabled => false,
        }
    }

    /// Microseconds to wait with the drivers disabled before enabling.
    pub fn prepare_enable(&mut self) -> Option<u32> {
        match self {
            Self::Rmt(_) => Some(0),
            Self::I2sStatic(m) => m.prepare_enable(),
            Self::Disabled => None,
        }
    }

    /// Both drivers must accept the requested enable state before a strike.
    #[must_use]
    pub fn apply(&mut self, state: Outputs) -> bool {
        match self {
            Self::Rmt(m) => m.apply(state),
            Self::I2sStatic(m) => m.apply(state),
            Self::Disabled => !state.motors_enabled(),
        }
    }
}

impl PulseSink for Motors {
    // Keep the timer's dispatch and hardware checks in instruction RAM.
    #[esp_hal::ram]
    fn pulse(&mut self, steps: [i8; 2]) -> bool {
        match self {
            Self::Rmt(m) => m.pulse(steps),
            Self::I2sStatic(m) => m.pulse(steps),
            Self::Disabled => false,
        }
    }

    #[esp_hal::ram]
    fn busy(&self) -> bool {
        match self {
            Self::Rmt(m) => m.busy(),
            Self::I2sStatic(m) => m.busy(),
            Self::Disabled => false,
        }
    }

    #[esp_hal::ram]
    fn healthy(&self) -> bool {
        match self {
            Self::Rmt(m) => m.healthy(),
            Self::I2sStatic(m) => m.healthy(),
            Self::Disabled => false,
        }
    }
}
