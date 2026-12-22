//! The foreground owns the PWM channel. Timer1 can force it off via LEDC.
use crate::{interlock::Interlock, motors::Motors, pins::Pins};
use embedded_hal::pwm::SetDutyCycle;
use esp_hal::{
    gpio::DriveMode,
    ledc::{
        Ledc, LowSpeed,
        channel::{self, ChannelIFace},
        timer::{self, TimerIFace},
    },
    peripherals::LEDC,
    time::Rate,
};
use paw::{Outputs, config::Config};

/// StepTimer keeps the cutoff active during motor startup.
pub struct Actuators {
    pub motors: Motors,
    pub gate: Option<Interlock>,
    /// Check the driver even during a stationary hold or a press.
    pub active: bool,
    pub cutoff_us: Option<u64>,
}

impl Actuators {
    pub fn new(motors: Motors, gate: Option<Interlock>) -> Self {
        Self {
            motors,
            gate,
            active: false,
            cutoff_us: None,
        }
    }

    #[inline(always)]
    pub fn gate_allows_motion(&self) -> bool {
        self.gate.as_ref().is_none_or(Interlock::high)
    }

    /// Return the delay before commit, or None if startup failed. During
    /// that delay ARM stays low or GPIO holds the motor disable bit.
    pub fn prepare(&mut self, state: Outputs, pwm: &mut Pwm<'_>) -> Option<u32> {
        if state.pwm == 0 {
            pwm.set(0);
        }
        if state.motors_enabled() {
            return self.motors.prepare_enable();
        }
        Some(self.gate.as_ref().map_or(0, |g| g.arm_delay_us(state)))
    }

    /// Energize the coil only after the motor driver accepts the change.
    #[must_use]
    pub fn commit(&mut self, state: Outputs, pwm: &mut Pwm<'_>) -> bool {
        if !self.apply_gate_and_motors(state) {
            return false;
        }
        if state.pwm != 0 {
            pwm.set(state.pwm);
        }
        self.cutoff_us = state.cutoff_us;
        true
    }

    /// A fault must also cancel an unfinished I²S startup.
    #[esp_hal::ram]
    pub fn cut_power(&mut self) {
        if self.cutoff_us.take().is_some() {
            let pwm = LEDC::regs().lsch(0);
            pwm.duty().reset();
            pwm.conf1().modify(|_, w| w.duty_start().set_bit());
            pwm.conf0().modify(|_, w| w.para_up().set_bit());
        }
        self.apply_gate_and_motors(Outputs {
            alarm: true,
            ..Outputs::default()
        });
    }

    #[esp_hal::ram]
    fn apply_gate_and_motors(&mut self, state: Outputs) -> bool {
        if let Some(gate) = &mut self.gate {
            gate.apply(state);
        }
        self.active = state.motors_enabled() || state.pwm != 0;
        self.motors.apply(state)
    }
}

pub struct Pwm<'a> {
    channel: Option<channel::Channel<'a, LowSpeed>>,
    // Last foreground write. After an interrupt forces LEDC off, the
    // controller disarms and writes zero before it can arm again.
    duty: u16,
}

impl<'a> Pwm<'a> {
    pub fn new(
        ledc: &Ledc<'a>,
        timer: &'a mut timer::Timer<'a, LowSpeed>,
        profile: Option<&Config>,
        pins: &mut Pins,
    ) -> Self {
        timer
            .configure(timer::config::Config {
                duty: timer::config::Duty::Duty12Bit,
                clock_source: timer::LSClockSource::APBClk,
                frequency: Rate::from_hz(profile.map_or(1000, Config::pwm_hz)),
            })
            .expect("validated PWM frequency at 12-bit resolution");

        // Leave the pin low unless the entire profile passed validation.
        let channel = profile.map(|cfg| {
            let mut pwm = ledc.channel(channel::Number::Channel0, pins.take(cfg.pwm_pin));
            pwm.configure(channel::config::Config {
                timer,
                duty_pct: 0,
                drive_mode: DriveMode::PushPull,
            })
            .expect("initialized PWM timer and valid zero duty");
            pwm
        });
        Self { channel, duty: 0 }
    }

    fn set(&mut self, duty: u16) {
        if duty != self.duty
            && let Some(pwm) = &mut self.channel
        {
            pwm.set_duty_cycle_fraction(duty, 1000)
                .expect("validated PWM duty");
            self.duty = duty;
        }
    }
}
