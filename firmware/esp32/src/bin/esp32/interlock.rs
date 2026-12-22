//! Read the physical ARM pad after each transition. LEDs follow state changes.
use crate::{clock, pins::Pins};
use esp_hal::gpio::{Flex, Level, Output};
use paw::{Outputs, config};

pub struct Interlock {
    arm: Flex<'static>,
    /// Requested ARM level, independent of the GPIO latch and pad readback.
    pub expected_high: bool,
    idle: Output<'static>,
    alarm: Output<'static>,
    pwm_latch_us: u32,
}

impl Interlock {
    pub fn new(pins: &mut Pins, io: config::Interlock, pwm_latch_us: u32) -> Self {
        let mut arm = pins.output(io.arm, Level::Low).into_flex();
        arm.set_input_enable(true);
        clock::delay_us(1);
        Self {
            arm,
            expected_high: false,
            idle: pins.output(io.idle, Level::Low),
            alarm: pins.output(io.alarm, Level::Low),
            pwm_latch_us,
        }
    }

    pub fn high(&self) -> bool {
        self.arm.is_high()
    }

    pub fn commanded_high(&self) -> bool {
        self.arm.is_set_high()
    }

    /// LEDC must latch zero duty before ARM rises. Keep ARM low while
    /// the foreground waits for the next PWM boundary.
    pub fn arm_delay_us(&self, state: Outputs) -> u32 {
        if state.armed && !state.alarm && !state.enabled && state.pwm == 0 && !self.commanded_high()
        {
            self.pwm_latch_us
        } else {
            0
        }
    }

    pub fn apply(&mut self, state: Outputs) {
        let was_high = self.commanded_high();
        let armed = state.armed && !state.alarm;
        if !armed {
            self.arm.set_low();
        } else if !self.expected_high && self.arm_delay_us(state) != 0 {
            self.arm.set_high();
        }
        self.expected_high = armed;
        if was_high != self.commanded_high() {
            // Let the pad settle before the timer lock allows another read.
            clock::delay_us(1);
        }
        self.idle.set_level(Level::from(state.idle));
        self.alarm.set_level(Level::from(state.alarm));
    }
}
