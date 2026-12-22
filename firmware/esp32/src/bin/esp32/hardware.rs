//! Foreground adapter for the controller. UART traffic and driver verification
//! stay outside the timer lock. Output changes go through the step timer.
use crate::{outputs::Pwm, rmt, step_timer};
use core::fmt;
use esp_hal::{
    Blocking,
    time::Instant,
    uart::{RxError, Uart},
};
use paw::{Device, INPUT_DRAIN_TIMEOUT_US, INPUT_QUIET_US, Outputs};

pub struct Hardware<'a> {
    host: Uart<'static, Blocking>,
    pwm: Pwm<'a>,
    drivers: Option<rmt::Drivers>,
    monitor_drivers: bool,
}

impl<'a> Hardware<'a> {
    pub fn new(host: Uart<'static, Blocking>, pwm: Pwm<'a>, drivers: Option<rmt::Drivers>) -> Self {
        Self {
            host,
            pwm,
            drivers,
            monitor_drivers: false,
        }
    }

    pub fn poll_drivers(&mut self) {
        if self.monitor_drivers
            && let Some(drivers) = &mut self.drivers
            && drivers.poll_status().is_err()
        {
            step_timer::driver_fault();
        }
    }

    pub fn read_byte(&mut self) -> Result<Option<u8>, RxError> {
        let mut byte = [0];
        let n = self.host.read_buffered(&mut byte)?;
        Ok((n != 0).then_some(byte[0]))
    }
}

impl fmt::Write for Hardware<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let mut bytes = text.as_bytes();
        while !bytes.is_empty() {
            // A regular reply fits in the hardware FIFO. A stalled host must
            // never prevent stepping, the coil cutoff, or a reset.
            if !self.host.write_ready() {
                return Err(fmt::Error);
            }
            let n = self.host.write(bytes).map_err(|_| fmt::Error)?;
            if n == 0 {
                return Err(fmt::Error);
            }
            bytes = &bytes[n..];
        }
        Ok(())
    }
}

impl Device for Hardware<'_> {
    fn discard_input(&mut self) -> bool {
        // An empty FIFO between two 115200-baud bytes is normal. Require a
        // quiet interval, bounded well below the 250 ms watchdog timeout.
        let start = Instant::now();
        let mut quiet_since = start;
        let mut clean = true;
        let mut buffer = [0; 128];
        while start.elapsed().as_micros() < INPUT_DRAIN_TIMEOUT_US {
            match self.host.read_buffered(&mut buffer) {
                Ok(0) if quiet_since.elapsed().as_micros() >= INPUT_QUIET_US => return clean,
                Ok(0) => continue,
                Ok(_) => {}
                Err(_) => clean = false,
            }
            quiet_since = Instant::now();
        }
        false
    }

    fn apply(&mut self, state: Outputs) {
        self.monitor_drivers = state.armed;
        step_timer::apply(state, &mut self.pwm);
    }

    fn gate_high(&self) -> bool {
        step_timer::gate_high()
    }

    fn ready_to_rearm(&mut self) -> bool {
        step_timer::ready_to_rearm()
            && self
                .drivers
                .as_mut()
                .is_none_or(|d| d.verify_for_rearm().is_ok())
    }
}
