//! Format real-time status and read-only settings for the serial host.
//! Status uses emitted steps, even when the planner has queued more moves.
use super::{ArmState, Controller, Stepper};
use crate::{
    Device,
    command::{ErrorCode, Query},
};

impl<D: Device, S: Stepper<D>> Controller<D, S> {
    fn state(&self, moving: bool) -> &'static str {
        match self.arm_state {
            ArmState::RestartRequired => "ConfigAlarm",
            ArmState::UnlockRequired => "Alarm",
            ArmState::Armed if moving || self.awaiting_reply() => "Run",
            ArmState::Armed => "Idle",
        }
    }

    pub(super) fn status(&mut self, now_us: u64) {
        if self.arm_state == ArmState::Armed {
            if self.coil.poll_timeout(now_us) || self.gate_lost_before_access() {
                self.alarm();
                return;
            }
            self.stepper.settle_completed(&self.device);
        }
        let Ok(progress) = self.stepper.access(|queue| queue.progress()) else {
            self.alarm();
            return;
        };
        let motion = self.motion.status(progress);
        let [x, y] = motion.position;
        let [ox, oy] = self.gcode.work_offset_mm().map(|mm| mm as f32);
        let state = self.state(motion.moving);
        let (kind, x, y) = if self.report_work {
            ("WPos", x - ox, y - oy)
        } else {
            ("MPos", x, y)
        };
        let feed = motion.feed_mm_min;
        let pwm = self.coil.duty();
        let prefix = format_args!("<{state}|{kind}:{x:.3},{y:.3},0.000|FS:{feed:.0},{pwm}");
        // Stagger offset and override fields. A spindle change requests
        // overrides, but WCO has priority when both fields are due.
        if self.wco_countdown == 0 {
            self.wco_countdown = if motion.moving { 29 } else { 9 };
            self.override_countdown = self.override_countdown.saturating_sub(1);
            self.reply(format_args!("{prefix}|WCO:{ox:.3},{oy:.3},0.000>\r\n"));
            return;
        }
        self.wco_countdown -= 1;
        if self.override_countdown == 0 {
            self.override_countdown = if motion.moving { 19 } else { 9 };
            let accessory = if self.coil.spindle().is_some() {
                "|A:S"
            } else {
                ""
            };
            self.reply(format_args!("{prefix}|Ov:100,100,100{accessory}>\r\n"));
        } else {
            self.override_countdown -= 1;
            self.reply(format_args!("{prefix}>\r\n"));
        }
    }

    pub(super) fn answer(&mut self, query: Query) -> Result<(), ErrorCode> {
        use Query::{BoardLabel, GatePin, Identity, IdleDelay, Pins};
        match query {
            Identity => self.acknowledge(concat!("[VER:Paw ", env!("CARGO_PKG_VERSION"), ":]\r\n")),
            BoardLabel => match self.label {
                Some(label) => self.acknowledge(format_args!("$/board={label}\r\n")),
                None => self.acknowledge("$/board=unconfigured\r\n"),
            },
            IdleDelay => {
                let ms = self.idle_ms.ok_or(ErrorCode::ConfigurationInvalid)?;
                self.acknowledge(format_args!("$/stepping/idle_ms={ms}\r\n"));
            }
            GatePin => match (self.label, self.gate_pin) {
                (None, _) => return Err(ErrorCode::ConfigurationInvalid),
                (_, Some(pin)) => {
                    self.acknowledge(format_args!("$/interlock/arm_pin=gpio.{pin}\r\n"))
                }
                (_, None) => self.acknowledge("$/interlock/arm_pin=NO_PIN\r\n"),
            },
            Pins => {
                let pin = self.gate_pin.ok_or(ErrorCode::InvalidStatement)?;
                let level = u8::from(self.device.gate_high());
                self.acknowledge(format_args!("{pin} GPIO{pin} O{level}\r\n"));
            }
        }
        Ok(())
    }
}
