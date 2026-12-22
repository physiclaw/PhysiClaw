//! The timer stops pulses and cuts outputs immediately on a hardware fault.
//! The controller collects the fault and confirmed position, cancels outstanding
//! commands, then decides whether a fresh $X can restore power.
use super::{BANNER, Controller, StepQueue, Stepper};
use crate::{Device, command::ErrorCode, config, stepper::StepFault};

/// What the controller permits next, independent of the original timer fault.
#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum ArmState {
    Armed,
    UnlockRequired,
    RestartRequired,
}

impl ArmState {
    fn after_stop(self, fault: Option<StepFault>) -> Self {
        if self == Self::RestartRequired {
            return self;
        }
        match fault {
            // A truncated pulse or an abrupt underrun can invalidate position.
            Some(StepFault::Driver | StepFault::Underrun) => Self::RestartRequired,
            Some(StepFault::Interlock | StepFault::Timeout) | None => Self::UnlockRequired,
        }
    }
}

impl<D: Device, S: Stepper<D>> Controller<D, S> {
    // Polled drivers need this check before settling a pulse. The ESP32
    // checks the gate and settles the pulse together under the timer lock.
    pub(super) fn gate_lost_before_access(&mut self) -> bool {
        !S::CHECKS_GATE_ON_ACCESS && self.gate_lost()
    }

    pub(super) fn gate_lost(&mut self) -> bool {
        if self.gate_pin.is_none() || self.device.gate_high() {
            return false;
        }
        // Remember even a transient drop before checking a trailing edge.
        if self.motion.busy() {
            self.stepper.access(StepQueue::interlock_lost);
        }
        true
    }

    pub(super) fn alarm(&mut self) {
        self.stop();
        // The timer can trip between aborting the queue and cutting power.
        // With outputs off, include that fault in this alarm and keep any
        // restart requirement. The next status query must see the final state.
        let late_fault = self.stepper.access(StepQueue::abort).fault;
        self.arm_state = self.arm_state.after_stop(late_fault);
        self.reply(format_args!("ALARM:3\r\n"));
    }

    pub(super) fn stop(&mut self) {
        // Neither half of a line split by a fault may re-arm the outputs.
        self.decoder.discard_partial();
        let fault = self.cancel_activity();
        self.disarm(fault);
        self.finish_stop();
    }

    pub(super) fn soft_reset(&mut self) {
        // Ctrl-X already cleared the decoder. Only a clean idle reset may
        // re-arm automatically, and the timer can trip after this idle check.
        let idle = self.arm_state == ArmState::Armed
            && !self.busy()
            && self.coil.duty() == 0
            && !self.gate_lost();
        let fault = self.cancel_activity();
        let clean_reset = idle && fault.is_none();
        // Only an idle, ungated machine configured to hold torque may stay on.
        if !clean_reset || !self.hold_on_reset() {
            self.disarm(fault);
        }
        self.finish_stop();
        self.gcode.reset();
        self.wco_countdown = 0;
        if clean_reset {
            self.rearm();
        }
        self.reply(format_args!("{BANNER}"));
    }

    /// Freeze motion and take the last confirmed step and fault together.
    fn cancel_activity(&mut self) -> Option<StepFault> {
        if self.arm_state == ArmState::Armed {
            // Latch a gate drop before settling so an uncertain pulse cannot
            // count. Still check the driver before shutdown clears its flags.
            self.gate_lost();
            self.stepper.settle_completed(&self.device);
        }
        let stopped = self.stepper.access(StepQueue::abort);
        self.motion.stop(stopped.position);
        self.pending = None;
        self.motor_release = None;
        self.coil.stop();
        self.override_countdown = 0;
        stopped.fault
    }

    fn disarm(&mut self, fault: Option<StepFault>) {
        self.arm_state = self.arm_state.after_stop(fault);
        self.disable_motors();
    }

    // Do coordinate conversion and UART draining only after outputs are safe.
    fn finish_stop(&mut self) {
        self.gcode.resync(self.motion.resume_position());
        if !self.device.discard_input() {
            self.arm_state = ArmState::RestartRequired;
            self.disable_motors();
        }
    }

    pub(super) fn unlock(&mut self) -> Result<(), ErrorCode> {
        if self.arm_state == ArmState::UnlockRequired {
            self.rearm();
        }
        match self.arm_state {
            ArmState::Armed => Ok(()),
            ArmState::UnlockRequired => Err(ErrorCode::Locked),
            ArmState::RestartRequired => Err(ErrorCode::ConfigurationInvalid),
        }
    }

    fn rearm(&mut self) {
        // Even a clean reset must stay locked if draining the UART failed.
        if self.arm_state == ArmState::RestartRequired {
            return;
        }
        // The timer may have tripped between abort and output shutdown.
        if self.timer_tripped() {
            self.stop();
            return;
        }
        // Every disarmed driver must pass its own checks, even without a gate.
        // A clean reset that kept holding torque never disarmed the driver.
        let gate_high = self.gate_pin.is_some() && self.device.gate_high();
        if gate_high
            || (self.arm_state == ArmState::UnlockRequired && !self.device.ready_to_rearm())
        {
            self.arm_state = ArmState::RestartRequired;
            self.stop();
            return;
        }
        self.arm_after_verification();
    }

    // An interlock must re-arm with PWM and drivers off, even for idle_ms=255.
    fn hold_on_reset(&self) -> bool {
        self.gate_pin.is_none() && self.idle_ms == Some(config::NEVER_DISABLE_MS)
    }

    /// Boot and recovery both require a physical low-to-high ARM transition.
    pub(super) fn arm_after_verification(&mut self) {
        if self.gate_pin.is_some() && self.device.gate_high() {
            self.arm_state = ArmState::RestartRequired;
            self.stop();
            return;
        }
        self.arm_state = ArmState::Armed;
        self.motors_enabled = self.hold_on_reset();
        self.sync_outputs();
        if self.gate_lost() {
            self.stop();
        }
    }
}
