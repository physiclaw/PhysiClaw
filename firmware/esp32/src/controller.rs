//! Coordinate the serial protocol, planner, and actuator outputs.
//!
//! [`Controller::receive`] consumes bytes and accepts at most one pending
//! command. [`Controller::tick`] checks the interlock and coil, prepares pulses
//! for the timer, and resumes commands that were waiting for motion.
//! `recovery` handles stops and re-arming. `report` formats status and settings.
mod recovery;
mod report;

use crate::{
    Device, Outputs,
    coil::Coil,
    command::{self, Command, Decoder, ErrorCode, Event, MoveWords},
    config,
    gcode::GCodeState,
    motion::Motion,
    stepper::{PulseSink, StepQueue, Stepper},
    timer::Timer,
};
use core::fmt;
use recovery::ArmState;

const BANNER: &str = "Grbl 1.1 [Paw]\r\n";

// The Python transport sends one line and waits for its ack. Real-time
// controls remain available while waiting for planner space or a dwell.
#[derive(Clone, Copy)]
enum Pending {
    WaitForSpace(MoveWords),
    WaitForIdle(Command),
    Dwell(Timer),
}

/// Owns the serial decoder, motion queue and actuator state. Call
/// [`Self::tick`] continuously, including when the host sends no input.
pub struct Controller<D, S = StepQueue> {
    stepper: S,
    device: D,
    decoder: Decoder,
    pending: Option<Pending>,
    arm_state: ArmState,

    // Installed configuration used for queries, reset, and idle release.
    label: Option<config::Label>,
    gate_pin: Option<u8>,
    idle_ms: Option<u32>,

    // Programmed coordinates and actual motor steps advance independently.
    gcode: GCodeState,
    motion: Motion,
    motors_enabled: bool,
    motor_release: Option<Timer>,
    coil: Coil,

    // $10 selects the position field. The other fields rotate on '?'.
    report_work: bool,
    wco_countdown: u8,
    override_countdown: u8,
}

impl<D: Device + PulseSink> Controller<D> {
    pub fn new(config: Option<&config::Config>, drivers_ok: bool, device: D) -> Self {
        Self::with_stepper(config, drivers_ok, device, StepQueue::default())
    }

    /// Next deadline for devices with a simulated timer.
    pub fn next_step_us(&self) -> Option<u64> {
        self.stepper.deadline()
    }
}

impl<D: Device, S: Stepper<D>> Controller<D, S> {
    /// Boot disarmed. Only a valid profile and verified drivers can arm
    /// the machine. A configured gate must also transition from low to high.
    pub fn with_stepper(
        config: Option<&config::Config>,
        drivers_ok: bool,
        mut device: D,
        stepper: S,
    ) -> Self {
        // An invalid profile still needs a zero position for diagnostics.
        // ConfigAlarm prevents this inert planner from receiving moves.
        let motion = config.map_or(
            config::MotionConfig {
                kinematics: config::Kinematics::Cartesian,
                steps_per_mm: [1.0; 2],
                max_rate: [0.0; 2],
                acceleration: [0.0; 2],
            },
            |c| c.motion,
        );
        device.apply(Outputs::default());
        let mut controller = Self {
            stepper,
            device,
            decoder: Decoder::new(),
            pending: None,
            arm_state: ArmState::RestartRequired,
            label: config.map(|c| c.label),
            gate_pin: config.and_then(|c| c.interlock).map(|i| i.arm),
            idle_ms: config.map(|c| c.idle_ms),
            gcode: GCodeState::default(),
            motion: Motion::new(motion),
            motors_enabled: false,
            motor_release: None,
            coil: Coil::new(config),
            report_work: false,
            wco_countdown: 0,
            override_countdown: 0,
        };
        if config.is_some() && drivers_ok {
            controller.arm_after_verification();
        } else {
            controller.sync_outputs();
        }
        controller.reply(format_args!("{BANNER}"));
        controller
    }

    pub fn device(&self) -> &D {
        &self.device
    }

    /// Poll the same input buffer that the device drains on a stop.
    pub fn device_mut(&mut self) -> &mut D {
        &mut self.device
    }

    /// A complete line still needs a reply after motion or a dwell.
    pub fn awaiting_reply(&self) -> bool {
        self.pending.is_some()
    }

    /// Process one UART byte, including real-time controls during a move or dwell.
    pub fn receive(&mut self, byte: u8, now_us: u64) {
        let Some(event) = self.decoder.push(byte) else {
            // A second command may be an emergency M5. Its newline could
            // arrive after a pending strike has already fired.
            if self.pending.is_some() && self.decoder.has_partial() {
                self.alarm();
            }
            return;
        };
        match event {
            Event::Status => self.status(now_us),
            Event::Reset => self.soft_reset(),
            Event::UnsupportedRealtime { stop } => {
                // Paw cannot pause and resume. Stop active work on a hold request.
                if self.awaiting_reply() || self.coil.duty() != 0 || (stop && self.motion.busy()) {
                    self.alarm();
                } else if !self.decoder.has_partial() {
                    self.dispatch(Err(ErrorCode::UnsupportedCommand), now_us);
                }
            }
            // An extra empty line also violates the one-command rule.
            Event::Line(_) if self.pending.is_some() => self.alarm(),
            Event::Line(line) => {
                let locked = self.arm_state != ArmState::Armed;
                let command = line.and_then(|line| command::parse(line, locked));
                self.dispatch(command, now_us);
            }
        }
    }

    /// Check timeouts, collect completed pulses and refill the queue. Use the same
    /// wrapping microsecond clock for this method and [`Self::receive`].
    pub fn tick(&mut self, mut now_us: u64) {
        let coil_expired = self.coil.poll_timeout(now_us);
        if self.arm_state != ArmState::Armed {
            return;
        }
        if coil_expired || self.gate_lost_before_access() {
            self.alarm();
            return;
        }

        let Ok(stopped_at) = self
            .motion
            .tick(&mut self.stepper, &mut self.device, now_us)
        else {
            // The fault stays latched until the stop takes the final position.
            self.alarm();
            return;
        };
        if let Some(last_us) = stopped_at {
            now_us = Timer::later(now_us, last_us);
            self.motor_release = self
                .idle_ms
                .filter(|&ms| ms != config::NEVER_DISABLE_MS)
                .map(|ms| Timer::new(last_us, u64::from(ms) * 1_000));
            self.sync_outputs();
        }

        self.resume_pending(now_us);

        // Idle time starts at the last pulse. A synchronized G4 counts
        // toward the delay and defers motor release until it finishes.
        if self.pending.is_none()
            && self
                .motor_release
                .is_some_and(|timer| timer.expired(now_us))
        {
            self.disable_motors();
        }
    }

    /// A lost UART byte could turn a malformed line into valid motion.
    pub fn link_fault(&mut self) {
        self.decoder.discard_line();
        self.alarm();
    }

    fn timer_tripped(&mut self) -> bool {
        self.stepper.access(|queue| queue.fault().is_some())
    }

    fn dispatch(&mut self, mut line: Result<Command, ErrorCode>, now_us: u64) {
        // A deadline can pass before a command changes duty. A timer fault
        // can also arrive during a stop, before the next unlock.
        if self.coil.poll_timeout(now_us) || self.timer_tripped() {
            self.alarm();
            return;
        }
        if self.arm_state == ArmState::Armed && self.gate_lost() {
            self.stop();
            // An unlock already in flight when ARM dropped cannot clear the
            // alarm it just triggered. Require a fresh command after the stop.
            if matches!(line, Ok(Command::Unlock)) {
                line = Err(ErrorCode::Locked);
            }
        }
        if let Err(code) = line.and_then(|command| self.execute(command, now_us)) {
            if self.coil.duty() != 0 {
                self.stop();
            }
            self.reply(format_args!("error:{}\r\n", code as u8));
        }
    }

    fn execute(&mut self, command: Command, now_us: u64) -> Result<(), ErrorCode> {
        use Command::{
            DisableMotors, Dwell, Move, NoOp, Origin, Pwm, Read, ReportWork, SetModes, Unlock,
        };
        match command {
            // These commands have their own rules while the machine is locked.
            Read(query) => return self.answer(query),
            DisableMotors => return self.manual_disable(),
            Unlock => self.unlock()?,
            Pwm(None) if self.arm_state != ArmState::Armed => {} // Accept M5 even while locked.
            _ if self.arm_state != ArmState::Armed => return Err(ErrorCode::Locked),

            NoOp => {}
            ReportWork(value) => self.report_work = value,
            SetModes {
                distance,
                feed_mm_min,
            } => self.gcode.set_modes(distance, feed_mm_min),

            Move(words) => self.queue_move(words)?,
            Origin(xy) => {
                if self.gcode.try_set_origin(xy, &self.motion)? {
                    self.sync_outputs();
                } else {
                    self.pending = Some(Pending::WaitForIdle(command));
                }
            }
            // A repeated M3 or M5 acknowledges immediately, even during motion.
            Pwm(duty) if duty == self.coil.spindle() => {}
            Dwell(_) | Pwm(_) if self.motion.busy() => {
                self.pending = Some(Pending::WaitForIdle(command));
            }
            Dwell(us) => {
                if us != 0 {
                    // The final pulse may have finished after tick sampled the clock.
                    let start = self.stepper.start_time(now_us);
                    self.pending = Some(Pending::Dwell(Timer::new(start, us)));
                }
                self.sync_outputs();
            }
            Pwm(duty) => {
                if !self.coil.try_set(duty, now_us) {
                    self.alarm();
                    return Ok(());
                }
                self.override_countdown = 0;
                self.sync_outputs();
            }
        }
        // A queued move gets its acknowledgement now. A deferred command
        // gets one when it resumes or its dwell expires.
        if self.pending.is_none() {
            self.acknowledge("");
        }
        Ok(())
    }

    fn queue_move(&mut self, words: MoveWords) -> Result<(), ErrorCode> {
        let was_busy = self.motion.busy();
        if !self.gcode.try_enqueue(words, &mut self.motion)? {
            self.pending = Some(Pending::WaitForSpace(words));
            return Ok(());
        }
        // Only the first move that requires a step cancels an idle hold.
        if !was_busy && self.motion.busy() {
            self.motor_release = None;
            self.motors_enabled = true;
            self.sync_outputs();
        }
        Ok(())
    }

    fn resume_pending(&mut self, now_us: u64) {
        let command = match self.pending {
            Some(Pending::WaitForSpace(words)) if !self.motion.full() => Command::Move(words),
            Some(Pending::WaitForIdle(command)) if !self.motion.busy() => command,
            Some(Pending::Dwell(timer)) if timer.expired(now_us) => {
                self.pending = None;
                self.sync_outputs();
                self.acknowledge("");
                return;
            }
            _ => return,
        };
        self.pending = None;
        self.dispatch(Ok(command), now_us);
    }

    fn busy(&self) -> bool {
        self.motion.busy() || self.pending.is_some()
    }

    fn sync_outputs(&mut self) {
        let armed = self.arm_state == ArmState::Armed;
        self.device.apply(Outputs {
            armed,
            enabled: self.motors_enabled,
            pwm: self.coil.duty(),
            cutoff_us: self.coil.cutoff_us(),
            idle: armed && !self.busy(),
            alarm: !armed,
        });
    }

    fn manual_disable(&mut self) -> Result<(), ErrorCode> {
        if self.arm_state == ArmState::RestartRequired {
            return Err(ErrorCode::ConfigurationInvalid);
        }
        if self.busy() {
            return Err(ErrorCode::IdleRequired);
        }
        self.disable_motors();
        self.acknowledge("[MSG:INFO: Disabling all motors]\r\n");
        Ok(())
    }

    fn disable_motors(&mut self) {
        self.motor_release = None;
        self.motors_enabled = false;
        self.sync_outputs();
    }

    // A fault may have interrupted the command. Send the data and "ok" in
    // one reply so a failed write cannot be followed by a separate success.
    fn acknowledge(&mut self, message: impl fmt::Display) {
        if self.timer_tripped() {
            self.alarm();
        } else {
            self.reply(format_args!("{message}ok\r\n"));
        }
    }

    // A partial acknowledgement leaves the host unsure which commands ran.
    fn reply(&mut self, text: fmt::Arguments<'_>) {
        if self.device.write_fmt(text).is_err() {
            self.stop();
        }
    }
}
