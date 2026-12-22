//! The foreground prepares timed, coordinated pulses. Only the timer consumes
//! them. No parsing, floating-point calculations or allocation on the pulse path.
use crate::{config::MIN_STEP_US, timer::Timer};

// Keep 60 ms of motion queued behind the head, which may already be in flight.
const PULSE_RESERVE_US: u64 = 60_000;
const FIRST_CHECK_US: u64 = 40;
const RECHECK_US: u64 = 8;
const PULSE_TIMEOUT_US: u64 = 100;
// The foreground can still feed the watchdog if the step interrupt stops.
const TIMER_STALL_US: u64 = 10_000;

// Allow one slot for the head and enough for the reserve plus the longest
// wait for a trailing edge at maximum step rate.
const PULSE_CAPACITY: usize =
    1 + (PULSE_RESERVE_US + PULSE_TIMEOUT_US).div_ceil(MIN_STEP_US) as usize;

/// A step may drive both motor pins. Hardware finishes the waveform
/// independently. A synchronous simulator is ready immediately.
pub trait PulseSink {
    #[must_use]
    fn pulse(&mut self, steps: [i8; 2]) -> bool;
    fn busy(&self) -> bool {
        false
    }
    fn healthy(&self) -> bool {
        true
    }
}

/// The simulator owns its queue. On ESP32 the interrupt owns it.
pub trait Stepper<D> {
    /// Set only if pulses are settled inside access, after checking the
    /// gate. A drop must latch even while the armed machine is idle.
    const CHECKS_GATE_ON_ACCESS: bool = false;

    /// Use only the queue under the non-reentrant timer lock. Pass data by
    /// value so the callback cannot borrow the controller or device.
    fn access<T>(&mut self, f: impl FnOnce(&mut StepQueue) -> T + 'static) -> T;

    /// Sample the hardware clock when starting motion or a dwell. Simulated
    /// time stays fixed throughout a foreground pass.
    fn start_time(&mut self, now_us: u64) -> u64 {
        now_us
    }

    /// For a simulated clock only. Hardware advances even between calls.
    fn poll(&mut self, _now_us: u64, _device: &mut D) {}

    /// Check the driver and count a finished pulse before a status read or
    /// stop. Interrupt drivers do this under the lock on every active access.
    fn settle_completed(&mut self, _device: &D) {}
}

impl<D: PulseSink> Stepper<D> for StepQueue {
    fn access<T>(&mut self, f: impl FnOnce(&mut StepQueue) -> T) -> T {
        f(self)
    }

    fn poll(&mut self, now_us: u64, device: &mut D) {
        self.settle(device);
        self.advance(now_us, device);
    }

    fn settle_completed(&mut self, device: &D) {
        self.settle(device);
    }
}

/// One scheduled pulse can step either motor or both together.
#[derive(Clone, Copy, Default)]
pub(crate) struct Step {
    // Time since the previous launch, or since the timer started for the first pulse.
    pub delay_us: u32,
    pub delta: [i8; 2],
    pub from_rest: bool,
    pub line_end: bool,
    // Both pulses of a split interval share its end speed. The interrupt
    // checks for zero only at a line end, without floating-point arithmetic.
    pub end_speed_bits: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepFault {
    Driver,
    Underrun,
    Interlock,
    Timeout,
}

/// The controller takes both values together while the timer is locked.
pub(crate) struct StopReport {
    pub position: [i32; 2],
    pub fault: Option<StepFault>,
}

enum Refill {
    More,
    Start,
    Running,
}

/// Prepare pulses outside the timer lock. The timer can free slots as
/// we plan, so check the live reserve on each push and limit work to one ring.
pub(crate) fn refill<D>(
    stepper: &mut impl Stepper<D>,
    now_us: u64,
    mut next_pulse: impl FnMut() -> (Step, bool),
) -> Result<(), StepFault> {
    for _ in 0..PULSE_CAPACITY {
        let (step, end_of_plan) = next_pulse();
        match stepper.access(move |queue| queue.push(step, end_of_plan))? {
            Refill::More => continue,
            Refill::Running => break,
            Refill::Start => {
                let start = stepper.start_time(now_us);
                return stepper.access(move |queue| queue.start(start));
            }
        }
    }
    Ok(())
}

/// Live status for '?'. Reading it never retires a line.
pub(crate) struct Progress {
    pub position: [i32; 2],
    pub finished_lines: usize,
    pub speed: f32,
}

/// Work for the planner after releasing the timer lock.
pub(crate) struct PlannerUpdate {
    pub finished_lines: usize,
    pub position: [i32; 2],
    pub last_us: Option<u64>,
    pub refill: bool,
}

/// Waiting schedules the leading edge. InFlight waits for the hardware to
/// finish that pulse. Only confirmation advances the position and removes
/// the head of the queue. Idle and Fault have no motor deadline.
#[derive(Clone, Copy)]
enum Phase {
    Idle,
    Waiting(Timer),
    InFlight { start_us: u64, check: Timer },
    Fault(StepFault),
}

/// Ring of pulses that have been planned but not yet confirmed.
pub struct StepQueue {
    pulses: [Step; PULSE_CAPACITY],
    head: usize,
    len: usize,
    // Sum of pulse delays behind the head. Its own delay may be nearly over.
    buffered_us: u64,
    phase: Phase,
    position: [i32; 2],
    finished_lines: usize,
    last_us: Option<u64>,
}

impl Default for StepQueue {
    fn default() -> Self {
        Self {
            pulses: [Step::default(); PULSE_CAPACITY],
            head: 0,
            len: 0,
            buffered_us: 0,
            phase: Phase::Idle,
            position: [0; 2],
            finished_lines: 0,
            last_us: None,
        }
    }
}

impl StepQueue {
    #[cfg(test)]
    pub(crate) fn set_position(&mut self, position: [i32; 2]) {
        self.position = position;
    }

    #[cfg(test)]
    pub(crate) fn pending(&self) -> usize {
        self.len
    }

    fn front(&self) -> Option<Step> {
        (self.len != 0).then(|| self.pulses[self.head])
    }

    fn needs_refill(&self) -> bool {
        // The delay to the next pulse starts at launch. Allow for time
        // already spent waiting for the current pulse to finish.
        let margin = if matches!(self.phase, Phase::InFlight { .. }) {
            PULSE_TIMEOUT_US
        } else {
            0
        };
        self.len < PULSE_CAPACITY && self.buffered_us < PULSE_RESERVE_US + margin
    }

    /// Prime the reserve or stage the entire remaining path before starting.
    fn push(&mut self, step: Step, end_of_plan: bool) -> Result<Refill, StepFault> {
        // A fault may have interrupted the foreground during planning.
        self.check_fault()?;
        debug_assert!(self.len < PULSE_CAPACITY);
        if self.len != 0 {
            self.buffered_us += u64::from(step.delay_us);
        }
        self.pulses[(self.head + self.len) % PULSE_CAPACITY] = step;
        self.len += 1;

        if !end_of_plan && self.needs_refill() {
            Ok(Refill::More)
        } else if matches!(self.phase, Phase::Idle) {
            Ok(Refill::Start)
        } else {
            Ok(Refill::Running)
        }
    }

    fn start(&mut self, now_us: u64) -> Result<(), StepFault> {
        // A cutoff or interlock can trip while the motor timer is stopped.
        self.check_fault()?;
        debug_assert!(self.len != 0 && matches!(self.phase, Phase::Idle));
        let start = self
            .last_us
            .map_or(now_us, |last| Timer::later(now_us, last));
        self.phase = Phase::Waiting(Timer::new(start, self.pulses[self.head].delay_us.into()));
        Ok(())
    }

    pub fn fault(&self) -> Option<StepFault> {
        match self.phase {
            Phase::Fault(fault) => Some(fault),
            _ => None,
        }
    }

    fn check_fault(&self) -> Result<(), StepFault> {
        self.fault().map_or(Ok(()), Err)
    }

    // Aborting an unconfirmed waveform leaves the motor position uncertain.
    // Once a fault is latched, a later stop must preserve its cause.
    fn fault_on_stop(&self) -> Option<StepFault> {
        match self.phase {
            Phase::InFlight { .. } => Some(StepFault::Driver),
            _ => self.fault(),
        }
    }

    fn latch_fault(&mut self, fault: StepFault) {
        self.phase = Phase::Fault(self.fault_on_stop().unwrap_or(fault));
    }

    pub(crate) fn progress(&self) -> Result<Progress, StepFault> {
        self.check_fault()?;
        Ok(Progress {
            position: self.position,
            finished_lines: self.finished_lines,
            speed: self
                .front()
                .map_or(0.0, |step| f32::from_bits(step.end_speed_bits)),
        })
    }

    /// Check the timer every armed tick, including holds and fully queued moves.
    pub(crate) fn service(
        &mut self,
        now_us: u64,
        can_refill: bool,
    ) -> Result<Option<PlannerUpdate>, StepFault> {
        // A slow step can legitimately take seconds. Only overdue launches
        // and completion checks indicate that the timer stopped servicing us.
        if let Some(due) = self.deadline()
            && Timer::reached(now_us, due.wrapping_add(TIMER_STALL_US))
        {
            self.driver_fault();
        }
        self.check_fault()?;

        let refill = can_refill && self.needs_refill();
        if self.finished_lines == 0 && !refill {
            return Ok(None);
        }
        Ok(Some(PlannerUpdate {
            finished_lines: core::mem::take(&mut self.finished_lines),
            position: self.position,
            last_us: self.last_us,
            refill,
        }))
    }

    /// Drop queued work and hand the latched fault to the controller exactly once.
    pub(crate) fn abort(&mut self) -> StopReport {
        let fault = self.fault_on_stop();
        self.phase = Phase::Idle;
        self.len = 0;
        self.buffered_us = 0;
        self.finished_lines = 0;
        self.last_us = None;
        StopReport {
            position: self.position,
            fault,
        }
    }

    pub fn deadline(&self) -> Option<u64> {
        match self.phase {
            Phase::Waiting(due) => Some(due.deadline()),
            Phase::InFlight { check, .. } => Some(check.deadline()),
            Phase::Idle | Phase::Fault(_) => None,
        }
    }

    pub fn next_alarm(&self, cutoff: Option<u64>) -> Option<u64> {
        Timer::earlier(self.deadline(), cutoff)
    }

    /// A peripheral fault can arrive between timer deadlines or while holding.
    pub fn driver_fault(&mut self) {
        // A simultaneous timeout or gate drop must not make a driver fault
        // recoverable with $X. Preserve an earlier restart-only underrun.
        if self.fault() != Some(StepFault::Underrun) {
            self.phase = Phase::Fault(StepFault::Driver);
        }
    }

    /// A low gate may have disabled the drivers mid-pulse. Even a completed
    /// waveform cannot establish the position once the gate has dropped.
    pub(crate) fn interlock_lost(&mut self) {
        self.latch_fault(StepFault::Interlock);
    }

    /// Sample the driver before shutdown can clear its error flags. Never
    /// confirm a pulse after the interlock has dropped.
    #[inline(always)]
    pub fn stop_on_gate_loss(&mut self, pins: &impl PulseSink) {
        if pins.healthy() {
            self.interlock_lost();
        } else {
            self.driver_fault();
        }
    }

    /// Check the driver even between pulses and during stationary holds.
    /// Never launch a pulse from the foreground on the ESP32.
    #[inline(always)]
    pub fn settle(&mut self, pins: &impl PulseSink) {
        if let Phase::InFlight { start_us, .. } = self.phase
            && !pins.busy()
        {
            self.confirm(start_us, pins);
        } else if !pins.healthy() {
            self.driver_fault();
        }
    }

    /// A foreground PWM write must respect both the old and new limits.
    /// Check under the timer lock without starting a motor pulse.
    #[must_use]
    pub fn allow_pwm_update(
        &mut self,
        now_us: u64,
        pins: &impl PulseSink,
        gate_ok: bool,
        current: Option<u64>,
        requested: Option<u64>,
    ) -> bool {
        if !self.check_limits(now_us, pins, gate_ok, Timer::earlier(current, requested)) {
            return false;
        }
        // A stationary hold has no step interrupt to catch a driver error.
        if requested.is_some() && !pins.healthy() {
            self.driver_fault();
            return false;
        }
        true
    }

    /// The actuator deadline wins a tie with the next motor step.
    #[inline(always)]
    pub fn interrupt(
        &mut self,
        now_us: u64,
        pins: &mut impl PulseSink,
        gate_ok: bool,
        cutoff: Option<u64>,
    ) {
        if !self.check_limits(now_us, pins, gate_ok, cutoff) {
            return;
        }
        // With no step or coil deadline this is a stale wake. Probing
        // a disabled driver could re-latch a fault already collected.
        if matches!(self.phase, Phase::Idle) && cutoff.is_none() {
            return;
        }
        // A late completion check can also be past the next launch deadline.
        self.settle(pins);
        // A stalled interrupt can leave a full queue with an obsolete speed.
        // Reject a pulse late by its full delay, except at a planned start.
        if let Phase::Waiting(due) = self.phase {
            let step = self.pulses[self.head];
            let too_late = due.deadline().wrapping_add(step.delay_us.into());
            if !step.from_rest && Timer::reached(now_us, too_late) {
                self.latch_fault(StepFault::Underrun);
                return;
            }
        }
        self.advance(now_us, pins);
    }

    #[inline(always)]
    fn check_limits(
        &mut self,
        now_us: u64,
        pins: &impl PulseSink,
        gate_ok: bool,
        cutoff: Option<u64>,
    ) -> bool {
        if !gate_ok {
            self.stop_on_gate_loss(pins);
        } else if cutoff.is_some_and(|t| Timer::reached(now_us, t)) {
            // The trailing edge may already have passed before its scheduled
            // check. Count it only while the physical gate is still good.
            self.settle(pins);
            self.latch_fault(StepFault::Timeout);
        }
        self.fault().is_none()
    }

    /// Called by the timer interrupt, or at a simulated deadline in tests.
    /// Confirm the trailing edge before a barrier can release PWM or motors.
    #[inline(always)]
    fn advance(&mut self, now_us: u64, pins: &mut impl PulseSink) {
        let (start_us, check_us) = match self.phase {
            Phase::Waiting(due) if due.expired(now_us) => {
                if pins.busy() || !pins.pulse(self.pulses[self.head].delta) {
                    self.driver_fault();
                    return;
                }
                (now_us, FIRST_CHECK_US)
            }
            Phase::InFlight { start_us, check } if check.expired(now_us) => (start_us, RECHECK_US),
            _ => return,
        };

        let elapsed = now_us.wrapping_sub(start_us);
        if !pins.busy() {
            self.confirm(start_us, pins);
        } else if elapsed >= PULSE_TIMEOUT_US || !pins.healthy() {
            self.driver_fault();
        } else {
            self.phase = Phase::InFlight {
                start_us,
                check: Timer::new(now_us, check_us.min(PULSE_TIMEOUT_US - elapsed)),
            };
        }
    }

    #[inline(always)]
    fn confirm(&mut self, start: u64, pins: &impl PulseSink) {
        // Read error flags after the trailing edge, before counting the step.
        if !pins.healthy() {
            self.driver_fault();
            return;
        }
        let step = self.pulses[self.head];
        for (pos, delta) in self.position.iter_mut().zip(step.delta) {
            *pos += i32::from(delta);
        }
        self.last_us = Some(start);
        self.finished_lines += usize::from(step.line_end);
        self.len -= 1;
        self.head = (self.head + 1) % PULSE_CAPACITY;
        self.phase = if let Some(next) = self.front() {
            self.buffered_us -= u64::from(next.delay_us);
            // Anchor to the actual launch to avoid a burst of late pulses.
            Phase::Waiting(Timer::new(start, next.delay_us.into()))
        } else if !step.line_end || step.end_speed_bits != 0 {
            // Only a complete line ending at rest may drain the queue.
            // An early minor pulse still needs its matching major pulse.
            Phase::Fault(StepFault::Underrun)
        } else {
            Phase::Idle
        };
    }
}
