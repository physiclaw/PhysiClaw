//! Timer1 issues steps and enforces the solenoid cutoff. One lock protects
//! the queue, outputs, clock and next wake.
use crate::{
    clock,
    outputs::{Actuators, Pwm},
};
use esp_hal::{
    time::Instant,
    xtensa_lx::{interrupt, timer as cpu_timer},
    xtensa_lx_rt::exception::Context,
};
use esp_sync::NonReentrantMutex;
use paw::{
    Outputs,
    stepper::{StepQueue, Stepper},
};

struct StepTimer {
    queue: StepQueue,
    outputs: Actuators,
    scheduled_us: Option<u64>,
    clock_us: u64,
}

static TIMER: NonReentrantMutex<Option<StepTimer>> = NonReentrantMutex::new(None);

// Masks Timer1. Use only the supplied StepTimer here, as re-entry panics.
fn with_timer_lock<R>(f: impl FnOnce(&mut StepTimer) -> R) -> R {
    TIMER.with(|slot| f(slot.as_mut().expect("step timer installed before use")))
}

/// Only installation can hand the controller a live timer handle.
#[must_use]
pub struct Interrupt(());

// Core 0, Timer1, level 3. CCOMPARE1 wakes the CPU. LACT measures elapsed time.
const TIMER_MASK: u32 = 1 << 15;
const IDLE_WAKE_US: u32 = 1_000_000;
const COIL_CHECK_US: u32 = 1_000;

#[inline(always)]
fn wake_after(us: u32) {
    let cycles = clock::cycles_for_us(us);
    cpu_timer::set_ccompare1(cpu_timer::get_cycle_count().wrapping_add(cycles));
}

pub fn install(outputs: Actuators) -> Interrupt {
    TIMER.with(|slot| {
        *slot = Some(StepTimer {
            queue: StepQueue::default(),
            outputs,
            scheduled_us: None,
            clock_us: 0,
        });
    });
    wake_after(IDLE_WAKE_US);
    // SAFETY: Timer1 is dedicated to this driver. Installation is complete
    // and the lock has been released before the interrupt can fire.
    unsafe { interrupt::enable_mask(TIMER_MASK) };
    Interrupt(())
}

impl<D> Stepper<D> for Interrupt {
    const CHECKS_GATE_ON_ACCESS: bool = true;

    fn start_time(&mut self, _now_us: u64) -> u64 {
        now()
    }

    #[esp_hal::ram]
    fn access<T>(&mut self, f: impl FnOnce(&mut StepQueue) -> T) -> T {
        with_timer_lock(|timer| {
            timer.settle_before_access();
            let result = f(&mut timer.queue);
            timer.schedule();
            result
        })
    }
}

#[esp_hal::ram]
pub fn now() -> u64 {
    with_timer_lock(StepTimer::sample_time_us)
}

#[esp_hal::ram]
pub fn gate_high() -> bool {
    with_timer_lock(|timer| timer.outputs.gate.is_some() && timer.check_gate_or_stop())
}

pub fn ready_to_rearm() -> bool {
    with_timer_lock(|timer| timer.outputs.motors.ready_to_rearm())
}

/// A foreground UART fault must stop the next pulse and PWM together.
pub fn driver_fault() {
    with_timer_lock(StepTimer::stop_for_driver_fault);
}

/// Commit under one lock unless the hardware needs time to start.
pub fn apply(state: Outputs, pwm: &mut Pwm<'_>) {
    let wait_us = with_timer_lock(|timer| {
        // Disarming is always allowed, even while a fault is latched.
        if state.armed && !timer.allow_armed_update(state) {
            return 0;
        }
        match timer.outputs.prepare(state, pwm) {
            Some(0) => timer.commit_outputs(state, pwm),
            Some(delay) => return delay,
            None => timer.stop_for_driver_fault(),
        }
        0
    });

    if wait_us == 0 {
        return;
    }

    // Wait unlocked on CCOUNT. Timer1 may trip before we regain the lock.
    clock::delay_us(wait_us);
    with_timer_lock(|timer| {
        if timer.allow_armed_update(state) {
            timer.commit_outputs(state, pwm);
        }
    });
}

// SAFETY: This is the unique handler for the Xtensa runtime's Timer1 vector.
#[esp_hal::ram]
#[unsafe(no_mangle)]
extern "C" fn Timer1(_frame: &mut Context) {
    // Acknowledge even a stale compare after an abort or counter wrap.
    wake_after(IDLE_WAKE_US);
    with_timer_lock(StepTimer::on_interrupt);
}

// All methods below run with TIMER held.
impl StepTimer {
    #[inline(always)]
    fn on_interrupt(&mut self) {
        if self.scheduled_us.take().is_none() {
            return;
        }
        let now = self.sample_time_us();
        let outputs = &mut self.outputs;
        let gate_ok = outputs.gate_allows_motion();
        self.queue
            .interrupt(now, &mut outputs.motors, gate_ok, outputs.cutoff_us);
        self.schedule();
    }

    fn sample_time_us(&mut self) -> u64 {
        // Serialize both halves of the LACT clock read with the interrupt.
        let sample_us = Instant::now().duration_since_epoch().as_micros();
        self.clock_us = clock::extend_us(self.clock_us, sample_us);
        self.clock_us
    }

    fn commit_outputs(&mut self, state: Outputs, pwm: &mut Pwm<'_>) {
        if self.outputs.commit(state, pwm) {
            self.schedule();
        } else {
            self.stop_for_driver_fault();
        }
    }

    fn stop_for_driver_fault(&mut self) {
        self.queue.driver_fault();
        self.stop_on_fault();
    }

    fn allow_armed_update(&mut self, state: Outputs) -> bool {
        if self.queue.fault().is_some() {
            return false;
        }
        if self.outputs.cutoff_us.is_none() && state.cutoff_us.is_none() {
            return self.check_arm_transition(state);
        }

        // A cutoff can come due while this lock masks the interrupt. Check
        // both deadlines before replacing the old one, even when stopping PWM.
        let now = self.sample_time_us();
        let allowed = self.queue.allow_pwm_update(
            now,
            &self.outputs.motors,
            self.outputs.gate_allows_motion(),
            self.outputs.cutoff_us,
            state.cutoff_us,
        );
        if !allowed {
            self.stop_on_fault();
        }
        allowed
    }

    // Only the initial ARM transition may start with the gate low.
    // The motors must still be disabled and the pad must read low.
    fn check_arm_transition(&mut self, state: Outputs) -> bool {
        let Some(gate) = &self.outputs.gate else {
            return true;
        };
        if gate.commanded_high() {
            return self.check_gate_or_stop();
        }
        if gate.expected_high || gate.high() || state.enabled {
            self.stop_for_driver_fault();
            return false;
        }
        true
    }

    // Check the gate before counting a pulse, and cut power before an abort.
    #[esp_hal::ram]
    fn settle_before_access(&mut self) {
        if self.check_gate_or_stop() && self.outputs.active {
            self.queue.settle(&self.outputs.motors);
            if self.queue.fault().is_some() {
                self.stop_on_fault();
            }
        }
    }

    // Latch even a transient drop on the first foreground read.
    #[esp_hal::ram]
    fn check_gate_or_stop(&mut self) -> bool {
        let Some(gate) = &self.outputs.gate else {
            return true;
        };
        let high = gate.high();
        if !high && (gate.expected_high || gate.commanded_high() || self.scheduled_us.is_some()) {
            self.queue.stop_on_gate_loss(&self.outputs.motors);
            self.stop_on_fault();
        }
        high
    }

    // Leave the fault and confirmed position in the queue for the controller.
    #[esp_hal::ram]
    fn stop_on_fault(&mut self) {
        wake_after(IDLE_WAKE_US);
        self.scheduled_us = None;
        self.outputs.cut_power();
    }

    #[esp_hal::ram]
    fn schedule(&mut self) {
        // Either the interrupt or the foreground can detect a stalled step.
        if self.queue.fault().is_some() {
            self.stop_on_fault();
            return;
        }
        let cutoff = self.outputs.cutoff_us;
        let next = self.queue.next_alarm(cutoff);
        // Refills and status reads must not restart an already running alarm.
        if self.scheduled_us == next {
            return;
        }
        self.scheduled_us = next;
        let Some(due_us) = next else { return };

        // Keep the next wake within one 32-bit CCOUNT wrap. During a press,
        // check the driver and interlock even if no steps are due.
        let max_us = if cutoff.is_some() {
            COIL_CHECK_US
        } else {
            IDLE_WAKE_US
        };
        let remaining_us = due_us.wrapping_sub(self.sample_time_us()).cast_signed();
        wake_after(remaining_us.clamp(2, max_us.into()) as u32);
    }
}
