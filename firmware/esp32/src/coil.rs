//! Translate spindle commands to solenoid duty and enforce both time limits.
use crate::{config::Config, timer::Timer};

pub(crate) struct Coil {
    spindle: Option<u16>,
    latch_us: u64,
    strike: DutyLimit,
    contact: DutyLimit,
}

impl Coil {
    pub fn new(config: Option<&Config>) -> Self {
        let limits = config.map(|c| c.coil).unwrap_or_default();
        Self {
            spindle: None,
            latch_us: config.map_or(0, |c| u64::from(c.pwm_latch_us())),
            strike: DutyLimit::new(750, limits.max_strike_ms),
            contact: DutyLimit::new(0, limits.max_contact_ms),
        }
    }

    /// M3 S0 and M5 both turn off the pin. Only M3 reports the spindle as active.
    pub fn spindle(&self) -> Option<u16> {
        self.spindle
    }

    pub fn duty(&self) -> u16 {
        self.spindle.unwrap_or(0)
    }

    /// Earliest live limit. Both durations fit well inside half the clock range.
    pub fn cutoff_us(&self) -> Option<u64> {
        let active = |limit: &DutyLimit| {
            limit
                .cutoff
                .filter(|_| self.duty() > limit.above)
                .map(Timer::deadline)
        };
        Timer::earlier(active(&self.strike), active(&self.contact))
    }

    pub fn stop(&mut self) {
        // Leave the timers running until zero duty reaches the pin.
        self.spindle = None;
    }

    #[must_use]
    pub fn try_set(&mut self, spindle: Option<u16>, now_us: u64) -> bool {
        let duty = spindle.unwrap_or(0);
        if !self.contact.permits(duty, now_us) || !self.strike.permits(duty, now_us) {
            return false;
        }
        self.spindle = spindle;
        true
    }

    pub fn poll_timeout(&mut self, now_us: u64) -> bool {
        // Both limits must observe each poll, even while disarmed.
        let duty = self.duty();
        let strike = self.strike.expired(duty, now_us, self.latch_us);
        let contact = self.contact.expired(duty, now_us, self.latch_us);
        strike || contact
    }
}

struct DutyLimit {
    above: u16,
    duration_us: u64,
    cutoff: Option<Timer>,
    release: Option<Timer>,
}

impl DutyLimit {
    fn new(above: u16, duration_ms: u32) -> Self {
        Self {
            above,
            duration_us: u64::from(duration_ms) * 1_000,
            cutoff: None,
            release: None,
        }
    }

    /// Check before applying a new duty. A brief drop between PWM boundaries
    /// may never have reached the pin, so it must not buy another time window.
    fn permits(&mut self, duty: u16, now_us: u64) -> bool {
        if duty <= self.above {
            return true;
        }
        if self
            .release
            .take()
            .is_some_and(|timer| timer.expired(now_us))
        {
            self.cutoff = None;
        }
        let cutoff = self
            .cutoff
            .get_or_insert(Timer::new(now_us, self.duration_us));
        !cutoff.expired(now_us)
    }

    /// Start measuring the low period on the first poll *after* the driver
    /// write. This also covers faults and resets that forced duty to zero.
    fn expired(&mut self, duty: u16, now_us: u64, period_us: u64) -> bool {
        let Some(cutoff) = self.cutoff else {
            return false;
        };
        if duty > self.above {
            return cutoff.expired(now_us);
        }
        let release = self.release.get_or_insert(Timer::new(now_us, period_us));
        if release.expired(now_us) {
            self.cutoff = None;
            self.release = None;
        }
        false
    }
}
