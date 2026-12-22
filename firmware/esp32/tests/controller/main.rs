//! Simulated time, real controller. Observe serial replies and the signals
//! passed to a board without reaching into the planner or decoder.
#[path = "../fixtures/mod.rs"]
mod fixtures;

mod boot;
mod coil;
mod faults;
mod idle;
mod protocol;
mod stress;
mod unsupported;
mod xy;

use fixtures::{MKS, PCW};
use paw::{
    Controller, Device, Outputs, STARTUP_PINS,
    config::{self, Config},
    storage,
};
use std::{cell::Cell, fmt};

fn profile(yaml: &str) -> Config {
    STARTUP_PINS.parse(yaml).unwrap()
}

fn controller(yaml: &str) -> Controller<Rig> {
    Controller::new(Some(&profile(yaml)), true, Rig::default())
}

#[derive(Default)]
struct Rig {
    wire: String,
    motor_releases: usize,
    pins: Outputs,
    pulses: Vec<([i8; 2], u16)>,
    gate_fault: Cell<bool>,
    drop_next_gate_read: Cell<bool>,
    stuck_high: Cell<bool>,
    pulse_fault: Cell<bool>,
    driver_fault: Cell<bool>,
    fail_next_write: Cell<bool>,
    drain_fault: Cell<bool>,
}

impl Rig {
    fn assert_disarmed(&self) {
        let pins = self.pins;
        assert!(pins.alarm && !pins.armed && !pins.enabled && !pins.idle);
        assert_eq!(pins.pwm, 0);
    }
}

impl fmt::Write for Rig {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        if self.fail_next_write.replace(false) {
            return Err(fmt::Error);
        }
        self.wire.push_str(text);
        Ok(())
    }
}

impl paw::stepper::PulseSink for Rig {
    fn pulse(&mut self, steps: [i8; 2]) -> bool {
        assert!(self.pins.motors_enabled());
        if self.pulse_fault.get() {
            return false;
        }
        self.pulses.push((steps, self.pins.pwm));
        true
    }
}

impl Device for Rig {
    fn discard_input(&mut self) -> bool {
        assert_eq!(self.pins.pwm, 0);
        if self.pins.alarm {
            self.assert_disarmed();
        }
        !self.drain_fault.get()
    }

    fn apply(&mut self, state: Outputs) {
        assert_eq!(state.pwm != 0, state.cutoff_us.is_some());
        self.motor_releases += usize::from(self.pins.enabled && !state.enabled);
        self.pins = state;
    }

    fn gate_high(&self) -> bool {
        !self.drop_next_gate_read.replace(false)
            && (self.stuck_high.get() || (self.pins.armed && !self.gate_fault.get()))
    }

    fn ready_to_rearm(&mut self) -> bool {
        self.assert_disarmed();
        !self.driver_fault.get()
    }
}

fn send<'a>(ctrl: &'a mut Controller<Rig>, now: u64, input: &str) -> &'a str {
    let offset = ctrl.device().wire.len();
    for byte in input.bytes() {
        ctrl.receive(byte, now);
    }
    ctrl.tick(now);
    &ctrl.device().wire[offset..]
}

fn boot_image(file: Option<&[u8]>) -> Result<Config, storage::LoadError> {
    let mut fs = littlefs_rust::ImageBuilder::new(littlefs_rust::Config {
        block_size: 4096,
        block_count: storage::SIZE / 4096,
    })
    .unwrap();
    if let Some(bytes) = file {
        fs.add_ctz_file("/config.yaml", bytes).unwrap();
    }
    let image = fs.build().unwrap();
    storage::load(STARTUP_PINS, |offset, bytes| {
        let start = (offset - storage::OFFSET) as usize;
        bytes.copy_from_slice(&image[start..start + bytes.len()]);
        true
    })
}
