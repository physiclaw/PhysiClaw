//! A duplex serial peer for the real host. Only the board pins are virtual.
#![forbid(unsafe_code)]

use paw::{
    Controller, Device, INPUT_DRAIN_TIMEOUT_US, INPUT_QUIET_US, Outputs, STARTUP_PINS, config,
    storage,
};
use std::{
    collections::VecDeque,
    env,
    error::Error,
    fmt,
    fs::File,
    io::{self, Read, Write},
    path::PathBuf,
    process::ExitCode,
    sync::mpsc::{self, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

const USAGE: &str = "usage: simulator <profile.yaml> [--check-image]";

struct Pins {
    outputs: Outputs,
    rx: mpsc::Receiver<([u8; 128], usize)>,
    buffered: VecDeque<u8>,
}

impl fmt::Write for Pins {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let mut out = io::stdout().lock();
        out.write_all(text.as_bytes()).map_err(|_| fmt::Error)?;
        if text.ends_with('\n') {
            out.flush().map_err(|_| fmt::Error)?;
        }
        Ok(())
    }
}

impl paw::stepper::PulseSink for Pins {
    fn pulse(&mut self, _steps: [i8; 2]) -> bool {
        self.outputs.motors_enabled()
    }
}

impl Device for Pins {
    fn apply(&mut self, state: Outputs) {
        self.outputs = state;
    }

    fn gate_high(&self) -> bool {
        self.outputs.armed
    }

    fn discard_input(&mut self) -> bool {
        // One pipe write can span the current chunk and several more reads.
        self.buffered.clear();
        let start = Instant::now();
        let timeout = Duration::from_micros(INPUT_DRAIN_TIMEOUT_US);
        let quiet = Duration::from_micros(INPUT_QUIET_US);
        while let Some(remaining) = timeout.checked_sub(start.elapsed()) {
            if self.rx.recv_timeout(quiet.min(remaining)).is_err() {
                return remaining >= quiet;
            }
        }
        false
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("simulator: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let path = PathBuf::from(
        args.next()
            .filter(|arg| arg != "--check-image")
            .ok_or(USAGE)?,
    );
    let check_image = match (args.next(), args.next()) {
        (None, None) => false,
        (Some(flag), None) if flag == "--check-image" => true,
        _ => return Err(USAGE.into()),
    };

    // Read one extra byte so an oversized input cannot pass as a valid prefix.
    let mut yaml = String::new();
    File::open(&path)
        .and_then(|file| {
            file.take(config::MAX_CONFIG_BYTES as u64 + 1)
                .read_to_string(&mut yaml)
        })
        .map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let config = STARTUP_PINS
        .parse(&yaml)
        .map_err(|error| format!("invalid configuration in {}: {error}", path.display()))?;
    if check_image {
        verify_image(&config)
    } else {
        Ok(simulate(&config)?)
    }
}

// Packaging passes the exact filesystem bytes to the embedded reader.
fn verify_image(config: &config::Config) -> Result<(), Box<dyn Error>> {
    let mut image = Vec::with_capacity(storage::SIZE + 1);
    io::stdin()
        .lock()
        .take(storage::SIZE as u64 + 1)
        .read_to_end(&mut image)?;
    if image.len() != storage::SIZE {
        return Err(format!("expected a {}-byte LittleFS image", storage::SIZE).into());
    }
    let loaded = storage::load(STARTUP_PINS, |addr, dest| {
        let start = (addr - storage::OFFSET) as usize;
        dest.copy_from_slice(&image[start..start + dest.len()]);
        true
    })?;
    if &loaded != config {
        return Err("LittleFS does not match the source profile".into());
    }
    writeln!(
        io::stdout().lock(),
        "{} /config.yaml verified",
        config.label
    )?;
    Ok(())
}

fn simulate(config: &config::Config) -> io::Result<()> {
    let (tx, rx) = mpsc::sync_channel(1);
    let reader = thread::Builder::new().spawn(move || {
        let mut input = io::stdin().lock();
        let mut buf = [0; 128];
        loop {
            let n = match input.read(&mut buf) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                result => result?,
            };
            if n == 0 || tx.send((buf, n)).is_err() {
                return Ok(());
            }
        }
    })?;
    let pins = Pins {
        outputs: Outputs::default(),
        rx,
        buffered: VecDeque::with_capacity(128),
    };
    let mut controller = Controller::new(Some(config), true, pins);
    let start = Instant::now();
    let now = || u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX);
    loop {
        controller.tick(now());
        if let Some(byte) = controller.device_mut().buffered.pop_front() {
            controller.receive(byte, now());
            continue;
        }
        // A desktop scheduler can sleep through a whole step interval. Poll
        // near a pulse deadline, sleep on the input channel while stationary.
        let timeout = match controller.next_step_us() {
            Some(due) if due.saturating_sub(now()) <= 500 => Duration::ZERO,
            _ => Duration::from_micros(250),
        };
        let (buf, n) = match controller.device().rx.recv_timeout(timeout) {
            Ok(chunk) => chunk,
            Err(RecvTimeoutError::Timeout) => continue,
            // A pipe can close immediately after a final synchronization
            // command. Keep ticking until its reply or an alarm is written.
            Err(RecvTimeoutError::Disconnected) if controller.awaiting_reply() => {
                thread::sleep(timeout);
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                return reader
                    .join()
                    .map_err(|_| io::Error::other("input thread failed"))?;
            }
        };
        controller.device_mut().buffered.extend(&buf[..n]);
    }
}
