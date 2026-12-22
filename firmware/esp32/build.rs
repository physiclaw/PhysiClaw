//! Reserve actuator pins before `LittleFS` is mounted. Only the pin lists
//! are linked into the firmware and simulator.
#![forbid(unsafe_code)]

use std::{env, error::Error, fs, path::PathBuf};

// Cargo builds this script before the library. Compile its parser here, too.
#[allow(dead_code)]
#[path = "src/config/mod.rs"]
mod config;

const PROFILES: [&str; 2] = [
    include_str!("../config/mks-dlc32.yaml"),
    include_str!("../config/pcw-mc-01.yaml"),
];

fn main() -> Result<(), Box<dyn Error>> {
    // The compiler tracks the included profiles and parser as script inputs.
    println!("cargo::rerun-if-changed=build.rs");
    let mut pwm = Vec::new();
    let mut arm = Vec::new();
    for yaml in PROFILES {
        let cfg = config::parse(yaml)?;
        if !pwm.contains(&cfg.pwm_pin) {
            pwm.push(cfg.pwm_pin);
        }
        if let Some(io) = cfg.interlock {
            arm.push(io.arm);
        }
    }

    // Check every profile against the combined pin reservations.
    let startup = config::StartupPins {
        pwm: &pwm,
        arm: &arm,
    };
    for yaml in PROFILES {
        startup.parse(yaml)?;
    }
    let out = PathBuf::from(env::var_os("OUT_DIR").ok_or("missing Cargo output directory")?);
    fs::write(out.join("startup_pwm.bin"), pwm)?;
    fs::write(out.join("startup_arm.bin"), arm)?;
    Ok(())
}
