//! TMC2209 startup, runtime status and recovery checks (rev. 1.09 §§4, 5, 9).
//! Only startup writes registers. Runtime checks leave fault flags intact.

use crate::config::DriverConfig;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    InvalidSettings,
    Io,
    Echo,
    Reply,
    Mismatch { address: u8, register: u8 },
}

/// UART1 at 115200 8N1. Transfer entire slices with a bounded timeout. RX
/// stays enabled during TX. Allow four bit times after a reply before TX.
pub trait Bus {
    /// # Errors
    /// Return [`Error::Io`] if the frame cannot be written in full.
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error>;

    /// # Errors
    /// Return [`Error::Io`] for a UART error or a timeout before the last byte.
    fn read(&mut self, bytes: &mut [u8]) -> Result<(), Error>;
    /// Read a previously requested response without waiting for the UART.
    ///
    /// # Errors
    /// Return [`Error::Io`] for missing or extra bytes in the buffered frame.
    fn read_buffered(&mut self, bytes: &mut [u8]) -> Result<(), Error>;
}

const GCONF: u8 = 0x00;
const GSTAT: u8 = 0x01;
const IFCNT: u8 = 0x02;
const NODECONF: u8 = 0x03;
const IOIN: u8 = 0x06;
const IHOLD_IRUN: u8 = 0x10;
const TPOWERDOWN: u8 = 0x11;
const TPWMTHRS: u8 = 0x13;
const VACTUAL: u8 = 0x22;
const CHOPCONF: u8 = 0x6c;
const PWMCONF: u8 = 0x70;

const MODE: u32 = (1 << 8) | (1 << 7) | (1 << 6); // filter, MSTEP_REG_SELECT, PDN_DISABLE
const STEALTH_CHOP: u32 = 0xc10d_0024; // automatic PWM scaling and tuning
const SEND_DELAY: u32 = 2 << 8; // 24 bit times on the shared bus
const DISABLED_PINS: u32 = 0xff00_018d; // VERSION, SPREAD, STEP, MS2, MS1, ENN
const DIR_PIN: u32 = 1 << 9;

fn check_pins(bus: &mut impl Bus, address: u8, mask: u32) -> Result<(), Error> {
    let pins = read_register(bus, address, IOIN)?;
    if pins & mask != 0x2100_0001 | (u32::from(address) << 2) {
        return Err(Error::Mismatch {
            address,
            register: IOIN,
        });
    }
    Ok(())
}

// As in TMCStepper 0.7, truncate to mA, then derive IHOLD from the
// quantized IRUN. The supported 0.05–0.40 A range always uses VSENSE=1
// with 100 mΩ shunts (TMC2209 §9).
fn current_register(driver: DriverConfig) -> u32 {
    const MA_PER_STEP: f32 = 180.0 / (0.100 + 0.020) / core::f32::consts::SQRT_2 / 32.0;
    let milliamps = (f64::from(driver.run_amps) * 1000.0) as u16;
    let run = (f32::from(milliamps) / MA_PER_STEP - 1.0) as u32;
    let hold = (run as f32 * (driver.hold_amps / driver.run_amps)) as u32;
    (1 << 16) | (run << 8) | hold // IHOLDDELAY=1
}

/// Both drivers share a wire. Each must have a unique MS1/MS2 address
/// so that the write count and register readbacks can be verified.
///
/// # Errors
/// Rejects invalid settings before sending any bytes. Communication faults
/// and unexpected register values abort setup. Keep both drivers disabled.
pub fn configure(
    bus: &mut impl Bus,
    settings: [DriverConfig; 2],
) -> Result<ConfiguredDrivers, Error> {
    if settings[0].address == settings[1].address || settings.iter().any(|d| d.address > 3) {
        return Err(Error::InvalidSettings);
    }
    let steps = settings[0].microsteps;
    if !steps.is_power_of_two() || steps > 256 || steps != settings[1].microsteps {
        return Err(Error::InvalidSettings);
    }
    if !settings
        .iter()
        .all(|d| 0.05 <= d.hold_amps && d.hold_amps <= d.run_amps && d.run_amps <= 0.4)
    {
        return Err(Error::InvalidSettings);
    }
    let mres = 8 - steps.ilog2(); // 256 microsteps = 0, full step = 8
    // TMCStepper defaults: INTPOL=1, HSTRT=5, TOFF=3. With use_enable
    // false, the shared disable pin controls ENN and TOFF stays constant.
    let chopper = 0x1000_0053 | (mres << 24) | (1 << 17); // VSENSE=1

    // Set SENDDELAY=2 on both nodes before any reads (datasheet §4.1.2).
    for driver in settings {
        write_register(bus, driver.address, NODECONF, SEND_DELAY)?;
    }

    let mut expected = [0_u8; 2];
    for (driver, count) in settings.into_iter().zip(&mut expected) {
        let address = driver.address;
        check_pins(bus, address, DISABLED_PINS | DIR_PIN)?;
        let writes = [
            // Repeat the write-only bus setting inside the IFCNT check.
            (NODECONF, SEND_DELAY),
            (GSTAT, 1),   // clear the power-on reset flag
            (VACTUAL, 0), // external STEP/DIR only
            (IHOLD_IRUN, current_register(driver)),
            (TPOWERDOWN, 20),
            (TPWMTHRS, 0), // no automatic transition to SpreadCycle
            (PWMCONF, STEALTH_CHOP),
            (CHOPCONF, chopper),
            (GCONF, MODE),
        ];
        // IHOLD_IRUN is write-only. IFCNT increments once per accepted
        // write, even when the value didn't change.
        *count =
            u8::try_from(read_register(bus, address, IFCNT)?).map_err(|_| Error::Mismatch {
                address,
                register: IFCNT,
            })?;
        for (register, value) in writes {
            write_register(bus, address, register, value)?;
            *count = count.wrapping_add(1);
        }
    }

    let drivers = ConfiguredDrivers {
        addresses: settings.map(|d| d.address),
        counts: expected,
        chopper,
        pending: None,
    };
    drivers.verify_registers(bus)?;
    Ok(drivers)
}

/// Expected driver state after the last startup write.
#[derive(Debug, Eq, PartialEq)]
pub struct ConfiguredDrivers {
    addresses: [u8; 2],
    counts: [u8; 2],
    chopper: u32,
    pending: Option<usize>,
}

impl ConfiguredDrivers {
    /// Alternate nodes every 10 ms. One request and reply takes about 1.3 ms
    /// at 115200 baud. Leave the UART to collect both echo and reply between
    /// calls so the foreground never waits for a driver during motion.
    ///
    /// # Errors
    /// Stop on a missing or invalid frame, reset, driver fault or undervoltage.
    pub fn poll_status(&mut self, bus: &mut impl Bus) -> Result<(), Error> {
        let next = self.pending.map_or(0, |index| 1 - index);
        self.finish_status(|frame| bus.read_buffered(frame))?;
        bus.write(&read_request(self.addresses[next], GSTAT))?;
        self.pending = Some(next);
        Ok(())
    }

    fn finish_status(
        &mut self,
        receive: impl FnOnce(&mut [u8]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let Some(index) = self.pending.take() else {
            return Ok(());
        };
        let address = self.addresses[index];
        let mut frame = [0; 12];
        receive(&mut frame)?;
        if frame[..4] != read_request(address, GSTAT) {
            return Err(Error::Echo);
        }
        if decode_reply(GSTAT, &frame[4..])? != 0 {
            return Err(Error::Mismatch {
                address,
                register: GSTAT,
            });
        }
        Ok(())
    }

    /// Read both nodes with ARM low. Leave reset and fault flags intact.
    ///
    /// # Errors
    /// Keep ARM low on communication errors or unexpected pin or register values.
    pub fn verify_for_rearm(&mut self, bus: &mut impl Bus) -> Result<(), Error> {
        // A stop can arrive before the last poll's reply. With ARM low we
        // can wait for it before starting a new transaction on the shared bus.
        self.finish_status(|frame| bus.read(frame))?;
        for address in self.addresses {
            // DIR retains the last motion's polarity. STEP must still be low.
            check_pins(bus, address, DISABLED_PINS)?;
        }
        self.verify_registers(bus)
    }

    fn verify_registers(&self, bus: &mut impl Bus) -> Result<(), Error> {
        for (address, count) in self.addresses.into_iter().zip(self.counts) {
            for (register, value) in [
                (IFCNT, u32::from(count)),
                (GCONF, MODE),
                (CHOPCONF, self.chopper),
                (PWMCONF, STEALTH_CHOP),
                (GSTAT, 0),
            ] {
                if read_register(bus, address, register)? != value {
                    return Err(Error::Mismatch { address, register });
                }
            }
        }
        Ok(())
    }
}

fn write_register(bus: &mut impl Bus, address: u8, register: u8, value: u32) -> Result<(), Error> {
    let [a, b, c, d] = value.to_be_bytes();
    let mut frame = [0x05, address, register | 0x80, a, b, c, d, 0];
    frame[7] = crc(&frame[..7]);
    send(bus, frame)
}

fn read_register(bus: &mut impl Bus, address: u8, register: u8) -> Result<u32, Error> {
    send(bus, read_request(address, register))?;
    let mut reply = [0; 8];
    bus.read(&mut reply)?;
    decode_reply(register, &reply)
}

fn read_request(address: u8, register: u8) -> [u8; 4] {
    let mut frame = [0x05, address, register, 0];
    frame[3] = crc(&frame[..3]);
    frame
}

fn decode_reply(register: u8, reply: &[u8]) -> Result<u32, Error> {
    if reply.len() != 8 || reply[..3] != [0x05, 0xff, register] || crc(&reply[..7]) != reply[7] {
        return Err(Error::Reply);
    }
    Ok(u32::from_be_bytes([reply[3], reply[4], reply[5], reply[6]]))
}

fn send<const N: usize>(bus: &mut impl Bus, request: [u8; N]) -> Result<(), Error> {
    bus.write(&request)?;
    // On a single wire, RX observes everything TX sends.
    let mut echo = [0; N];
    bus.read(&mut echo)?;
    if echo != request {
        return Err(Error::Echo);
    }
    Ok(())
}

// CRC-8/ATM with each UART byte consumed least-significant bit first.
fn crc(bytes: &[u8]) -> u8 {
    let mut checksum = 0_u8;
    for &byte in bytes {
        checksum ^= byte.reverse_bits();
        for _ in 0..8 {
            checksum = (checksum << 1) ^ if checksum & 0x80 == 0 { 0 } else { 7 };
        }
    }
    checksum
}

#[cfg(test)]
#[path = "../tests/unit/tmc2209.rs"]
mod tests;
