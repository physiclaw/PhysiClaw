extern crate std;
use super::*;
use crate::{
    config::{self, Engine},
    fixtures::PCW,
};
use std::collections::VecDeque;

fn profile() -> [DriverConfig; 2] {
    let Engine::Rmt(wiring) = config::parse(PCW).unwrap().engine else {
        panic!("expected RMT motor wiring")
    };
    wiring.drivers
}

#[derive(PartialEq)]
enum Fault {
    None,
    MissingReply,
    Echo,
    Crc,
    WrongRegister,
    InvalidInitialCount,
    LostWrite(u8),
    Readback(u8),
}

const BAD_RESPONSES: [(Fault, Error); 4] = [
    (Fault::MissingReply, Error::Io),
    (Fault::Echo, Error::Echo),
    (Fault::Crc, Error::Reply),
    (Fault::WrongRegister, Error::Reply),
];

struct Drivers {
    registers: [[u32; 128]; 4],
    rx: VecDeque<u8>,
    fault: Fault,
}

impl Drivers {
    fn new(fault: Fault) -> Self {
        let mut registers = [[0; 128]; 4];
        for (regs, pins) in registers.iter_mut().zip([0x41, 0x45, 0x49, 0x4d]) {
            regs[IOIN as usize] = 0x2100_0000 | pins;
        }
        registers[1][IFCNT as usize] = 253; // force counter rollover during setup
        Self {
            registers,
            rx: VecDeque::new(),
            fault,
        }
    }
}

impl Bus for Drivers {
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        assert!(self.rx.is_empty());
        assert_eq!(bytes[0], 5);
        assert_eq!(crc(&bytes[..bytes.len() - 1]), bytes[bytes.len() - 1]);
        self.rx.extend(bytes);
        let address = bytes[1] as usize;
        let register = bytes[2] & 0x7f;
        if bytes[2] & 0x80 != 0 {
            if address == 1
                && self.fault == Fault::LostWrite(register)
                && (register != NODECONF || self.registers[address][NODECONF as usize] != 0)
            {
                return Ok(()); // local echo is present even if the driver misses a write
            }
            let regs = &mut self.registers[address];
            let value = u32::from_be_bytes(bytes[3..7].try_into().unwrap());
            regs[register as usize] = if register == GSTAT { 0 } else { value };
            regs[IFCNT as usize] = (regs[IFCNT as usize] + 1) & 0xff;
            return Ok(());
        }
        // Both selected nodes need SENDDELAY before the first read.
        assert_eq!(
            self.registers
                .iter()
                .filter(|r| r[NODECONF as usize] == 0x200)
                .count(),
            2
        );
        let mut value = self.registers[address][register as usize];
        let mut reply = [0x05, 0xff, register, 0, 0, 0, 0, 0];
        if address == 1 {
            match self.fault {
                Fault::MissingReply => return Ok(()),
                Fault::Echo => self.rx[0] ^= 1,
                Fault::WrongRegister => reply[2] ^= 1,
                Fault::InvalidInitialCount if register == IFCNT && value == 254 => {
                    value |= 0x100;
                }
                Fault::Readback(reg) if reg == register => value ^= 1,
                _ => {}
            }
        }
        reply[3..7].copy_from_slice(&value.to_be_bytes());
        reply[7] = crc(&reply[..7]);
        if address == 1 && self.fault == Fault::Crc {
            reply[7] ^= 1;
        }
        self.rx.extend(reply);
        Ok(())
    }

    fn read(&mut self, bytes: &mut [u8]) -> Result<(), Error> {
        for byte in bytes {
            *byte = self.rx.pop_front().ok_or(Error::Io)?;
        }
        Ok(())
    }

    fn read_buffered(&mut self, bytes: &mut [u8]) -> Result<(), Error> {
        self.read(bytes)?;
        if !self.rx.is_empty() {
            return Err(Error::Io);
        }
        Ok(())
    }
}

#[test]
fn runtime_poll_rejects_trailing_bytes_after_a_valid_response() {
    let mut bus = Drivers::new(Fault::None);
    let mut drivers = configure(&mut bus, profile()).unwrap();
    drivers.poll_status(&mut bus).unwrap();
    bus.rx.push_back(0);
    assert_eq!(drivers.poll_status(&mut bus), Err(Error::Io));
    assert_eq!(bus.rx.pop_front(), Some(0));
}

#[test]
fn runtime_polls_alternate_nodes_without_writing_any_registers() {
    let mut bus = Drivers::new(Fault::None);
    let mut drivers = configure(&mut bus, profile()).unwrap();
    let before = bus.registers;
    for i in 0..10_000 {
        drivers.poll_status(&mut bus).unwrap();
        assert_eq!(bus.rx.len(), 12);
        assert_eq!(bus.rx[1], (i % 2) as u8);
        assert_eq!(bus.rx[2], GSTAT);
    }
    // An abort can occur with an outstanding request on either node.
    drivers.verify_for_rearm(&mut bus).unwrap();
    assert!(bus.rx.is_empty());
    drivers.poll_status(&mut bus).unwrap();
    drivers.verify_for_rearm(&mut bus).unwrap();
    assert!(bus.rx.is_empty());
    assert_eq!(bus.registers, before);
}

#[test]
fn runtime_faults_are_detected_on_either_node_even_during_a_stop() {
    for address in [0_u8, 1] {
        for flags in [1, 2, 4, 7] {
            for stopping in [true, false] {
                let mut bus = Drivers::new(Fault::None);
                let mut drivers = configure(&mut bus, profile()).unwrap();
                bus.registers[usize::from(address)][GSTAT as usize] = flags;
                for _ in 0..=address {
                    drivers.poll_status(&mut bus).unwrap();
                }
                let result = if stopping {
                    drivers.verify_for_rearm(&mut bus)
                } else {
                    drivers.poll_status(&mut bus)
                };
                assert_eq!(
                    result,
                    Err(Error::Mismatch {
                        address,
                        register: GSTAT
                    })
                );
                assert_eq!(bus.registers[usize::from(address)][GSTAT as usize], flags);
                assert!(bus.rx.is_empty());
            }
        }
    }
}

#[test]
fn runtime_poll_rejects_missing_or_corrupt_frames() {
    for (fault, error) in BAD_RESPONSES {
        let mut bus = Drivers::new(Fault::None);
        let mut drivers = configure(&mut bus, profile()).unwrap();
        bus.fault = fault;
        drivers.poll_status(&mut bus).unwrap();
        drivers.poll_status(&mut bus).unwrap();
        assert_eq!(drivers.poll_status(&mut bus), Err(error));
        assert!(bus.rx.is_empty());
    }
}

#[test]
fn uart_vectors() {
    assert_eq!(crc(&[5, 0, 0]), 0x48);
    assert_eq!(crc(&[5, 0, 2]), 0x8f);
    assert_eq!(crc(&[5, 0xff, 2, 0, 0, 0, 174]), 0);
}

#[test]
fn both_drivers_match_the_profile_even_when_ifcnt_wraps() {
    let mut bus = Drivers::new(Fault::None);
    configure(&mut bus, profile()).unwrap();
    assert!(bus.rx.is_empty());
    for regs in &bus.registers[..2] {
        assert_eq!(regs[0], 0x1c0);
        assert_eq!(regs[0x03], 0x200);
        assert_eq!(regs[0x10], 0x0001_0b04);
        assert_eq!(regs[0x11], 20);
        assert_eq!(regs[0x13], 0);
        assert_eq!(regs[0x22], 0);
        assert_eq!(regs[0x6c], 0x1402_0053);
        assert_eq!(regs[0x70], 0xc10d_0024);
    }
}

#[test]
fn recovery_reads_both_disabled_drivers_without_clearing_faults() {
    let mut bus = Drivers::new(Fault::None);
    let mut drivers = configure(&mut bus, profile()).unwrap();
    for address in [0_u8, 1] {
        let index = usize::from(address);
        bus.registers[index][IOIN as usize] |= DIR_PIN;
        let original = bus.registers;
        drivers.verify_for_rearm(&mut bus).unwrap();
        assert_eq!(bus.registers, original);
        for (register, changed) in [
            (IOIN, 1),           // ENN low
            (IOIN, 1 << 7),      // STEP high
            (IFCNT, 1),          // unaccounted write
            (GCONF, 1 << 7),     // pin-selected microsteps
            (CHOPCONF, 1 << 24), // changed MRES
            (PWMCONF, 1),
            (GSTAT, 1), // driver reset
            (GSTAT, 2), // driver error
        ] {
            bus.registers[index][register as usize] ^= changed;
            let faulted = bus.registers;
            assert_eq!(
                drivers.verify_for_rearm(&mut bus),
                Err(Error::Mismatch { address, register })
            );
            assert_eq!(bus.registers, faulted);
            bus.registers = original;
        }
    }
}

#[test]
fn current_register_truncates_run_milliamps_and_scaled_hold_current() {
    for (run_amps, hold_amps, expected) in [
        (0.050, 0.050, 0x0001_0000),
        (0.166, 0.166, 0x0001_0303), // f32 promoted to double, then 165 mA
        (0.250, 0.125, 0x0001_0603),
        (0.400, 0.250, 0x0001_0b06),
        (0.400, 0.400, 0x0001_0b0b),
    ] {
        let settings = [0, 1].map(|address| DriverConfig {
            address,
            run_amps,
            hold_amps,
            microsteps: 16,
        });
        let mut bus = Drivers::new(Fault::None);
        configure(&mut bus, settings).unwrap();
        assert_eq!(bus.registers[0][0x10], expected);
    }
}

#[test]
fn both_nodes_must_see_disabled_outputs_and_their_own_address_straps() {
    for address in 0..=3 {
        let mut settings = profile();
        settings[1].address = address;
        settings[0].address = address ^ 1;
        for bit in [0, 2, 3, 7, 8, 9, 24] {
            let mut bus = Drivers::new(Fault::None);
            bus.registers[usize::from(address)][IOIN as usize] ^= 1 << bit;
            assert_eq!(
                configure(&mut bus, settings),
                Err(Error::Mismatch {
                    address,
                    register: IOIN
                })
            );
        }
    }
}

#[test]
fn each_axis_uses_its_own_uart_address_and_current() {
    for (x, y) in [(0, 1), (1, 0), (3, 2), (1, 3)] {
        let settings = [
            DriverConfig {
                address: x,
                run_amps: 0.3,
                hold_amps: 0.1,
                microsteps: 32,
            },
            DriverConfig {
                address: y,
                run_amps: 0.2,
                hold_amps: 0.2,
                microsteps: 32,
            },
        ];
        let mut bus = Drivers::new(Fault::None);
        let mut drivers = configure(&mut bus, settings).unwrap();
        drivers.verify_for_rearm(&mut bus).unwrap();
        for (address, current) in [(x, 0x0001_0802), (y, 0x0001_0505)] {
            let regs = &bus.registers[usize::from(address)];
            assert_eq!(regs[IHOLD_IRUN as usize], current);
            assert_eq!(regs[CHOPCONF as usize], 0x1302_0053);
        }
    }
}

#[test]
fn reject_invalid_settings_before_writing_either_driver() {
    let mut bus = Drivers::new(Fault::None);
    let original = bus.registers;
    for (x, y) in [(0, 0), (3, 3), (4, 0), (1, 255)] {
        let mut settings = profile();
        settings[0].address = x;
        settings[1].address = y;
        assert_eq!(configure(&mut bus, settings), Err(Error::InvalidSettings));
    }
    for (run, hold) in [
        (0.049, 0.049),
        (0.4, 0.049),
        (0.401, 0.1),
        (0.2, 0.3),
        (0.4, 0.0),
        (0.4, -0.1),
        (f32::NAN, 0.1),
        (0.4, f32::NAN),
    ] {
        let mut settings = profile();
        settings[1].run_amps = run;
        settings[1].hold_amps = hold;
        assert_eq!(configure(&mut bus, settings), Err(Error::InvalidSettings));
    }
    for (x, y) in [(0, 0), (3, 3), (512, 512), (16, 32)] {
        let mut settings = profile();
        settings[0].microsteps = x;
        settings[1].microsteps = y;
        assert_eq!(configure(&mut bus, settings), Err(Error::InvalidSettings));
    }
    assert_eq!(bus.registers, original);
}

#[test]
fn reject_a_malformed_initial_counter_even_with_a_valid_crc() {
    let mut drivers = Drivers::new(Fault::InvalidInitialCount);
    assert_eq!(
        configure(&mut drivers, profile()),
        Err(Error::Mismatch {
            address: 1,
            register: IFCNT
        })
    );
    // Only the initial bus setup may have reached the affected driver.
    assert_eq!(drivers.registers[1][IFCNT as usize], 254);
}

#[test]
fn a_local_echo_does_not_prove_that_a_driver_accepted_a_write() {
    for register in [NODECONF, IHOLD_IRUN, TPOWERDOWN, TPWMTHRS, VACTUAL] {
        assert_eq!(
            configure(&mut Drivers::new(Fault::LostWrite(register)), profile()),
            Err(Error::Mismatch {
                address: 1,
                register: IFCNT
            })
        );
    }
}

#[test]
fn reject_missing_corrupt_and_misdirected_responses() {
    for (fault, error) in BAD_RESPONSES {
        let mut bus = Drivers::new(Fault::None);
        let mut drivers = configure(&mut bus, profile()).unwrap();
        bus.fault = fault;
        assert_eq!(drivers.verify_for_rearm(&mut bus), Err(error));
        assert_eq!(
            configure(&mut Drivers::new(bus.fault), profile()),
            Err(error)
        );
    }
}

#[test]
fn reject_incorrect_registers_even_when_write_count_matches() {
    for register in [IOIN, GCONF, CHOPCONF, PWMCONF, GSTAT] {
        assert_eq!(
            configure(&mut Drivers::new(Fault::Readback(register)), profile()),
            Err(Error::Mismatch {
                address: 1,
                register
            })
        );
    }
}
