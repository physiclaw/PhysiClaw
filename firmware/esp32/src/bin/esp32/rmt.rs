//! Two RMT step channels with STEP/DIR and a shared TMC2209 UART.
use crate::pins::Pins;
use esp_hal::{
    Blocking,
    delay::Delay,
    gpio::{Level, Output},
    peripherals::{RMT, UART1},
    rmt::{CHANNEL_RAM_SIZE, Channel, PulseCode, Rmt, Tx, TxChannelConfig, TxChannelCreator},
    time::{Instant, Rate},
    uart::{Config as UartConfig, Uart},
};
use paw::{
    Outputs,
    config::{Config, RmtConfig},
    tmc2209::{self, Error},
};

struct DriverBus(Uart<'static, Blocking>);

impl tmc2209::Bus for DriverBus {
    fn write(&mut self, bytes: &[u8]) -> Result<(), Error> {
        // The previous echo has drained, so an entire request (≤8 bytes)
        // should fit immediately. A partial frame is a bus error.
        if !self.0.write_ready() || self.0.write(bytes) != Ok(bytes.len()) {
            return Err(Error::Io);
        }
        Ok(())
    }

    fn read(&mut self, mut bytes: &mut [u8]) -> Result<(), Error> {
        let start = Instant::now();
        while !bytes.is_empty() {
            if start.elapsed().as_micros() >= 5_000 {
                return Err(Error::Io);
            }
            let n = self.0.read_buffered(bytes).map_err(|_| Error::Io)?;
            bytes = &mut bytes[n..];
        }
        // Allow the node to release TMC_BUS (four bit times at 115200).
        Delay::new().delay_micros(50);
        Ok(())
    }

    fn read_buffered(&mut self, bytes: &mut [u8]) -> Result<(), Error> {
        if self.0.read_buffered(bytes) != Ok(bytes.len()) || self.0.read_ready() {
            return Err(Error::Io);
        }
        Ok(())
    }
}

/// UART1 belongs to the foreground. The step interrupt only needs RMT and GPIO.
pub struct Drivers {
    bus: DriverBus,
    settings: tmc2209::ConfiguredDrivers,
}

impl Drivers {
    pub fn poll_status(&mut self) -> Result<(), Error> {
        self.settings.poll_status(&mut self.bus)
    }

    pub fn verify_for_rearm(&mut self) -> Result<(), Error> {
        self.settings.verify_for_rearm(&mut self.bus)
    }
}

pub struct Motors {
    invert_dir: [bool; 2],
    disable: Output<'static>,
    direction: [Output<'static>; 2],
    // Retain both HAL channel guards and their pins for the life of the driver.
    _step: [Channel<'static, Blocking, Tx>; 2],
    active: [bool; 2],
}

impl Motors {
    pub fn init(
        rmt: RMT<'static>,
        uart: UART1<'static>,
        pins: &mut Pins,
        cfg: &Config,
        wiring: RmtConfig,
        gate_low: bool,
    ) -> Option<(Self, Drivers)> {
        let disable = pins.output(wiring.disable, Level::High);
        let rmt = Rmt::new(rmt, Rate::from_mhz(80)).expect("ESP32 supports the 80 MHz RMT clock");
        let tx = TxChannelConfig::default()
            .with_clk_divider(80) // 1 tick per microsecond
            .with_idle_output(true)
            .with_idle_output_level(Level::Low);
        let step = [
            rmt.channel0
                .configure_tx(pins.take(wiring.step[0]), tx)
                .expect("RMT accepts the 1 MHz step clock"),
            rmt.channel1
                .configure_tx(pins.take(wiring.step[1]), tx)
                .expect("RMT accepts the 1 MHz step clock"),
        ];
        let pulse = PulseCode::new(
            Level::Low,
            u16::from(cfg.dir_delay_us()),
            Level::High,
            u16::from(cfg.pulse_us()),
        );
        let waveforms_ok = preload(pulse);
        let direction = wiring.direction.map(|pin| pins.output(pin, Level::Low));
        let uart = Uart::new(uart, UartConfig::default().with_baudrate(115_200))
            .expect("UART1 supports 115200 baud")
            .with_tx(pins.take(wiring.tx))
            .with_rx(pins.take(wiring.rx));
        let mut bus = DriverBus(uart);
        Delay::new().delay_millis(1);
        if !gate_low || !waveforms_ok {
            return None;
        }
        let settings = tmc2209::configure(&mut bus, wiring.drivers).ok()?;
        let motors = Self {
            invert_dir: cfg.invert_dir,
            active: [false; 2],
            disable,
            direction,
            _step: step,
        };
        Some((motors, Drivers { bus, settings }))
    }

    #[must_use]
    pub fn apply(&mut self, state: Outputs) -> bool {
        let requested = state.motors_enabled();
        let enabled = requested && self.healthy();
        self.disable.set_level(Level::from(!enabled));
        enabled == requested
    }

    #[must_use]
    pub fn ready_to_rearm(&self) -> bool {
        self.disable.is_set_high() && !self.busy() && self.healthy()
    }

    #[inline(always)]
    pub fn healthy(&self) -> bool {
        let status = RMT::regs().int_raw().read();
        !status.ch0_err().bit() && !status.ch1_err().bit()
    }

    #[inline(always)]
    pub fn busy(&self) -> bool {
        let status = RMT::regs().int_raw().read();
        (self.active[0] && !status.ch0_tx_end().bit())
            || (self.active[1] && !status.ch1_tx_end().bit())
    }

    #[inline(always)]
    #[must_use]
    pub fn pulse(&mut self, steps: [i8; 2]) -> bool {
        if self.disable.is_set_high() || self.busy() || !self.healthy() {
            return false;
        }
        for (i, step) in steps.into_iter().enumerate() {
            if step != 0 {
                self.direction[i].set_level(Level::from((step < 0) ^ self.invert_dir[i]));
            }
        }
        // Clear old completions and leave errors latched. Start only the
        // selected channels, each with one preloaded pulse.
        let rmt = RMT::regs();
        rmt.int_clr()
            .write(|w| w.ch0_tx_end().set_bit().ch1_tx_end().set_bit());
        self.active = steps.map(|step| step != 0);
        for (i, start) in self.active.into_iter().enumerate() {
            if start {
                rmt.chconf1(i)
                    .modify(|_, w| w.mem_rd_rst().set_bit().tx_start().set_bit());
            }
        }
        true
    }
}

/// Install the two identical one-shot waveforms once, with the drivers disabled.
/// esp-hal configures direct RAM access and reserves one block per TX channel.
fn preload(pulse: PulseCode) -> bool {
    const RMT_RAM: *mut PulseCode = core::ptr::without_provenance_mut(0x3ff5_6800);
    for channel in 0..2 {
        RMT::regs()
            .chconf1(channel)
            .modify(|_, w| w.mem_owner().clear_bit().tx_conti_mode().clear_bit());
        let first = RMT_RAM.wrapping_add(channel * CHANNEL_RAM_SIZE);
        let end = first.wrapping_add(1);
        // SAFETY: On ESP32 the two exclusive, idle TX channels own these
        // aligned RMT RAM blocks. Each block holds at least two 32-bit words.
        unsafe {
            first.write_volatile(pulse);
            end.write_volatile(PulseCode::end_marker());
            if first.read_volatile() != pulse || end.read_volatile() != PulseCode::end_marker() {
                return false;
            }
        }
    }
    true
}
