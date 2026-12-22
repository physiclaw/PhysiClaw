//! Continuous I²S0 output while the motors are enabled. GPIO owns the
//! latch during startup and takes it back before any stop or FIFO reset.
use crate::{clock, pins::Pins};
use esp_hal::{
    efuse::Efuse,
    gpio::{Level, Output, OutputSignal},
    peripherals::{DPORT, I2S0},
};
use paw::{config::ShiftConfig, i2so};

pub type Motors = i2so::Motors<Bus>;

const PRIME_FRAMES: u8 = 8;
const PRIME_US: u32 = PRIME_FRAMES as u32 * i2so::FRAME_US as u32;
const HANDOFF_US: u32 = PRIME_US + 8;
const CLOCK_DIV: u8 = 10;
const BCK_DIV: u8 = 2;
const SLOT_BITS: u8 = 16;

// Only a verified emulator may use GPIO to issue steps. A failed probe
// leaves the bus disabled, with GPIO still able to latch the disable bit.
enum Transmitter {
    Disabled,
    Emulated,
    I2s {
        _peripheral: I2S0<'static>,
        running: bool,
    },
}

pub struct Bus {
    clock: Output<'static>,
    latch: Output<'static>,
    data: Output<'static>,
    tx: Transmitter,
}

impl Bus {
    pub fn init(i2s: I2S0<'static>, pins: &mut Pins, wiring: ShiftConfig) -> Self {
        // Keep GPIO in charge of the latch throughout the hardware probe.
        let mut bus = Self::new_disabled(pins, wiring);
        Self::configure(&i2s);
        bus.tx = Self::probe(i2s);
        bus
    }

    pub fn new_disabled(pins: &mut Pins, wiring: ShiftConfig) -> Self {
        let mut bus = Self {
            latch: pins.output(wiring.latch, Level::Low),
            clock: pins.output(wiring.clock, Level::Low),
            data: pins.output(wiring.data, Level::Low),
            tx: Transmitter::Disabled,
        };
        i2so::disable(&mut bus, wiring);
        bus
    }

    fn configure(i2s: &I2S0<'_>) {
        let sys = DPORT::regs();
        sys.perip_clk_en().modify(|_, w| w.i2s0_clk_en().set_bit());
        sys.perip_rst_en().modify(|_, w| w.i2s0_rst().set_bit());
        sys.perip_rst_en().modify(|_, w| w.i2s0_rst().clear_bit());
        let tx = i2s.register_block();
        tx.int_ena().reset();
        // I²S0 can start in LCD mode (two clocks per WS).
        // Select serial mode explicitly before setting the 32-clock frame.
        tx.conf2()
            .modify(|_, w| w.lcd_en().clear_bit().camera_en().clear_bit());
        // 160 MHz / 10 / 2 = 8 MHz. Stereo, left first, MSB aligned.
        // SAFETY: divisors, slot width and FIFO threshold fit the hardware fields.
        unsafe {
            tx.clkm_conf()
                .write(|w| w.clk_en().set_bit().clkm_div_num().bits(CLOCK_DIV));
            tx.sample_rate_conf().write(|w| {
                w.tx_bck_div_num()
                    .bits(BCK_DIV)
                    .tx_bits_mod()
                    .bits(SLOT_BITS)
            });
            tx.fifo_conf().write(|w| {
                w.dscr_en()
                    .clear_bit()
                    .tx_fifo_mod_force_en()
                    .set_bit()
                    .tx_fifo_mod()
                    .bits(0)
                    .tx_data_num()
                    .bits(i2so::WATERMARK)
            });
        }
        tx.conf().write(|w| {
            w.tx_msb_right()
                .set_bit()
                .tx_right_first()
                .clear_bit()
                .tx_msb_shift()
                .clear_bit()
        });
        // Stereo, no PCM conversion. Keep clocking the last word on empty.
        tx.conf_chan().reset();
        tx.conf1()
            .write(|w| w.tx_pcm_bypass().set_bit().tx_stop_en().clear_bit());
    }

    fn probe(i2s: I2S0<'static>) -> Transmitter {
        let tx = i2s.register_block();
        // The packaged-image emulator has blank eFuses and no I²S block.
        // A missing peripheral on a physical chip must fail verification.
        let clock = tx.clkm_conf().read();
        if clock.bits() == 0 {
            return if Efuse::read_base_mac_address() == [0; 6] {
                Transmitter::Emulated
            } else {
                Transmitter::Disabled
            };
        }

        // A draining FIFO alone cannot prove which bits reach the latch.
        let rate = tx.sample_rate_conf().read();
        let clock_ok =
            clock.clkm_div_num().bits() == CLOCK_DIV && rate.tx_bck_div_num().bits() == BCK_DIV;
        let format = tx.conf().read();
        let mode = tx.conf1().read();
        let stereo_msb_first = rate.tx_bits_mod().bits() == SLOT_BITS
            && !tx.conf2().read().lcd_en().bit()
            && !format.tx_slave_mod().bit()
            && !format.tx_mono().bit()
            && !format.tx_short_sync().bit()
            && !format.tx_right_first().bit()
            && !format.tx_msb_shift().bit()
            && format.tx_msb_right().bit()
            && tx.conf_chan().read().tx_chan_mod().bits() == 0
            && mode.tx_pcm_bypass().bit()
            && !mode.tx_stop_en().bit();
        let fifo = tx.fifo_conf().read();
        let fifo_ok = fifo.tx_fifo_mod_force_en().bit()
            && fifo.tx_fifo_mod().bits() == 0
            && fifo.tx_data_num().bits() == i2so::WATERMARK
            && !fifo.dscr_en().bit();
        if !clock_ok || !stereo_msb_first || !fifo_ok || !Self::probe_fifo() {
            return Transmitter::Disabled;
        }
        Transmitter::I2s {
            _peripheral: i2s,
            running: false,
        }
    }

    // The FIFO must drain both at startup and after an idle interval.
    fn probe_fifo() -> bool {
        Self::reset();
        Self::start();
        let first = Self::drains_prime();
        Self::fill();
        let resumed = Self::drains_prime();
        Self::reset();
        first && resumed
    }

    fn drains_prime() -> bool {
        let started = Self::fifo_busy();
        clock::delay_us(PRIME_US + 16);
        started && Self::drained()
    }

    #[inline(always)]
    fn fifo_busy() -> bool {
        !I2S0::regs().int_raw().read().tx_put_data().bit()
    }

    fn drained() -> bool {
        let flags = I2S0::regs().int_raw().read();
        flags.tx_put_data().bit() && flags.tx_rempty().bit() && Self::tx_healthy()
    }

    // At runtime the timer lock keeps this reset and the GPIO handoff atomic.
    fn reset() {
        let tx = I2S0::regs();
        tx.conf().modify(|_, w| {
            w.tx_start()
                .clear_bit()
                .tx_reset()
                .set_bit()
                .tx_fifo_reset()
                .set_bit()
        });
        clock::delay_us(2);
        tx.conf()
            .modify(|_, w| w.tx_reset().clear_bit().tx_fifo_reset().clear_bit());
        clock::delay_us(1);
    }

    #[inline(always)]
    fn push(image: u8, frames: u8) {
        for _ in 0..frames {
            // SAFETY: I2S_FIFO_WR_REG is the aligned word at offset zero,
            // reserved in the PAC. Boot has exclusive access, then the timer
            // lock serializes writes. DMA is off and each batch fits the FIFO.
            unsafe {
                I2S0::PTR
                    .cast::<u32>()
                    .cast_mut()
                    .write_volatile(u32::from(image));
            }
        }
    }

    fn fill() {
        // Zero keeps STEP low even during a partial frame at handoff.
        Self::push(0, PRIME_FRAMES);
        // Clear completion flags after writing. Keep any new error latched.
        I2S0::regs().int_clr().write(|w| {
            w.put_data()
                .clear_bit_by_one()
                .tx_rempty()
                .clear_bit_by_one()
        });
    }

    fn start() {
        I2S0::regs()
            .int_clr()
            .write(|w| w.tx_wfull().clear_bit_by_one().tx_hung().clear_bit_by_one());
        Self::fill();
        I2S0::regs().conf().modify(|_, w| w.tx_start().set_bit());
    }

    #[inline(always)]
    fn tx_healthy() -> bool {
        let tx = I2S0::regs();
        let flags = tx.int_raw().read();
        tx.conf().read().tx_start().bit() && !flags.tx_hung().bit() && !flags.tx_wfull().bit()
    }

    #[esp_hal::ram]
    fn shift(&mut self, image: u8) {
        self.latch.set_low();
        for bit in (0..8).rev() {
            self.data.set_level(Level::from(image & (1 << bit) != 0));
            self.clock.set_high();
            self.clock.set_low();
        }
        self.latch.set_high();
    }
}

impl i2so::Bus for Bus {
    fn prime(&mut self) -> Option<u32> {
        let running = match &mut self.tx {
            Transmitter::Disabled => return None,
            Transmitter::Emulated => return Some(HANDOFF_US),
            Transmitter::I2s { running, .. } => running,
        };
        OutputSignal::I2S0O_DATA_23.connect_to(&self.data);
        OutputSignal::I2S0O_BCK.connect_to(&self.clock);
        Self::start();
        *running = true;
        Self::fifo_busy().then_some(HANDOFF_US)
    }

    fn enable(&mut self) -> bool {
        // Route WS last, after a complete inactive frame has reached the
        // shift register. TX stays on across every step and idle hold.
        match self.tx {
            Transmitter::I2s { running: true, .. } if Self::drained() => {
                OutputSignal::I2S0O_WS.connect_to(&self.latch);
            }
            Transmitter::Emulated => self.shift(0),
            _ => return false,
        }
        true
    }

    #[esp_hal::ram]
    fn disable(&mut self, image: u8) {
        if let Transmitter::I2s { running, .. } = &mut self.tx
            && *running
        {
            self.latch.set_low();
            OutputSignal::GPIO.connect_to(&self.latch);
            self.clock.set_low();
            OutputSignal::GPIO.connect_to(&self.clock);
            OutputSignal::GPIO.connect_to(&self.data);
            *running = false;
            self.shift(image);
            Self::reset();
        } else {
            self.shift(image);
        }
    }

    #[inline(always)]
    fn write(&mut self, image: u8, frames: u8) {
        match self.tx {
            Transmitter::I2s { running: true, .. } => Self::push(image, frames),
            Transmitter::Emulated => self.shift(image),
            _ => {}
        }
    }

    #[inline(always)]
    fn finish(&mut self) -> bool {
        match self.tx {
            Transmitter::I2s { running: true, .. } => {
                I2S0::regs()
                    .int_clr()
                    .write(|w| w.put_data().clear_bit_by_one());
                // A stale completion must never count a step we just queued.
                self.busy()
            }
            Transmitter::Emulated => true, // GPIO writes finish synchronously.
            _ => false,
        }
    }

    #[inline(always)]
    fn busy(&self) -> bool {
        matches!(self.tx, Transmitter::I2s { running: true, .. }) && Self::fifo_busy()
    }

    #[inline(always)]
    fn healthy(&self) -> bool {
        match self.tx {
            Transmitter::Disabled => false,
            Transmitter::Emulated => true,
            Transmitter::I2s { running, .. } => !running || Self::tx_healthy(),
        }
    }
}
