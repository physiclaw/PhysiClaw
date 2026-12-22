//! Boot from the installed profile and run the single-core control loop.
//! Hardware owns the host UART, driver UART and PWM handle. StepTimer owns
//! the pulse queue, motor outputs, interlock and solenoid cutoff.
#![no_std]
#![no_main]
#![deny(clippy::undocumented_unsafe_blocks, clippy::unwrap_used)]
#![feature(asm_experimental_arch)]

use embedded_storage::ReadStorage;
use esp_hal::{
    clock::CpuClock,
    efuse::Efuse,
    ledc::{LSGlobalClkSource, Ledc, timer},
    peripherals::TIMG0,
    rtc_cntl::SocResetReason,
    time::{Duration, Rate},
    timer::timg::{MwdtStage, TimerGroup, Wdt},
    uart::{Config as UartConfig, Uart},
};
use esp_storage::FlashStorage;
use hardware::Hardware;
use interlock::Interlock;
use motors::Motors;
use outputs::{Actuators, Pwm};
use paw::{Controller, Device, STARTUP_PINS, config::Config, storage};
use pins::Pins;

mod clock;
mod hardware;
mod i2s_static;
mod interlock;
mod motors;
mod outputs;
mod pins;
mod rmt;
mod step_timer;

esp_bootloader_esp_idf::esp_app_desc!();

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    esp_hal::system::software_reset()
}

#[esp_hal::main]
fn main() -> ! {
    enable_fpu();
    // Reconfiguring the PLL can stall older ESP32s before UART startup.
    // Keep the boot clock unless the chip is rev 3 and rated for 240 MHz.
    let mut config = esp_hal::Config::default();
    if Efuse::major_chip_version() >= 3 && Efuse::max_cpu_frequency() == Rate::from_mhz(240) {
        config = config.with_cpu_clock(CpuClock::_240MHz);
    }
    let p = esp_hal::init(config);
    // Hold protected outputs low while reading the installed profile.
    let mut pins = Pins::new([
        p.GPIO13.into(),
        p.GPIO14.into(),
        p.GPIO16.into(),
        p.GPIO17.into(),
        p.GPIO18.into(),
        p.GPIO19.into(),
        p.GPIO21.into(),
        p.GPIO22.into(),
        p.GPIO23.into(),
        p.GPIO25.into(),
        p.GPIO26.into(),
        p.GPIO27.into(),
        p.GPIO32.into(),
        p.GPIO33.into(),
    ]);

    esp_alloc::heap_allocator!(size: 48 * 1024);
    let settings = load_profile(FlashStorage::new(p.FLASH), &mut pins);
    let profile = settings.as_ref();

    // Verify the motor drivers with ARM low. UART0 stays available on failure.
    let interlock = profile.and_then(|cfg| {
        cfg.interlock
            .map(|io| Interlock::new(&mut pins, io, cfg.pwm_latch_us()))
    });
    let gate_low = interlock.as_ref().is_none_or(|gate| !gate.high());
    let (motors, drivers) = Motors::init(profile, &mut pins, p.RMT, p.UART1, p.I2S0, gate_low);
    let drivers_ok = gate_low && motors.ready_to_rearm();

    let mut watchdog = TimerGroup::new(p.TIMG0).wdt;
    watchdog.set_timeout(MwdtStage::Stage0, Duration::from_millis(250));
    watchdog.enable();

    let host_uart = UartConfig::default().with_baudrate(115_200);
    let host = Uart::new(p.UART0, host_uart)
        .expect("UART0 supports 115200 baud")
        .with_rx(p.GPIO3)
        .with_tx(p.GPIO1);

    // The PWM channel borrows its timer for the lifetime of the control loop.
    let mut ledc = Ledc::new(p.LEDC);
    ledc.set_global_slow_clock(LSGlobalClkSource::APBClk);
    let mut timer = ledc.timer(timer::Number::Timer0);
    let pwm = Pwm::new(&ledc, &mut timer, profile, &mut pins);

    let mut device = Hardware::new(host, pwm, drivers);
    let stepper = step_timer::install(Actuators::new(motors, interlock));
    let cold_boot = esp_hal::system::reset_reason() == Some(SocResetReason::ChipPowerOn);
    // Bytes buffered across reset do not belong to the new session. Keep
    // outputs off until UART0 is quiet, before sending the startup banner.
    let input_ready = device.discard_input();
    let ready = drivers_ok && cold_boot && input_ready;
    let controller = Controller::with_stepper(profile, ready, device, stepper);
    run(controller, watchdog)
}

fn load_profile(mut flash: FlashStorage<'_>, pins: &mut Pins) -> Option<Config> {
    match storage::load(STARTUP_PINS, |offset, buf| flash.read(offset, buf).is_ok()) {
        Ok(profile) => Some(profile),
        Err(storage::LoadError::DisableOnly(_, wiring)) => {
            // The wiring is valid. Clear any motor enable left latched across reset.
            i2s_static::Bus::new_disabled(pins, wiring);
            None
        }
        Err(_) => None,
    }
}

fn run(
    mut controller: Controller<Hardware<'_>, step_timer::Interrupt>,
    mut watchdog: Wdt<TIMG0<'_>>,
) -> ! {
    // Refill the pulse queue before processing at most one serial byte.
    let mut last_feed_us = step_timer::now();
    loop {
        let mut now_us = step_timer::now();
        // Process any due driver fault before refilling or accepting a strike.
        if now_us.wrapping_sub(last_feed_us) >= 10_000 {
            controller.device_mut().poll_drivers();
            watchdog.feed();
            now_us = step_timer::now();
            last_feed_us = now_us;
        }
        controller.tick(now_us);
        match controller.device_mut().read_byte() {
            Ok(Some(byte)) => controller.receive(byte, step_timer::now()),
            Ok(None) => {}
            Err(_) => controller.link_fault(),
        }
    }
}

#[inline(always)]
fn enable_fpu() {
    // The shared bootloader enters the app with CPENABLE = 0.
    // This bare-metal task has no OS to enable the FPU on first use.
    // SAFETY: Core 0 is the sole running application core. Enable its
    // floating-point coprocessor before starting any interrupt or FP work.
    unsafe {
        core::arch::asm!(
            "wsr.cpenable {enable}",
            "rsync",
            "wur.fcr {zero}",
            "wur.fsr {zero}",
            enable = in(reg) 1u32,
            zero = in(reg) 0u32,
            options(nostack),
        );
    }
}
