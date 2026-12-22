//! CPU cycles for hardware timing and a wrapping microsecond clock for motion.

#[cfg(target_arch = "xtensa")]
#[inline(always)]
pub fn cycles_for_us(us: u32) -> u32 {
    us * esp_hal::clock::Clocks::get().cpu_clock.as_mhz()
}

/// Short hardware delays must not depend on interrupts or the shared LACT clock.
#[cfg(target_arch = "xtensa")]
#[inline(always)]
pub fn delay_us(us: u32) {
    esp_hal::xtensa_lx::timer::delay(cycles_for_us(us));
}

/// esp-hal 1.0.0 reads a 64-bit LACT counter at 16 MHz and divides by 16.
/// Only the low 60 bits are supplied. Accumulate the difference modulo that
/// period, sampling once per watchdog loop, to preserve elapsed time at wrap.
pub fn extend_us(previous: u64, sample: u64) -> u64 {
    const MASK: u64 = (1_u64 << 60) - 1;
    previous.wrapping_add(sample.wrapping_sub(previous) & MASK)
}
