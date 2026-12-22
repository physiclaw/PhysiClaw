//! Transfer validated GPIOs to their peripheral once, without unsafe pin stealing.
use esp_hal::gpio::{AnyPin, Level, Output, OutputConfig, Pin};
use paw::STARTUP_PINS;

pub struct Pins([Option<AnyPin<'static>>; 14]);

impl Pins {
    pub fn new(mut pins: [AnyPin<'static>; 14]) -> Self {
        // The output latch stays low when the short-lived GPIO handle is
        // released. Keep it there until the owning peripheral takes the pin.
        for pin in &mut pins {
            if STARTUP_PINS.holds_low(pin.number()) {
                let _low = Output::new(pin.reborrow(), Level::Low, OutputConfig::default());
            }
        }
        Self(pins.map(Some))
    }

    pub fn take(&mut self, number: u8) -> AnyPin<'static> {
        self.0
            .iter_mut()
            .find(|pin| pin.as_ref().is_some_and(|p| p.number() == number))
            .and_then(Option::take)
            .expect("invalid or duplicate GPIO after config validation")
    }

    pub fn output(&mut self, number: u8, initial: Level) -> Output<'static> {
        Output::new(self.take(number), initial, OutputConfig::default())
    }
}
