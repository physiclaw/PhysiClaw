//! Decode the byte stream into real-time events and complete commands.
//! Real-time controls take effect without waiting for a line ending.
mod parser;

pub(crate) use parser::parse;

/// Serial error codes shared by parsing and execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ErrorCode {
    ExpectedCommandLetter = 1,
    BadNumberFormat = 2,
    InvalidStatement = 3,
    NegativeValue = 4,
    IdleRequired = 8,
    Locked = 9,
    Overflow = 11,
    UnsupportedCommand = 20,
    ModalGroupViolation = 21,
    UndefinedFeedRate = 22,
    NonIntegerCommand = 23,
    AxisCommandConflict = 24,
    WordRepeated = 25,
    NoAxisWords = 26,
    ValueWordMissing = 28,
    InvalidTarget = 33,
    UnusedWords = 36,
    MaxValueExceeded = 38,
    PParamMaxExceeded = 39,
    ConfigurationInvalid = 152,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Query {
    Identity,
    BoardLabel,
    IdleDelay,
    GatePin,
    Pins,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MotionMode {
    #[default]
    Rapid,
    Linear,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DistanceMode {
    #[default]
    Absolute,
    Relative,
}

/// Fixed-point coordinates in units of 10⁻⁸ mm. An omitted axis stays put.
pub(crate) type AxisWords = [Option<i64>; 2];

/// Values supplied on one line. The controller resolves omitted modes
/// and feed against the last successfully accepted line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MoveWords {
    pub xy: AxisWords,
    pub distance: Option<DistanceMode>,
    pub mode: Option<MotionMode>,
    pub feed_mm_min: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Command {
    Read(Query),
    DisableMotors,
    Unlock,
    // Empty lines and accepted setup commands with no state change.
    NoOp,
    ReportWork(bool),
    SetModes {
        distance: Option<DistanceMode>,
        feed_mm_min: Option<f32>,
    },
    Origin(AxisWords),
    Move(MoveWords),
    Dwell(u64), // microseconds
    // M3 S0 still selects clockwise spindle mode. M5 clears it.
    Pwm(Option<u16>),
}

pub(crate) const LINE_LEN: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Event<'a> {
    Status,
    Reset,
    UnsupportedRealtime { stop: bool },
    Line(Result<&'a [u8], ErrorCode>),
}

// A control sent on its own may also be followed by a terminal's Enter key.
#[derive(PartialEq, Eq)]
enum Skip {
    None,
    LineFeed,
    LineEnding,
}

pub(crate) struct Decoder {
    bytes: [u8; LINE_LEN],
    len: usize,
    error: Option<ErrorCode>,
    skip: Skip,
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            bytes: [0; LINE_LEN],
            len: 0,
            error: None,
            skip: Skip::None,
        }
    }

    /// The byte that was lost may have been inside a word. Neither half of
    /// the damaged command, including a suffix that looks like $X, is valid.
    pub fn discard_line(&mut self) {
        self.len = 0;
        self.skip = Skip::None;
        self.error = Some(ErrorCode::ExpectedCommandLetter);
    }

    pub fn has_partial(&self) -> bool {
        self.len != 0 || self.error.is_some()
    }

    pub fn discard_partial(&mut self) {
        if self.has_partial() {
            self.discard_line();
        }
    }

    pub fn push(&mut self, byte: u8) -> Option<Event<'_>> {
        match byte {
            b'?' => return Some(Event::Status),
            crate::SOFT_RESET => {
                *self = Self::new();
                return Some(Event::Reset);
            }
            b'!' | b'~' | 0x84..=0x8a | 0x90..=0x9e | 0xa0 | 0xa1 => {
                if self.has_partial() {
                    // Removing a byte could turn a rejected line into a move or unlock.
                    self.error.get_or_insert(ErrorCode::UnsupportedCommand);
                } else {
                    self.skip = Skip::LineEnding;
                }
                // Feed hold, safety door, jog cancel and spindle stop.
                let stop = matches!(byte, b'!' | 0x84 | 0x85 | 0x9e);
                return Some(Event::UnsupportedRealtime { stop });
            }
            b'\n' if self.skip != Skip::None => self.skip = Skip::None,
            b'\r' if self.skip == Skip::LineEnding => self.skip = Skip::LineFeed,
            b'\n' | b'\r' => {
                self.skip = if byte == b'\r' {
                    Skip::LineFeed
                } else {
                    Skip::None
                };
                let line = &self.bytes[..self.len];
                self.len = 0;
                return Some(Event::Line(self.error.take().map_or(Ok(line), Err)));
            }
            _ => {
                self.skip = Skip::None;
                if self.error.is_some() {
                    // Keep the first failure until the line ends.
                    return None;
                } else if self.len == LINE_LEN {
                    self.error = Some(ErrorCode::Overflow);
                } else if byte.is_ascii_graphic() || matches!(byte, b' ' | b'\t') {
                    self.bytes[self.len] = byte.to_ascii_uppercase();
                    self.len += 1;
                } else {
                    self.error = Some(ErrorCode::ExpectedCommandLetter);
                }
            }
        }
        None
    }
}

#[cfg(test)]
#[path = "../tests/unit/command.rs"]
mod tests;
