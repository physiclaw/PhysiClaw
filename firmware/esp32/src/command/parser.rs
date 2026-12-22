//! Parse one complete ASCII line. Check word syntax and ranges here.
//! The controller resolves modal values only after the whole line is valid.
use super::{AxisWords, Command, DistanceMode, ErrorCode, MotionMode, MoveWords, Query};

pub(crate) fn parse(line: &[u8], locked: bool) -> Result<Command, ErrorCode> {
    use Command::{NoOp, Read, ReportWork};

    let line = line.trim_ascii();
    Ok(match line {
        b"$I" => Read(Query::Identity),
        b"$/BOARD" => Read(Query::BoardLabel),
        b"$/STEPPING/IDLE_MS" => Read(Query::IdleDelay),
        b"$/INTERLOCK/ARM_PIN" => Read(Query::GatePin),
        b"$GD" => Read(Query::Pins),
        b"$MD" | b"$MOTOR/DISABLE" => Command::DisableMotors,
        b"$X" => Command::Unlock,
        b"$10=0" => ReportWork(true),
        b"$10=1" => ReportWork(false),
        b"" | b"$13=0" => NoOp,
        // Unknown system commands are not G-code words with missing numbers.
        [b'$' | b'[', ..] => return Err(ErrorCode::InvalidStatement),
        // An alarm blocks even malformed G-code. Always allow coil release.
        _ if locked && line != b"M5" => return Err(ErrorCode::Locked),
        _ => return parse_gcode(line),
    })
}

fn parse_gcode(line: &[u8]) -> Result<Command, ErrorCode> {
    use Command::{Dwell, NoOp, Origin, Pwm};

    let mut words = Words {
        remaining: line,
        groups: 0,
    };
    // Coordinate-only lines inherit G0 or G1. A lone F changes the feed.
    if matches!(line.first(), Some(b'X' | b'Y' | b'F')) {
        return words.movement(None, None);
    }
    let (kind, code) = words.next()?;
    let command = match (kind, code) {
        (b'G', b"21") => NoOp,
        (b'G', b"94") => words.movement(None, None)?,
        (b'G', b"92") => {
            let (xy, _) = words.axes(false)?;
            Origin(xy)
        }
        (b'G', b"4") => Dwell(words.required(b'P')?.dwell_us()?),
        (b'M', b"3") => Pwm(Some(words.required(b'S')?.duty()?)),
        (b'M', b"5") => Pwm(None),
        (b'G', b"90" | b"91") => {
            let distance = if code == b"90" {
                DistanceMode::Absolute
            } else {
                DistanceMode::Relative
            };
            // Accept both G91 X1 and G91 G1 X1.
            let mode = if words.remaining.starts_with(b"G") {
                let (_, motion_code) = words.next()?;
                Some(MotionMode::parse(motion_code)?)
            } else {
                None
            };
            words.movement(Some(distance), mode)?
        }
        (b'G', code) => words.movement(None, Some(MotionMode::parse(code)?))?,
        _ => return Err(ErrorCode::UnsupportedCommand),
    };
    if !words.remaining.is_empty() {
        let (extra, _) = words.next()?;
        return Err(match (command, extra) {
            (Dwell(_), b'P') | (Pwm(Some(_)), b'S') => ErrorCode::WordRepeated,
            _ => unexpected_word(extra),
        });
    }
    Ok(command)
}

fn unexpected_word(letter: u8) -> ErrorCode {
    match letter {
        b'I' | b'J' | b'K' | b'P' | b'R' => ErrorCode::UnusedWords,
        _ => ErrorCode::UnsupportedCommand,
    }
}

impl MotionMode {
    fn parse(code: &[u8]) -> Result<Self, ErrorCode> {
        match code {
            b"0" | b"00" => Ok(Self::Rapid),
            b"1" | b"01" => Ok(Self::Linear),
            _ => Err(ErrorCode::UnsupportedCommand),
        }
    }
}

/// Cursor over the unconsumed words of one ASCII line.
struct Words<'a> {
    remaining: &'a [u8],
    groups: u8,
}

impl<'a> Words<'a> {
    fn movement(
        &mut self,
        distance: Option<DistanceMode>,
        mode: Option<MotionMode>,
    ) -> Result<Command, ErrorCode> {
        let (xy, feed_mm_min) = self.axes(true)?;
        // G91 F0 sets the distance and feed modes. Only a motion block
        // requires a positive linear feed, including an explicit G1.
        if xy == [None; 2] && mode.is_none() {
            return Ok(Command::SetModes {
                distance,
                feed_mm_min,
            });
        }
        Ok(Command::Move(MoveWords {
            xy,
            distance,
            mode,
            feed_mm_min,
        }))
    }

    // G92 accepts the same axes as a move, but no F word. Z0 is accepted
    // for compatibility with the host's three-coordinate setup commands.
    fn axes(&mut self, allow_feed: bool) -> Result<(AxisWords, Option<f32>), ErrorCode> {
        let mut xy = [None; 2];
        let mut z = None;
        let mut feed = None;
        while !self.remaining.is_empty() {
            let (letter, value) = self.next()?;
            let slot = match letter {
                b'X' => &mut xy[0],
                b'Y' => &mut xy[1],
                b'Z' => &mut z,
                b'F' => {
                    if feed.is_some() {
                        return Err(ErrorCode::WordRepeated);
                    }
                    feed = Some(Decimal::new(letter, value)?.feed()?);
                    continue;
                }
                _ => return Err(unexpected_word(letter)),
            };
            if slot.is_some() {
                return Err(ErrorCode::WordRepeated);
            }
            *slot = Some(Decimal::new(letter, value)?.coordinate()?);
        }
        if !allow_feed && xy == [None; 2] && z.is_none() {
            return Err(ErrorCode::NoAxisWords);
        }
        if !allow_feed && feed.is_some() {
            return Err(ErrorCode::UnsupportedCommand);
        }
        Ok((xy, feed))
    }

    fn next(&mut self) -> Result<(u8, &'a [u8]), ErrorCode> {
        let (&letter, rest) = self
            .remaining
            .split_first()
            .ok_or(ErrorCode::BadNumberFormat)?;
        if letter == b'#' {
            return Err(ErrorCode::UnsupportedCommand);
        }
        if !letter.is_ascii_uppercase() {
            return Err(ErrorCode::ExpectedCommandLetter);
        }
        let mut n = usize::from(matches!(rest.first(), Some(b'+' | b'-')));
        let mut has_digit = false;
        let mut point = None;
        while n < rest.len() {
            match rest[n] {
                b'0'..=b'9' => has_digit = true,
                b'.' if point.is_none() => point = Some(n),
                b'.' => return Err(ErrorCode::BadNumberFormat),
                _ => break,
            }
            n += 1;
        }
        if !has_digit {
            return Err(ErrorCode::BadNumberFormat);
        }
        self.remaining = rest[n..].trim_ascii_start();
        let value = &rest[..n];
        if matches!(letter, b'G' | b'M') {
            self.check_command(letter, value, point)?;
        }
        Ok((letter, value))
    }

    // Only the groups understood by Paw participate in conflict checks.
    fn check_command(
        &mut self,
        letter: u8,
        code: &[u8],
        point: Option<usize>,
    ) -> Result<(), ErrorCode> {
        const MOTION: u8 = 1 << 0;
        const NON_MODAL: u8 = 1 << 1;
        const ORIGIN: u8 = 1 << 2;
        const DISTANCE: u8 = 1 << 3;
        const UNITS: u8 = 1 << 4;
        const FEED: u8 = 1 << 5;
        const SPINDLE: u8 = 1 << 6;
        let whole = &code[..point.unwrap_or(code.len())];
        let group = match (letter, whole) {
            (b'G', b"0" | b"00" | b"1" | b"01") => MOTION,
            (b'G', b"4") => NON_MODAL,
            (b'G', b"92") => NON_MODAL | ORIGIN,
            (b'G', b"90" | b"91") => DISTANCE,
            (b'G', b"21") => UNITS,
            (b'G', b"94") => FEED,
            (b'M', b"3" | b"5") => SPINDLE,
            _ => return Err(ErrorCode::UnsupportedCommand),
        };
        if let Some(dot) = point {
            // Never turn an unsupported spelling into an executable command.
            // G90.1, G91.1 and G92.1 are distinct operations.
            if group & (DISTANCE | ORIGIN) != 0 || code[dot + 1..].iter().all(|&b| b == b'0') {
                return Err(ErrorCode::UnsupportedCommand);
            }
            return Err(ErrorCode::NonIntegerCommand);
        }
        if self.groups & group & ORIGIN != 0 {
            return Err(ErrorCode::AxisCommandConflict);
        }
        if self.groups & group != 0 {
            return Err(ErrorCode::ModalGroupViolation);
        }
        self.groups |= group;
        if self.groups & MOTION != 0 && self.groups & ORIGIN != 0 {
            return Err(ErrorCode::AxisCommandConflict);
        }
        Ok(())
    }

    fn required(&mut self, expected: u8) -> Result<Decimal<'a>, ErrorCode> {
        let mut first = true;
        while !self.remaining.is_empty() {
            let (letter, value) = self.next()?;
            if letter == expected {
                // An intervening word is an unsupported combination, even
                // when the required P or S appears later in the block.
                if !first {
                    return Err(ErrorCode::UnsupportedCommand);
                }
                return Decimal::new(letter, value);
            }
            first = false;
        }
        Err(ErrorCode::ValueWordMissing)
    }
}

struct Decimal<'a> {
    sign: f32,
    whole: &'a [u8],
    fraction: &'a [u8],
}

impl<'a> Decimal<'a> {
    fn new(letter: u8, value: &'a [u8]) -> Result<Self, ErrorCode> {
        // next() has already checked the sign and decimal point.
        let (sign, digits) = match value {
            [b'-', digits @ ..] => (-1.0_f32, digits),
            [b'+', digits @ ..] => (1.0, digits),
            _ => (1.0, value),
        };
        let nonzero = digits.iter().any(|b| matches!(b, b'1'..=b'9'));
        if sign < 0.0 && matches!(letter, b'F' | b'P' | b'S') && nonzero {
            return Err(ErrorCode::NegativeValue);
        }
        if letter == b'Z' && nonzero {
            return Err(ErrorCode::UnsupportedCommand);
        }
        let mut parts = digits.split(|b| *b == b'.');
        let mut whole = parts.next().unwrap_or_default();
        let fraction = parts.next().unwrap_or_default();
        // Strip redundant padding before checking range and precision.
        // Keep the zero in 0.xxx for the usual decimal rounding.
        while whole.len() > 1 && whole[0] == b'0' {
            whole = &whole[1..];
        }
        Ok(Self {
            sign,
            whole,
            fraction,
        })
    }

    // Keep exactly the requested fractional digits, padding with zeroes or
    // truncating the excess. The integer part never consumes that precision.
    fn magnitude(&self, places: usize) -> Option<u64> {
        let fraction = self
            .fraction
            .iter()
            .copied()
            .chain(core::iter::repeat(b'0'));
        self.whole
            .iter()
            .copied()
            .chain(fraction.take(places))
            .try_fold(0_u64, |n, digit| {
                n.checked_mul(10)?.checked_add(u64::from(digit - b'0'))
            })
    }

    fn coordinate(self) -> Result<i64, ErrorCode> {
        // Eight whole and eight fractional digits leave room for adding
        // offsets and projecting both axes without overflowing i64.
        if self.whole.len() > 8 {
            return Err(ErrorCode::InvalidTarget);
        }
        let units = self
            .magnitude(crate::UNITS_PER_MM.ilog10() as usize)
            .ok_or(ErrorCode::InvalidTarget)? as i64;
        Ok(if self.sign < 0.0 { -units } else { units })
    }

    // Floating-point seconds can shorten a dwell by a millisecond.
    fn dwell_us(self) -> Result<u64, ErrorCode> {
        let ms = self
            .magnitude(3)
            .filter(|&ms| ms <= i32::MAX as u64)
            .ok_or(ErrorCode::PParamMaxExceeded)?;
        Ok(ms * 1000)
    }

    fn duty(self) -> Result<u16, ErrorCode> {
        if self.whole.len() > 8 {
            return Err(ErrorCode::MaxValueExceeded);
        }
        if self.fraction.iter().any(|&b| b != b'0') {
            return Err(ErrorCode::NonIntegerCommand);
        }
        self.magnitude(0)
            .filter(|&duty| duty <= 1000)
            .map(|duty| duty as u16)
            .ok_or(ErrorCode::MaxValueExceeded)
    }

    fn feed(self) -> Result<f32, ErrorCode> {
        let Self {
            sign,
            whole,
            fraction,
        } = self;
        let precision = (whole.len() + fraction.len()).min(8);
        let mantissa = whole
            .iter()
            .chain(fraction)
            .take(precision)
            .fold(0_u32, |n, b| n * 10 + u32::from(*b - b'0'));
        let decimals = precision.saturating_sub(whole.len());
        // Feed is stored in single precision by the planner.
        let mut result = sign * mantissa as f32;
        for _ in 0..decimals / 2 {
            result *= 0.01;
        }
        if !decimals.is_multiple_of(2) {
            result *= 0.1;
        }
        for _ in precision..whole.len() {
            result *= 10.0;
        }
        if !result.is_finite() {
            return Err(ErrorCode::MaxValueExceeded);
        }
        Ok(result)
    }
}
