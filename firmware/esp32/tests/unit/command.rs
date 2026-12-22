extern crate std;

use super::*;

fn parse(line: &[u8]) -> Result<Command, ErrorCode> {
    super::parse(line, false)
}

#[test]
fn distinguish_unknown_commands_from_malformed_words() {
    use ErrorCode::{BadNumberFormat, ExpectedCommandLetter, InvalidStatement, UnsupportedCommand};

    for line in [
        "$",
        "$$",
        "$G",
        "$H",
        "$J=G91 X1 F60",
        "$10=2",
        "$13=1",
        "$/STEPPING/IDLE_MS=500",
        "[ESP200]",
    ] {
        assert_eq!(parse(line.as_bytes()), Err(InvalidStatement), "{line}");
    }
    for line in [
        "G2X1Y2", "G28", "G38.2", "G54", "G91G2X1", "Z1", "M4", "M6", "M30", "T1", "#<A> = 1",
        "X1#1=2",
    ] {
        assert_eq!(parse(line.as_bytes()), Err(UnsupportedCommand), "{line}");
    }
    assert_eq!(parse(b"123"), Err(ExpectedCommandLetter));
    assert_eq!(parse(b"G0X1@2"), Err(ExpectedCommandLetter));
    assert_eq!(parse(b"G0X1Y2G"), Err(BadNumberFormat));
    assert_eq!(parse(b"X"), Err(BadNumberFormat));
}

#[test]
fn dwell_truncates_only_submillisecond_digits() {
    for (line, ms) in [
        ("G4 P0.08", 80),
        ("G4 P0.15", 150),
        ("G4 P0.150", 150),
        ("G4 P0.001000", 1),
        ("G4 P1.2", 1200),
        ("G4 P0.015625", 15),
        ("G4 P.2", 200),
        ("G4 P2147483.6479", i32::MAX as u64),
    ] {
        assert_eq!(parse(line.as_bytes()), Ok(Command::Dwell(ms * 1000)));
    }
    assert_eq!(parse(b"G4 P2147483.648"), Err(ErrorCode::PParamMaxExceeded));
    assert_eq!(parse(b"G4 P-0.00001"), Err(ErrorCode::NegativeValue));
    for ms in 0..1000 {
        let line = std::format!("G4 P0.{ms:03}000");
        assert_eq!(
            parse(line.as_bytes()),
            Ok(Command::Dwell(ms * 1000)),
            "{line}"
        );
    }
}

#[test]
fn leading_padding_does_not_consume_numeric_precision() {
    for (padded, plain) in [
        ("X0000000002", "X2"),
        ("X0.00000001", "X.00000001"),
        ("Y-0.45871559", "Y-.45871559"),
        ("Y-00000002.875", "Y-2.875"),
        ("G1X1F0000000600", "G1X1F600"),
        ("G4P00000000.15", "G4P0.15"),
        ("M3S0000000750", "M3S750"),
        ("G92X1Z000000000.0", "G92X1Z0"),
    ] {
        let expected = parse(plain.as_bytes()).unwrap();
        assert_eq!(parse(padded.as_bytes()), Ok(expected), "{padded}");
    }
}

#[test]
fn a_bad_byte_or_overflow_rejects_the_whole_line_with_the_first_error() {
    let mut decoder = Decoder::new();
    assert_eq!(decoder.push(0xff), None);
    for _ in 0..=LINE_LEN {
        assert_eq!(decoder.push(b' '), None);
    }
    assert_eq!(
        decoder.push(b'\n'),
        Some(Event::Line(Err(ErrorCode::ExpectedCommandLetter)))
    );
    for byte in b"M3S1000".iter().copied().chain([b' '; LINE_LEN]) {
        assert_eq!(decoder.push(byte), None);
    }
    assert_eq!(
        decoder.push(b'\n'),
        Some(Event::Line(Err(ErrorCode::Overflow)))
    );
}

#[test]
fn the_decoder_recovers_at_a_line_boundary_after_rejecting_bad_input() {
    let mut decoder = Decoder::new();
    let valid = b"M3S500";
    for &b in valid {
        assert_eq!(decoder.push(b), None);
    }
    for _ in valid.len()..LINE_LEN {
        assert_eq!(decoder.push(b' '), None);
    }
    let Some(Event::Line(Ok(line))) = decoder.push(b'\r') else {
        panic!("expected a complete line");
    };
    assert_eq!(parse(line), Ok(Command::Pwm(Some(500))));
    assert_eq!(decoder.push(b'\n'), None);

    for byte in [0, b'\x7f', 0x80, 0xff] {
        for &b in valid {
            assert_eq!(decoder.push(b), None);
        }
        assert_eq!(decoder.push(byte), None);
        assert_eq!(decoder.push(b'?'), Some(Event::Status));
        assert_eq!(
            decoder.push(b'\n'),
            Some(Event::Line(Err(ErrorCode::ExpectedCommandLetter)))
        );
        assert_eq!(decoder.push(b'M'), None);
        assert_eq!(decoder.push(b'5'), None);
        assert_eq!(decoder.push(b'\r'), Some(Event::Line(Ok(b"M5"))));
        assert_eq!(decoder.push(b'\n'), None);
    }
}

#[test]
fn realtime_controls_do_not_create_extra_acks() {
    let mut decoder = Decoder::new();
    let mut expected = [
        Event::Status,
        Event::Line(Ok(b"M5")),
        Event::Reset,
        Event::Line(Ok(b"$I")),
    ]
    .into_iter();
    for &byte in b"M?5\r\nM3S1\x18$I\n" {
        if let Some(event) = decoder.push(byte) {
            assert_eq!(Some(event), expected.next());
        }
    }
    assert_eq!(expected.next(), None);
}
