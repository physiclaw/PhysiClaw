//! Check the CLI used by the Python host and firmware packager.
use paw::storage;
use std::{
    io::Write,
    process::{Command, Output, Stdio},
};

const MKS_PATH: &str = "../config/mks-dlc32.yaml";
const PCW_PATH: &str = "../config/pcw-mc-01.yaml";

fn simulator(args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_simulator"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

fn assert_error(args: &[&str], input: &[u8], message: &str) {
    let output = simulator(args, input);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(message),
        "{output:?}"
    );
}

#[test]
fn rejects_invalid_arguments_and_profiles_before_starting_serial() {
    for args in [
        &[][..],
        &["--check-image"],
        &[MKS_PATH, "--typo"],
        &[PCW_PATH, "--check-image", "extra"],
    ] {
        assert_error(args, b"", "usage: simulator");
    }
    assert_error(&["Cargo.toml"], b"", "invalid configuration");
    assert_error(&["Cargo.toml/missing"], b"", "cannot read");
}

#[test]
fn processes_commands_before_end_of_input() {
    let output = simulator(&[PCW_PATH], b"$I\n$/board\n");
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let version = env!("CARGO_PKG_VERSION");
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        format!(
            "Grbl 1.1 [Paw]\r\n\
                 [VER:Paw {version}:]\r\nok\r\n\
                 $/board=PCW-MC-01 v1.0\r\nok\r\n"
        )
    );
}

#[test]
fn end_of_input_preserves_a_pending_dwell_reply() {
    for profile in [MKS_PATH, PCW_PATH] {
        let output = simulator(&[profile], b"G0X0.125\nG4P0.002\n");
        assert!(output.status.success(), "{output:?}");
        assert!(output.stdout.ends_with(b"\r\nok\r\nok\r\n"), "{output:?}");
    }
}

#[test]
fn reset_discards_buffered_commands_across_a_line_buffer_boundary() {
    let banner = "Grbl 1.1 [Paw]\r\n";
    for profile in [MKS_PATH, PCW_PATH] {
        for boundary in [128, 8192] {
            let mut input = b"M3S500\n".to_vec();
            input.resize(boundary - 1, b' ');
            input.push(paw::SOFT_RESET);
            // Even a whole queued line must not push an old unlock past reset.
            input.extend_from_slice(&[b' '; 127]);
            input.extend_from_slice(b"\n$X\nM3S1000\n?");
            let output = simulator(&[profile], &input);
            assert!(output.status.success(), "{output:?}");
            assert_eq!(
                String::from_utf8(output.stdout).unwrap(),
                format!("{banner}ok\r\n{banner}")
            );
        }
    }
}

#[test]
fn a_stop_discards_prequeued_unlock_and_coil_commands_before_replying() {
    for profile in [MKS_PATH, PCW_PATH] {
        for (abort, reply) in [
            ("!", "ALARM:3"),
            ("G2\n", "error:20"),
            ("G4P5\nM5\n", "ALARM:3"),
        ] {
            for padding in [0, 127, 8192] {
                let input = format!("M3S750\n{abort}{}\n$X\nM3S750\n?", " ".repeat(padding));
                let output = simulator(&[profile], input.as_bytes());
                assert!(output.status.success(), "{output:?}");
                assert_eq!(
                    output.stdout,
                    format!("Grbl 1.1 [Paw]\r\nok\r\n{reply}\r\n").as_bytes()
                );
            }
        }
    }
}

#[test]
fn verifies_only_complete_matching_littlefs_images() {
    let mut fs = littlefs_rust::ImageBuilder::new(littlefs_rust::Config {
        block_size: 4096,
        block_count: storage::SIZE / 4096,
    })
    .unwrap();
    fs.add_ctz_file("/config.yaml", &std::fs::read(MKS_PATH).unwrap())
        .unwrap();
    let mut image = fs.build().unwrap();
    let args = [MKS_PATH, "--check-image"];
    let output = simulator(&args, &image);
    assert!(output.status.success(), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    assert_eq!(output.stdout, b"MKS-DLC32 V2.1 /config.yaml verified\n");
    assert_error(&[PCW_PATH, "--check-image"], &image, "does not match");
    assert_error(&args, &image[..storage::SIZE - 1], "byte LittleFS image");
    image.push(0);
    assert_error(&args, &image, "byte LittleFS image");
    image.fill(0);
    assert_error(
        &args,
        &image[..storage::SIZE],
        "cannot read LittleFS /config.yaml",
    );
}
