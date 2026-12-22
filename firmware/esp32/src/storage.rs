//! Read-only view of the same `LittleFS` partition that physiclaw flash installs.
//! Mount once at boot. The motion loop never reads flash or allocates memory.
use crate::config::{self, Config, StartupPins};
use core::{cell::RefCell, fmt};
use littlefs_rust::{BlockDevice, Error, Filesystem, Result as FsResult};

pub const OFFSET: u32 = 0x003d_0000;
const BLOCK: usize = 4096;
pub const SIZE: usize = 128 * 1024;

struct Partition<R>(RefCell<R>);

impl<R: FnMut(u32, &mut [u8]) -> bool> BlockDevice for Partition<R> {
    fn config(&self) -> littlefs_rust::Config {
        littlefs_rust::Config {
            block_size: BLOCK,
            block_count: SIZE / BLOCK,
        }
    }

    fn read(&self, block: u32, offset: usize, bytes: &mut [u8]) -> FsResult<()> {
        if block as usize >= SIZE / BLOCK || offset > BLOCK || bytes.len() > BLOCK - offset {
            return Err(Error::OutOfBounds);
        }
        let relative = block as usize * BLOCK + offset;
        let addr = OFFSET + u32::try_from(relative).map_err(|_| Error::OutOfBounds)?;
        if self.0.borrow_mut()(addr, bytes) {
            Ok(())
        } else {
            Err(Error::Io)
        }
    }

    fn prog(&mut self, _: u32, _: usize, _: &[u8]) -> FsResult<()> {
        Err(Error::Unsupported)
    }

    fn erase(&mut self, _: u32) -> FsResult<()> {
        Err(Error::Unsupported)
    }
}

#[derive(Debug)]
pub enum LoadError {
    Filesystem(Error),
    Profile(config::Error),
    /// The only permitted operation on these pins is latching DISABLE.
    DisableOnly(config::Error, config::ShiftConfig),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Filesystem(error) => write!(f, "cannot read LittleFS /config.yaml: {error:?}"),
            Self::Profile(error) | Self::DisableOnly(error, _) => {
                write!(f, "invalid /config.yaml: {error}")
            }
        }
    }
}

impl core::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Profile(error) | Self::DisableOnly(error, _) => Some(error),
            Self::Filesystem(_) => None,
        }
    }
}

impl From<Error> for LoadError {
    fn from(error: Error) -> Self {
        Self::Filesystem(error)
    }
}

/// The callback receives an absolute flash offset. The simulator exercises
/// the identical mount, file-size bound, UTF-8 validation and YAML parser.
///
/// # Errors
/// Rejects corrupt images, unreadable files and invalid configurations.
pub fn load(
    startup: StartupPins<'_>,
    read: impl FnMut(u32, &mut [u8]) -> bool,
) -> Result<Config, LoadError> {
    let device = Partition(RefCell::new(read));
    let fs = Filesystem::mount_device(&device)?;
    let mut file = [0; config::MAX_CONFIG_BYTES];
    let n = fs.read_file_into("/config.yaml", &mut file)?;
    let text = core::str::from_utf8(&file[..n]).map_err(|_| Error::Utf8)?;
    startup
        .parse_for_boot(text)
        .map_err(|error| match error.disable_only {
            Some(shift) => LoadError::DisableOnly(error.reason, shift),
            None => LoadError::Profile(error.reason),
        })
}
