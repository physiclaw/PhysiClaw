//! Multiline test edits use LF regardless of Git checkout settings.
use const_str::replace;

pub(crate) const MKS: &str = replace!(include_str!("../../../config/mks-dlc32.yaml"), "\r\n", "\n");
pub(crate) const PCW: &str = replace!(include_str!("../../../config/pcw-mc-01.yaml"), "\r\n", "\n");
