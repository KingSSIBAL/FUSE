//! Native Rust diagnostics bundle builder: log tailing, PII/secret redaction,
//! loopback engine snapshot capture, and Deflate-compressed `.zip` archiving.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

mod collect;
mod redact;
mod sql_redact;
mod zip;

pub use collect::{
    build_diagnostics_bundle, build_diagnostics_bundle_with_timeout, is_valid_diagnostics_zip_path,
    read_log_tail, resolve_confined_diagnostics_output_path, ENGINE_LOG_TAIL_BYTES,
};
pub(crate) use collect::{is_local_verbatim_disk_str, is_unc_path};
pub use redact::{scrub_json_log_line, scrub_sensitive_text};
