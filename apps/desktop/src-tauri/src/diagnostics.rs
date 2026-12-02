//! Native Rust diagnostics bundle builder: log tailing, PII/secret redaction,
//! loopback engine snapshot capture, and Deflate-compressed `.zip` archiving.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::format_utc_now;
use crate::supervisor::{loopback_agent, EngineEndpoint, SupervisorError};
use flate2::write::DeflateEncoder;
use flate2::Compression;
use regex::Regex;
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

/// Maximum trailing bytes read per log file when assembling a diagnostics bundle.
pub const ENGINE_LOG_TAIL_BYTES: usize = 256 * 1024;

const MAX_SNAPSHOT_TIMEOUT: Duration = Duration::from_secs(3);
const REDACTED_TOKEN: &str = "[REDACTED_TOKEN]";
const REDACTED_WIN_PATH: &str = r"C:\Users\<REDACTED_USER>";
const REDACTED_WIN_PATH_ESC: &str = r"C:\\Users\\<REDACTED_USER>";
const BEARER_TOKEN_SENTINEL: &str = "\x00BT\x00";

const JSON_LOG_ALLOWLIST: &[&str] = &[
    "timestamp",
    "level",
    "logger",
    "job_id",
    "request_id",
    "step",
    "message",
    "event",
    "exception",
];

static FUSED_TOKEN_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)fused_token\s*[:=]\s*(?:\\"(?:[^"\\\r\n]|\\[^"\r\n])*(?:\\")?|"[^"\r\n]*"?|'[^'\r\n]*'?|[^\s"',;)\]}\\]*)"#,
    )
    .expect("valid FUSED_TOKEN_RE")
});
static BEARER_LITERAL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\bbearer +token\b").expect("valid BEARER_LITERAL_RE"));
static BEARER_ANY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]+").expect("valid BEARER_ANY_RE")
});
static EMAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b").expect("valid EMAIL_RE")
});
static SSN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:SSN[-_ ]?)?\d{3}-\d{2}-\d{4}\b").expect("valid SSN_RE"));
static WIN_USERS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)[a-z]:(?P<sep>\\\\users\\\\|[\\/]users[\\/])(?P<first>(?:<REDACTED_USER>)?[^\\/"'\t\r\n,;)\]}>: ]+|<REDACTED_USER>)(?P<extra>(?: [^\\/"'\t\r\n,;)\]}>: ]+){1,4})?"#,
    )
    .expect("valid WIN_USERS_RE")
});

fn is_path_boundary_byte(byte: Option<u8>) -> bool {
    byte.is_none_or(|b| {
        b.is_ascii_whitespace()
            || matches!(
                b,
                b'\\' | b'/' | b'"' | b'\'' | b',' | b':' | b';' | b')' | b']' | b'}' | b'>'
            )
    })
}

fn is_win_delim_byte(byte: Option<u8>) -> bool {
    byte.is_none_or(|b| {
        matches!(
            b,
            b'\\'
                | b'/'
                | b'"'
                | b'\''
                | b'\t'
                | b'\r'
                | b'\n'
                | b','
                | b';'
                | b')'
                | b']'
                | b'}'
                | b'>'
                | b':'
        )
    })
}

fn is_word_byte(byte: Option<u8>) -> bool {
    matches!(byte, Some(b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z' | b'_'))
}

fn replace_ci_at_path_boundary(input: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() || input.is_empty() {
        return input.to_string();
    }
    let needle_lower = needle.to_ascii_lowercase();
    let input_lower = input.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let nlen = needle_lower.len();
    let mut out = String::with_capacity(input.len());
    let mut pos = 0;
    while let Some(rel) = input_lower[pos..].find(&needle_lower) {
        let start = pos + rel;
        let end = start + nlen;
        if is_path_boundary_byte(bytes.get(end).copied()) {
            out.push_str(&input[pos..start]);
            out.push_str(replacement);
            pos = end;
        } else {
            let step = input[start..].chars().next().map_or(1, char::len_utf8);
            out.push_str(&input[pos..start + step]);
            pos = start + step;
        }
    }
    out.push_str(&input[pos..]);
    out
}

fn scrub_windows_users_paths(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut last = 0;
    let mut pos = 0;
    while let Some(caps) = WIN_USERS_RE.captures_at(input, pos) {
        let (Some(full), Some(sep), Some(first)) =
            (caps.get(0), caps.name("sep"), caps.name("first"))
        else {
            break;
        };
        let next_is_drive = bytes.get(full.end()) == Some(&b':')
            && matches!(bytes.get(full.end() + 1), Some(b'\\' | b'/'));
        let use_extra = caps.name("extra").is_some()
            && first.as_str() != "<REDACTED_USER>"
            && !next_is_drive
            && is_win_delim_byte(bytes.get(full.end()).copied());
        let end = if use_extra { full.end() } else { first.end() };
        out.push_str(&input[last..full.start()]);
        if !use_extra && first.as_str() == "<REDACTED_USER>" {
            out.push_str(&input[full.start()..end]);
        } else if sep.as_str().starts_with(r"\\") {
            out.push_str(REDACTED_WIN_PATH_ESC);
        } else {
            out.push_str(REDACTED_WIN_PATH);
        }
        last = end;
        pos = end;
    }
    out.push_str(&input[last..]);
    out
}

fn replace_user_env_regex(input: &str, re: &Regex) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut last = 0;
    for caps in re.captures_iter(input) {
        let Some(full) = caps.get(0) else {
            continue;
        };
        if is_path_boundary_byte(bytes.get(full.end()).copied()) {
            out.push_str(&input[last..full.start()]);
            if let (Some(dir), Some(sep)) = (caps.get(1), caps.get(2)) {
                out.push_str(dir.as_str());
                out.push_str(sep.as_str());
                out.push_str("<REDACTED_USER>");
            }
            last = full.end();
        }
    }
    out.push_str(&input[last..]);
    out
}

struct ScrubContext {
    tokens: Vec<String>,
    userprofile_variants: Vec<(String, &'static str)>,
    home_variants: Vec<String>,
    user_res: Vec<Regex>,
}

impl ScrubContext {
    fn from_env(token: Option<&str>) -> Self {
        let mut tokens = Vec::new();
        for tok in token
            .into_iter()
            .map(str::to_owned)
            .chain(std::env::var("FUSED_TOKEN").ok())
        {
            if !tok.is_empty() && !tokens.contains(&tok) {
                tokens.push(tok);
            }
        }

        let mut seen_paths = HashSet::new();
        let mut userprofile_variants = Vec::new();
        if let Ok(raw_up) = std::env::var("USERPROFILE") {
            let up = raw_up.trim().trim_end_matches(['\\', '/']);
            if up.len() >= 3 {
                for (variant, repl) in [
                    (up.replace('\\', r"\\"), REDACTED_WIN_PATH_ESC),
                    (up.to_string(), REDACTED_WIN_PATH),
                    (up.replace('\\', "/"), REDACTED_WIN_PATH),
                ] {
                    if seen_paths.insert(variant.to_ascii_lowercase()) {
                        userprofile_variants.push((variant, repl));
                    }
                }
            }
        }

        let mut home_variants = Vec::new();
        let extra_homes = std::env::var("HOME")
            .ok()
            .into_iter()
            .chain(dirs::home_dir().map(|p| p.to_string_lossy().into_owned()));
        for hr in extra_homes {
            let base = hr.trim().trim_end_matches(['\\', '/']);
            if base.len() <= 3 {
                continue;
            }
            let mut variants = [
                base.replace('\\', r"\\"),
                base.to_string(),
                base.replace('\\', "/"),
            ];
            variants.sort_by_key(|v| std::cmp::Reverse(v.len()));
            for variant in variants {
                if variant.len() > 3 && seen_paths.insert(variant.to_ascii_lowercase()) {
                    home_variants.push(variant);
                }
            }
        }

        let mut seen_users = HashSet::new();
        let mut user_res = Vec::new();
        for key in ["USERNAME", "USER"] {
            if let Ok(raw) = std::env::var(key) {
                let u = raw.trim();
                if u.len() >= 2 && seen_users.insert(u.to_ascii_lowercase()) {
                    if let Ok(re) =
                        Regex::new(&format!(r"(?i)(Users|home)([\\/]+){}", regex::escape(u)))
                    {
                        user_res.push(re);
                    }
                }
            }
        }

        Self {
            tokens,
            userprofile_variants,
            home_variants,
            user_res,
        }
    }

    fn scrub_paths(&self, mut text: String) -> String {
        if !text.contains(['\\', '/']) {
            return text;
        }
        for (variant, repl) in &self.userprofile_variants {
            text = replace_ci_at_path_boundary(&text, variant, repl);
        }
        text = scrub_windows_users_paths(&text);
        for variant in &self.home_variants {
            text = replace_ci_at_path_boundary(&text, variant, "<REDACTED_USER_HOME>");
        }
        for re in &self.user_res {
            text = replace_user_env_regex(&text, re);
        }
        text
    }

    fn scrub_text(&self, text: &str) -> String {
        if text.is_empty() {
            return String::new();
        }
        let mut out = FUSED_TOKEN_RE
            .replace_all(text, REDACTED_TOKEN)
            .into_owned();
        for tok in &self.tokens {
            out = out.replace(tok, REDACTED_TOKEN);
        }
        out = self.scrub_paths(out);
        let out = BEARER_LITERAL_RE.replace_all(&out, BEARER_TOKEN_SENTINEL);
        let out = BEARER_ANY_RE.replace_all(&out, "Bearer [REDACTED_TOKEN]");
        let out = EMAIL_RE.replace_all(&out, "[REDACTED_EMAIL]");
        let out = SSN_RE.replace_all(&out, "[REDACTED_PII]");
        let restored = out.replace(BEARER_TOKEN_SENTINEL, "Bearer token");
        scrub_sql_string_literals(&restored)
    }

    fn scrub_json_value(&self, value: Value) -> Value {
        match value {
            Value::String(s) => Value::String(self.scrub_text(&s)),
            Value::Null | Value::Bool(_) | Value::Number(_) => value,
            Value::Array(items) => Value::Array(
                items
                    .into_iter()
                    .map(|v| self.scrub_json_value(v))
                    .collect(),
            ),
            Value::Object(map) => Value::Object(
                map.into_iter()
                    .map(|(k, v)| (k, self.scrub_json_value(v)))
                    .collect(),
            ),
        }
    }

    fn scrub_json_log_line(&self, line: &str) -> String {
        let trimmed = line.trim();
        if trimmed.starts_with('{') {
            if let Ok(Value::Object(mut obj)) = serde_json::from_str::<Value>(trimmed) {
                let mut filtered = Map::new();
                for &key in JSON_LOG_ALLOWLIST {
                    if let Some(val) = obj.remove(key) {
                        filtered.insert(key.to_string(), self.scrub_json_value(val));
                    }
                }
                if let Ok(mut serialized) = serde_json::to_string(&Value::Object(filtered)) {
                    if line.ends_with('\r') {
                        serialized.push('\r');
                    }
                    return serialized;
                }
            }
        }
        self.scrub_text(line)
    }
}

fn match_dollar_tag(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'$') {
        return None;
    }
    let mut i = start + 1;
    if bytes.get(i) == Some(&b'$') {
        return Some(i + 1);
    }
    let first = *bytes.get(i)?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    i += 1;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    (bytes.get(i) == Some(&b'$')).then_some(i + 1)
}

fn line_end_from(bytes: &[u8], start: usize) -> usize {
    bytes[start..]
        .iter()
        .position(|&b| matches!(b, b'\r' | b'\n'))
        .map_or(bytes.len(), |rel| start + rel)
}

fn scan_single_quote(
    bytes: &[u8],
    quote_pos: usize,
    allow_backslash: bool,
    unclosed_from: &mut Option<usize>,
) -> Option<usize> {
    if unclosed_from.is_some_and(|pos| quote_pos >= pos) {
        return Some(line_end_from(bytes, quote_pos + 1));
    }
    let mut i = quote_pos + 1;
    let mut first_nl: Option<usize> = None;
    while i < bytes.len() {
        match bytes[i] {
            b'\r' | b'\n' => {
                first_nl.get_or_insert(i);
                i += 1;
            }
            b'\\' if allow_backslash => {
                i = (i + 2).min(bytes.len());
            }
            b'\\'
                if bytes.get(i + 1) == Some(&b'\'') && is_word_byte(bytes.get(i + 2).copied()) =>
            {
                i += 2;
            }
            b'\'' => {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                } else if !is_word_byte(bytes.get(i + 1).copied()) {
                    return Some(i + 1);
                } else {
                    return first_nl;
                }
            }
            _ => i += 1,
        }
    }
    // Redact EOF-truncated SQL literals to end-of-line in O(N) without swallowing later log lines.
    *unclosed_from = Some(quote_pos);
    Some(first_nl.unwrap_or(bytes.len()))
}

fn try_consume_sql_literal(
    bytes: &[u8],
    idx: usize,
    unclosed_sq_from: &mut Option<usize>,
    unclosed_dollar_from: &mut Option<usize>,
) -> Option<usize> {
    let prev = idx.checked_sub(1).and_then(|p| bytes.get(p).copied());
    match bytes[idx] {
        b'e' | b'E' if !is_word_byte(prev) && bytes.get(idx + 1) == Some(&b'\'') => {
            scan_single_quote(bytes, idx + 1, true, unclosed_sq_from)
        }
        b'n' | b'N' | b'b' | b'B' | b'x' | b'X'
            if !is_word_byte(prev) && bytes.get(idx + 1) == Some(&b'\'') =>
        {
            scan_single_quote(bytes, idx + 1, false, unclosed_sq_from)
        }
        b'\'' if !is_word_byte(prev) => scan_single_quote(bytes, idx, false, unclosed_sq_from),
        b'$' => {
            let tag_end = match_dollar_tag(bytes, idx)?;
            let tag = &bytes[idx..tag_end];
            if tag == b"$$" && unclosed_dollar_from.is_some_and(|pos| idx >= pos) {
                return Some(line_end_from(bytes, tag_end));
            }
            if let Some(rel) = bytes[tag_end..].windows(tag.len()).position(|w| w == tag) {
                Some(tag_end + rel + tag.len())
            } else {
                if tag == b"$$" {
                    *unclosed_dollar_from = Some(idx);
                }
                Some(line_end_from(bytes, tag_end))
            }
        }
        _ => None,
    }
}

fn scrub_sql_string_literals(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut last = 0;
    let mut idx = 0;
    let mut unclosed_sq_from = None;
    let mut unclosed_dollar_from = None;
    while idx < bytes.len() {
        if let Some(end) =
            try_consume_sql_literal(bytes, idx, &mut unclosed_sq_from, &mut unclosed_dollar_from)
        {
            out.push_str(&input[last..idx]);
            out.push_str("'?'");
            idx = end;
            last = end;
            continue;
        }
        idx += 1;
    }
    out.push_str(&input[last..]);
    out
}

/// Redact bearer tokens, `FUSED_TOKEN` values, OS user paths, emails, SSNs, and SQL string literals.
#[must_use]
pub fn scrub_sensitive_text(text: &str, token: Option<&str>) -> String {
    ScrubContext::from_env(token).scrub_text(text)
}

/// Scrub a structured JSON log line while keeping only allow-listed metadata fields.
#[must_use]
pub fn scrub_json_log_line(line: &str, token: Option<&str>) -> String {
    ScrubContext::from_env(token).scrub_json_log_line(line)
}

/// Read at most `ENGINE_LOG_TAIL_BYTES` trailing bytes from `path`, dropping any partial leading line.
///
/// # Errors
/// Returns an `io::Error` if opening, seeking, or reading `path` fails.
pub fn read_log_tail(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let size = file.seek(SeekFrom::End(0))?;
    let tail_u64 = u64::try_from(ENGINE_LOG_TAIL_BYTES).unwrap_or(u64::MAX);
    if size <= tail_u64 {
        file.seek(SeekFrom::Start(0))?;
        let mut buf = Vec::with_capacity(usize::try_from(size).unwrap_or(ENGINE_LOG_TAIL_BYTES));
        file.take(tail_u64).read_to_end(&mut buf)?;
        return Ok(String::from_utf8_lossy(&buf).into_owned());
    }
    file.seek(SeekFrom::Start(size - tail_u64 - 1))?;
    let mut buf = Vec::with_capacity(ENGINE_LOG_TAIL_BYTES + 1);
    file.take(tail_u64 + 1).read_to_end(&mut buf)?;
    if buf.is_empty() {
        return Ok(String::new());
    }
    let slice = &buf[1..];
    let data = if buf[0] == b'\n' {
        slice
    } else {
        match slice.iter().position(|&b| b == b'\n') {
            Some(nl) => &slice[nl + 1..],
            None => &[],
        }
    };
    Ok(String::from_utf8_lossy(data).into_owned())
}

fn is_windows_reserved_stem(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "CONIN$"
            | "CONOUT$"
            | "COM0"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT0"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Check whether `output_path` is a safe, non-directory, non-reserved `.zip` file path.
#[must_use]
pub fn is_valid_diagnostics_zip_path(output_path: &Path) -> bool {
    if output_path.is_dir()
        || output_path
            .as_os_str()
            .to_string_lossy()
            .ends_with(['/', '\\'])
    {
        return false;
    }
    let (Some(raw_name), Some(raw_stem), Some(ext)) = (
        output_path.file_name(),
        output_path.file_stem(),
        output_path.extension(),
    ) else {
        return false;
    };
    if !ext.eq_ignore_ascii_case("zip") {
        return false;
    }
    let file_name = raw_name.to_string_lossy();
    if file_name
        .chars()
        .any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '|' | '?' | '*'))
    {
        return false;
    }
    let stem = raw_stem.to_string_lossy();
    let trimmed = stem.trim_matches(|c: char| c.is_whitespace() || c == '.');
    if trimmed.is_empty() {
        return false;
    }
    let primary = trimmed.split('.').next().unwrap_or("").trim();
    !is_windows_reserved_stem(trimmed) && !is_windows_reserved_stem(primary)
}

fn is_timeout_error(err: &ureq::Error) -> bool {
    match err {
        ureq::Error::Timeout(_) => true,
        ureq::Error::Io(io_err) => matches!(
            io_err.kind(),
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
        ),
        _ => false,
    }
}

fn fetch_engine_snapshot(
    endpoint: &EngineEndpoint,
    token: Option<&str>,
    timeout: Duration,
    ctx: &ScrubContext,
) -> Result<String, String> {
    if timeout.is_zero() {
        return Err("timed out".to_string());
    }
    let url = format!(
        "http://127.0.0.1:{}/api/v1/system/diagnostics-snapshot",
        endpoint.port
    );
    let auth = format!("Bearer {}", token.unwrap_or(""));
    let mut resp = loopback_agent(timeout)
        .get(&url)
        .header("Authorization", &auth)
        .call()
        .map_err(|err| {
            if is_timeout_error(&err) {
                "timed out".to_string()
            } else {
                ctx.scrub_text(&err.to_string())
            }
        })?;
    let raw = resp.body_mut().read_to_string().map_err(|err| {
        if is_timeout_error(&err) {
            "timed out".to_string()
        } else {
            ctx.scrub_text(&err.to_string())
        }
    })?;
    let scrubbed = match serde_json::from_str::<Value>(&raw) {
        Ok(parsed) => serde_json::to_string_pretty(&ctx.scrub_json_value(parsed))
            .unwrap_or_else(|_| ctx.scrub_text(&raw)),
        Err(_) => ctx.scrub_text(&raw),
    };
    Ok(scrubbed)
}

fn latest_sidecar_boot_log(logs_dir: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(logs_dir).ok()?;
    let mut best: Option<(SystemTime, String, PathBuf)> = None;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("sidecar_boot.log") {
            continue;
        }
        let mtime = entry
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        if best
            .as_ref()
            .is_none_or(|(bm, bn, _)| (&mtime, &name) > (bm, bn))
        {
            best = Some((mtime, name, path));
        }
    }
    best.map(|(_, _, path)| path)
}

fn dos_datetime_from_epoch(epoch_secs: u64) -> (u16, u16) {
    let dt = time::OffsetDateTime::from_unix_timestamp(i64::try_from(epoch_secs).unwrap_or(0))
        .unwrap_or(time::OffsetDateTime::UNIX_EPOCH);
    let yr = u16::try_from(dt.year().clamp(1980, 2107) - 1980).unwrap_or(0);
    let dos_date = (yr << 9) | (u16::from(u8::from(dt.month())) << 5) | u16::from(dt.day());
    let dos_time =
        (u16::from(dt.hour()) << 11) | (u16::from(dt.minute()) << 5) | u16::from(dt.second() / 2);
    (dos_time, dos_date)
}

struct ZipEntryMeta<'a> {
    name: &'a [u8],
    name_len: u16,
    crc32: u32,
    compressed_len: u32,
    uncompressed_len: u32,
    local_header_offset: u32,
}

fn push_zip_common_header(
    archive: &mut Vec<u8>,
    dos_time: u16,
    dos_date: u16,
    meta: &ZipEntryMeta<'_>,
) {
    archive.extend_from_slice(&20_u16.to_le_bytes()); // version needed: 2.0
    archive.extend_from_slice(&0x0800_u16.to_le_bytes()); // UTF-8 filename flag
    archive.extend_from_slice(&8_u16.to_le_bytes()); // Deflate
    archive.extend_from_slice(&dos_time.to_le_bytes());
    archive.extend_from_slice(&dos_date.to_le_bytes());
    archive.extend_from_slice(&meta.crc32.to_le_bytes());
    archive.extend_from_slice(&meta.compressed_len.to_le_bytes());
    archive.extend_from_slice(&meta.uncompressed_len.to_le_bytes());
    archive.extend_from_slice(&meta.name_len.to_le_bytes());
    archive.extend_from_slice(&0_u16.to_le_bytes()); // extra len
}

// ponytail: classic 32-bit PKZIP (<4 GiB total, <65535 entries); upgrade to ZIP64 if support bundles ever exceed 4 GiB.
fn write_deflate_zip(
    output_path: &Path,
    entries: &[(String, Vec<u8>)],
    epoch_secs: u64,
) -> io::Result<()> {
    if let Some(parent) = output_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let (dos_time, dos_date) = dos_datetime_from_epoch(epoch_secs);
    let mut archive = Vec::new();
    let mut cd_entries = Vec::with_capacity(entries.len());

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP entry name too long"))?;
        let uncompressed_len = u32::try_from(data.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP entry too large"))?;
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data)?;
        let compressed = encoder.finish()?;
        let compressed_len = u32::try_from(compressed.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "ZIP compressed entry too large")
        })?;
        let local_header_offset = u32::try_from(archive.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "ZIP archive offset overflow")
        })?;
        let meta = ZipEntryMeta {
            name: name_bytes,
            name_len,
            crc32: crc32fast::hash(data),
            compressed_len,
            uncompressed_len,
            local_header_offset,
        };

        archive.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        push_zip_common_header(&mut archive, dos_time, dos_date, &meta);
        archive.extend_from_slice(meta.name);
        archive.extend_from_slice(&compressed);
        cd_entries.push(meta);
    }

    let cd_offset = u32::try_from(archive.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "ZIP central dir offset overflow",
        )
    })?;
    for meta in &cd_entries {
        archive.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        archive.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        push_zip_common_header(&mut archive, dos_time, dos_date, meta);
        archive.extend_from_slice(&[0_u8; 10]); // comment len, disk start, internal/external attrs
        archive.extend_from_slice(&meta.local_header_offset.to_le_bytes());
        archive.extend_from_slice(meta.name);
    }

    let cd_end = u32::try_from(archive.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP central dir size overflow"))?;
    let entry_count = u16::try_from(cd_entries.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP too many entries"))?;

    archive.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    archive.extend_from_slice(&[0_u8; 4]); // disk number + central dir start disk
    archive.extend_from_slice(&entry_count.to_le_bytes());
    archive.extend_from_slice(&entry_count.to_le_bytes());
    archive.extend_from_slice(&(cd_end - cd_offset).to_le_bytes());
    archive.extend_from_slice(&cd_offset.to_le_bytes());
    archive.extend_from_slice(&0_u16.to_le_bytes()); // comment len

    fs::write(output_path, &archive)
}

/// Build a deflate-compressed, PII-redacted `.zip` diagnostic support bundle natively in Rust.
///
/// # Errors
/// Returns an error if `output_path` is not a valid `.zip` file path or writing the archive fails.
pub fn build_diagnostics_bundle(
    output_path: &Path,
    logs_dir: &Path,
    endpoint: Option<&EngineEndpoint>,
) -> Result<PathBuf, SupervisorError> {
    build_diagnostics_bundle_with_timeout(output_path, logs_dir, endpoint, MAX_SNAPSHOT_TIMEOUT)
}

/// Build a `.zip` diagnostic support bundle natively in Rust with a configurable snapshot `timeout`
/// (capped at 3 seconds; snapshot timeouts or HTTP errors degrade gracefully to an offline bundle).
///
/// # Errors
/// Returns an error if `output_path` is not a valid `.zip` file path or writing the archive fails.
pub fn build_diagnostics_bundle_with_timeout(
    output_path: &Path,
    logs_dir: &Path,
    endpoint: Option<&EngineEndpoint>,
    timeout: Duration,
) -> Result<PathBuf, SupervisorError> {
    if !is_valid_diagnostics_zip_path(output_path) {
        return Err(SupervisorError::DiagnosticsSubprocess(
            "Output path must be a file with a .zip extension".to_string(),
        ));
    }

    let token = endpoint.map(|e| e.token.as_str()).filter(|t| !t.is_empty());
    let ctx = ScrubContext::from_env(token);
    let snapshot_timeout = timeout.min(MAX_SNAPSHOT_TIMEOUT);
    let (engine_reachable, engine_error, snapshot) = match endpoint {
        None => (
            false,
            Some("Python engine endpoint not initialized".to_string()),
            None,
        ),
        Some(ep) => match fetch_engine_snapshot(ep, token, snapshot_timeout, &ctx) {
            Ok(snap) => (true, None, Some(snap)),
            Err(err) => (false, Some(err), None),
        },
    };

    let (epoch_seconds, timestamp_utc) = format_utc_now();
    let manifest = serde_json::json!({
        "app_version": env!("CARGO_PKG_VERSION"),
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "timestamp_utc": timestamp_utc,
        "epoch_seconds": epoch_seconds,
        "engine_reachable": engine_reachable,
        "engine_error": engine_error,
    });
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| SupervisorError::DiagnosticsSubprocess(e.to_string()))?;

    let mut entries: Vec<(String, Vec<u8>)> =
        vec![("manifest.json".to_string(), manifest_json.into_bytes())];
    if let Some(snap) = snapshot {
        entries.push((
            "engine_diagnostics_snapshot.json".to_string(),
            snap.into_bytes(),
        ));
    }

    let mut raw_logs = vec![
        logs_dir.join("rust_panic.log"),
        logs_dir.join("native_crash.log"),
        logs_dir.join("startup_error.log"),
    ];
    if let Some(boot_log) = latest_sidecar_boot_log(logs_dir) {
        raw_logs.push(boot_log);
    }
    for log_path in raw_logs {
        if !log_path.is_file() {
            continue;
        }
        let Ok(tail) = read_log_tail(&log_path) else {
            continue;
        };
        if let Some(name) = log_path.file_name() {
            let scrubbed = ctx.scrub_text(&tail);
            entries.push((name.to_string_lossy().into_owned(), scrubbed.into_bytes()));
        }
    }

    let engine_log = logs_dir.join("fused_engine.log");
    if engine_log.is_file() {
        if let Ok(tail) = read_log_tail(&engine_log) {
            let scrubbed: String = tail
                .split('\n')
                .map(|line| ctx.scrub_json_log_line(line))
                .collect::<Vec<_>>()
                .join("\n");
            entries.push(("fused_engine.log".to_string(), scrubbed.into_bytes()));
        }
    }

    write_deflate_zip(output_path, &entries, epoch_seconds)?;
    Ok(output_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_unit_dir(label: &str) -> io::Result<PathBuf> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "fuse_diag_unit_{label}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn dos_datetime_from_epoch_packs_bits_and_clamps_bounds() {
        // 1980-01-01T00:00:00Z -> epoch 315_532_800
        assert_eq!(dos_datetime_from_epoch(315_532_800), (0x0000, 0x0021));
        // 2026-07-19T13:45:38Z -> yr=46, mo=7, day=19, hr=13, min=45, sec/2=19
        assert_eq!(dos_datetime_from_epoch(1_784_468_738), (0x6DB3, 0x5CF3));
        // Pre-1980 clamps year to 1980 (yr=0, 1970-01-01)
        assert_eq!(dos_datetime_from_epoch(0), (0x0000, 0x0021));
        // 2110-01-01T00:00:00Z clamps year to 2107 (yr=127)
        assert_eq!(
            dos_datetime_from_epoch(4_417_977_600),
            (0x0000, (127 << 9) | (1 << 5) | 1)
        );
        // i64 overflow falls back to UNIX_EPOCH (1970-01-01 clamped to yr=0)
        assert_eq!(dos_datetime_from_epoch(u64::MAX), (0x0000, 0x0021));
    }

    #[test]
    fn sql_literal_scanners_handle_quotes_escapes_and_dollar_tags() {
        let cases = [
            (
                "WHERE a = 'line1\nline2' AND b = 'ok'",
                "WHERE a = '?' AND b = '?'",
            ),
            ("WHERE a = 'line1\r\nline2'", "WHERE a = '?'"),
            ("x 'unclosed\nKEEP", "x '?'\nKEEP"),
            ("a 'abc\n''\nKEEP", "a '?'\n'?'\nKEEP"),
            ("a 'unclosed\nb 'closed'\nc", "a '?'\nb '?'\nc"),
            ("E'foo\\' bar' end", "'?' end"),
            ("e'a\\'b' end", "'?' end"),
            (
                "n'v1' N'v2' b'10' B'01' x'ff' X'AA'",
                "'?' '?' '?' '?' '?' '?'",
            ),
            ("name'foo' don't", "name'foo' don't"),
            (
                "WHERE n = 'O\\'Brien' AND m = 'O''Brien'",
                "WHERE n = '?' AND m = '?'",
            ),
            ("'abc'def", "'abc'def"),
            (
                "SELECT $$s1$$, $a_1$s2$a_1$, $_x$s3$_x$, $1$123$1$",
                "SELECT '?', '?', '?', $1$123$1$",
            ),
            ("SELECT $abc", "SELECT $abc"),
            ("a $$unclosed\nb $$closed$$ c", "a '?'closed'?'"),
            ("a $$unclosed\r\nb $tag$x", "a '?'\r\nb '?'"),
            ("a $tag$unclosed\nKEEP", "a '?'\nKEEP"),
        ];
        for (raw, expected) in cases {
            assert_eq!(scrub_sql_string_literals(raw), expected, "raw={raw:?}");
        }
        assert_eq!(match_dollar_tag(b"abc", 0), None);
        assert_eq!(match_dollar_tag(b"$a$", 0), Some(3));
        assert_eq!(match_dollar_tag(b"$a_1$", 0), Some(5));
        assert_eq!(match_dollar_tag(b"$1$", 0), None);
        assert_eq!(line_end_from(b"abcde\nfg", 2), 5);
    }

    #[test]
    fn read_log_tail_handles_exact_threshold_and_line_boundaries() -> io::Result<()> {
        let dir = unique_unit_dir("tail")?;
        let res = (|| -> io::Result<()> {
            let exact = dir.join("exact.log");
            let exact_bytes = vec![b'A'; ENGINE_LOG_TAIL_BYTES];
            fs::write(&exact, &exact_bytes)?;
            assert_eq!(read_log_tail(&exact)?.len(), ENGINE_LOG_TAIL_BYTES);

            let nl_at_zero = dir.join("nl_zero.log");
            let mut nl_bytes = Vec::with_capacity(ENGINE_LOG_TAIL_BYTES + 1);
            nl_bytes.push(b'\n');
            nl_bytes.extend(std::iter::repeat_n(b'B', ENGINE_LOG_TAIL_BYTES));
            fs::write(&nl_at_zero, &nl_bytes)?;
            let tail_nl = read_log_tail(&nl_at_zero)?;
            assert_eq!(tail_nl.len(), ENGINE_LOG_TAIL_BYTES);
            assert!(tail_nl.bytes().all(|b| b == b'B'));

            let partial = dir.join("partial.log");
            let mut part_bytes = vec![b'X'; 10];
            part_bytes.extend_from_slice(b"DROP_ME\nKEEP_LINE\n");
            part_bytes.resize(ENGINE_LOG_TAIL_BYTES + 10, b'C');
            fs::write(&partial, &part_bytes)?;
            let tail_part = read_log_tail(&partial)?;
            assert!(!tail_part.contains("DROP_ME"));
            assert!(tail_part.starts_with("KEEP_LINE\n"));

            let no_nl = dir.join("no_nl.log");
            fs::write(&no_nl, vec![b'Z'; ENGINE_LOG_TAIL_BYTES + 10])?;
            assert_eq!(read_log_tail(&no_nl)?, "");
            Ok(())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    }

    #[test]
    fn helpers_scrub_paths_json_timeouts_and_boot_logs() -> io::Result<()> {
        assert!(is_win_delim_byte(None));
        assert!(is_win_delim_byte(Some(b'\\')));
        assert!(!is_win_delim_byte(Some(b'a')));
        assert!(!is_win_delim_byte(Some(b' ')));

        assert_eq!(replace_ci_at_path_boundary("", "abc", "x"), "");
        assert_eq!(replace_ci_at_path_boundary("abc", "", "x"), "abc");
        assert_eq!(
            scrub_windows_users_paths(r"C:\Users\John Doe D:\data and C:\Users\John Doe: denied"),
            r"C:\Users\<REDACTED_USER> Doe D:\data and C:\Users\<REDACTED_USER>: denied"
        );

        let scrubbed_json = scrub_json_log_line(
            r#"{"timestamp":"2026-11-14T00:00:00Z","message":"ok","extra":"drop"}"#,
            None,
        );
        assert!(scrubbed_json.contains("\"timestamp\":\"2026-11-14T00:00:00Z\""));
        assert!(scrubbed_json.contains("\"message\":\"ok\""));
        assert!(!scrubbed_json.contains("extra"));
        assert_eq!(scrub_json_log_line("plain text", None), "plain text");

        assert!(is_timeout_error(&ureq::Error::Timeout(
            ureq::Timeout::Global
        )));
        assert!(is_timeout_error(&ureq::Error::Io(io::Error::new(
            io::ErrorKind::TimedOut,
            "t",
        ))));
        assert!(is_timeout_error(&ureq::Error::Io(io::Error::new(
            io::ErrorKind::WouldBlock,
            "wb",
        ))));
        assert!(!is_timeout_error(&ureq::Error::Io(io::Error::new(
            io::ErrorKind::ConnectionRefused,
            "refused",
        ))));

        let dir = unique_unit_dir("bootlog")?;
        let res = (|| -> io::Result<()> {
            fs::create_dir_all(dir.join("sidecar_boot.log.dir"))?;
            fs::write(dir.join("other.log"), "ignore")?;
            let older = dir.join("sidecar_boot.log.2026-10-30");
            let newer = dir.join("sidecar_boot.log.2026-10-31");
            fs::write(&older, "old")?;
            fs::write(&newer, "new")?;
            assert_eq!(latest_sidecar_boot_log(&dir), Some(newer));
            Ok(())
        })();
        let _ = fs::remove_dir_all(&dir);
        res
    }
}
