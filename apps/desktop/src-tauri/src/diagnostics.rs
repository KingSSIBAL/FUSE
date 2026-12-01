//! Native Rust diagnostics bundle builder: log tailing, PII/secret redaction,
//! loopback engine snapshot capture, and Deflate-compressed `.zip` archiving.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use crate::format_utc_now;
use crate::supervisor::{EngineEndpoint, SupervisorError};
use flate2::write::DeflateEncoder;
use flate2::Compression;
use regex::Regex;
use serde_json::{Map, Value};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

/// Maximum trailing bytes read per log file when assembling a diagnostics bundle.
pub const ENGINE_LOG_TAIL_BYTES: usize = 256 * 1024;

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

fn compile_regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static diagnostics regex must be valid")
}

fn fused_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        compile_regex(
            r#"(?i)fused_token\s*[:=]\s*(?:\\"(?:[^"\\\r\n]|\\[^"\r\n])*(?:\\")?|"[^"\r\n]*"?|'[^'\r\n]*'?|[^\s"',;)\]}\\]*)"#,
        )
    })
}

fn bearer_hex_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile_regex(r"(?i)\bbearer +[0-9a-f]+\b"))
}

fn bearer_literal_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile_regex(r"(?i)\bbearer +token\b"))
}

fn bearer_any_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile_regex(r"(?i)\bBearer\s+[A-Za-z0-9._\-~+/=]+"))
}

fn email_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile_regex(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"))
}

fn ssn_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| compile_regex(r"(?i)\b(?:SSN[-_ ]?)?\d{3}-\d{2}-\d{4}\b"))
}

fn is_path_boundary_byte(byte: Option<u8>) -> bool {
    match byte {
        None => true,
        Some(b) => {
            b.is_ascii_whitespace()
                || matches!(
                    b,
                    b'\\' | b'/' | b'"' | b'\'' | b',' | b':' | b';' | b')' | b']' | b'}' | b'>'
                )
        }
    }
}

fn is_win_delim_byte(byte: Option<u8>) -> bool {
    match byte {
        None => true,
        Some(b) => matches!(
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
        ),
    }
}

fn is_win_user_char(byte: u8) -> bool {
    byte != b' ' && !is_win_delim_byte(Some(byte))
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

fn replace_user_env_segment(input: &str, username: &str) -> String {
    let Ok(re) = Regex::new(&format!(
        r"(?i)(Users|home)([\\/]+){}",
        regex::escape(username)
    )) else {
        return input.to_string();
    };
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

fn scan_win_username_end(bytes: &[u8], start: usize) -> Option<(usize, bool)> {
    const TAG: &[u8] = b"<REDACTED_USER>";
    let rest = bytes.get(start..)?;
    if rest.starts_with(TAG) {
        let after_tag = start + TAG.len();
        if is_win_delim_byte(bytes.get(after_tag).copied()) {
            return Some((after_tag, true));
        }
        let mut end = after_tag;
        while end < bytes.len() && is_win_user_char(bytes[end]) {
            end += 1;
        }
        return Some((scan_multiword_end(bytes, start, end), false));
    }
    let mut first_end = start;
    while first_end < bytes.len() && is_win_user_char(bytes[first_end]) {
        first_end += 1;
    }
    if first_end == start {
        return None;
    }
    Some((scan_multiword_end(bytes, start, first_end), false))
}

fn scan_multiword_end(bytes: &[u8], _start: usize, first_end: usize) -> usize {
    if is_win_delim_byte(bytes.get(first_end).copied()) {
        return first_end;
    }
    let mut cur = first_end;
    for _ in 0..4 {
        if bytes.get(cur) != Some(&b' ') {
            break;
        }
        let word_start = cur + 1;
        let mut word_end = word_start;
        while word_end < bytes.len() && is_win_user_char(bytes[word_end]) {
            word_end += 1;
        }
        if word_end == word_start {
            break;
        }
        cur = word_end;
        if is_win_delim_byte(bytes.get(cur).copied()) {
            return cur;
        }
    }
    first_end
}

fn match_users_prefix(bytes: &[u8], idx: usize, escaped: bool) -> Option<usize> {
    if !bytes.get(idx)?.is_ascii_alphabetic() || bytes.get(idx + 1) != Some(&b':') {
        return None;
    }
    if escaped {
        if bytes.get(idx + 2..idx + 4) != Some(b"\\\\") {
            return None;
        }
        if !bytes.get(idx + 4..idx + 9)?.eq_ignore_ascii_case(b"users") {
            return None;
        }
        if bytes.get(idx + 9..idx + 11) != Some(b"\\\\") {
            return None;
        }
        Some(idx + 11)
    } else {
        if !matches!(bytes.get(idx + 2), Some(b'\\' | b'/')) {
            return None;
        }
        if !bytes.get(idx + 3..idx + 8)?.eq_ignore_ascii_case(b"users") {
            return None;
        }
        if !matches!(bytes.get(idx + 8), Some(b'\\' | b'/')) {
            return None;
        }
        Some(idx + 9)
    }
}

fn scrub_windows_users_paths(input: &str, escaped: bool, replacement: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut last = 0;
    let mut idx = 0;
    while idx < bytes.len() {
        if let Some(user_start) = match_users_prefix(bytes, idx, escaped) {
            if let Some((end, already_redacted)) = scan_win_username_end(bytes, user_start) {
                out.push_str(&input[last..idx]);
                if already_redacted {
                    out.push_str(&input[idx..end]);
                } else {
                    out.push_str(replacement);
                }
                idx = end;
                last = end;
                continue;
            }
        }
        idx += 1;
    }
    out.push_str(&input[last..]);
    out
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

fn scan_escaped_single_quote(bytes: &[u8], quote_pos: usize) -> Option<usize> {
    let mut i = quote_pos + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                i = (i + 2).min(bytes.len());
            }
            b'\'' => {
                if bytes.get(i + 1) == Some(&b'\'') {
                    i += 2;
                } else if !is_word_byte(bytes.get(i + 1).copied()) {
                    return Some(i + 1);
                } else {
                    return None;
                }
            }
            _ => i += 1,
        }
    }
    None
}

fn scan_standard_single_quote(bytes: &[u8], quote_pos: usize) -> Option<usize> {
    let mut i = quote_pos + 1;
    while i < bytes.len() {
        match bytes[i] {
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
                    return None;
                }
            }
            _ => i += 1,
        }
    }
    None
}

fn try_consume_sql_literal(bytes: &[u8], idx: usize) -> Option<usize> {
    let prev = idx.checked_sub(1).and_then(|p| bytes.get(p).copied());
    match bytes[idx] {
        b'e' | b'E' if !is_word_byte(prev) && bytes.get(idx + 1) == Some(&b'\'') => {
            scan_escaped_single_quote(bytes, idx + 1)
        }
        b'n' | b'N' | b'b' | b'B' | b'x' | b'X'
            if !is_word_byte(prev) && bytes.get(idx + 1) == Some(&b'\'') =>
        {
            scan_standard_single_quote(bytes, idx + 1)
        }
        b'\'' if !is_word_byte(prev) => scan_standard_single_quote(bytes, idx),
        b'$' => {
            let tag_end = match_dollar_tag(bytes, idx)?;
            let tag = &bytes[idx..tag_end];
            let mut search = tag_end;
            while search + tag.len() <= bytes.len() {
                if &bytes[search..search + tag.len()] == tag {
                    return Some(search + tag.len());
                }
                search += 1;
            }
            None
        }
        _ => None,
    }
}

fn scrub_sql_string_literals(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut last = 0;
    let mut idx = 0;
    while idx < bytes.len() {
        if let Some(end) = try_consume_sql_literal(bytes, idx) {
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

fn scrub_env_home_paths(mut text: String) -> String {
    if let Ok(raw_up) = std::env::var("USERPROFILE") {
        let up = raw_up.trim().trim_end_matches(['\\', '/']);
        if up.len() >= 3 {
            let esc = up.replace('\\', r"\\");
            let fwd = up.replace('\\', "/");
            text = replace_ci_at_path_boundary(&text, &esc, REDACTED_WIN_PATH_ESC);
            text = replace_ci_at_path_boundary(&text, up, REDACTED_WIN_PATH);
            text = replace_ci_at_path_boundary(&text, &fwd, REDACTED_WIN_PATH);
        }
    }
    text = scrub_windows_users_paths(&text, true, REDACTED_WIN_PATH_ESC);
    text = scrub_windows_users_paths(&text, false, REDACTED_WIN_PATH);

    let mut home_roots = Vec::new();
    for key in ["USERPROFILE", "HOME"] {
        if let Ok(val) = std::env::var(key) {
            home_roots.push(val);
        }
    }
    if let Some(hd) = dirs::home_dir() {
        home_roots.push(hd.to_string_lossy().into_owned());
    }
    for hr in home_roots {
        let base = hr.trim().trim_end_matches(['\\', '/']);
        if base.len() <= 3 {
            continue;
        }
        let mut variants = vec![
            base.replace('\\', r"\\"),
            base.to_string(),
            base.replace('\\', "/"),
        ];
        variants.sort_by_key(|v| std::cmp::Reverse(v.len()));
        variants.dedup();
        for variant in variants {
            if variant.len() > 3 {
                text = replace_ci_at_path_boundary(&text, &variant, "<REDACTED_USER_HOME>");
            }
        }
    }

    for key in ["USERNAME", "USER"] {
        if let Ok(raw) = std::env::var(key) {
            let u = raw.trim();
            if u.len() >= 2 {
                text = replace_user_env_segment(&text, u);
            }
        }
    }
    text
}

/// Redact bearer tokens, `FUSED_TOKEN` values, OS user paths, emails, SSNs, and SQL string literals.
#[must_use]
pub fn scrub_sensitive_text(text: &str, token: Option<&str>) -> String {
    if text.is_empty() {
        return String::new();
    }
    let s = fused_token_re().replace_all(text, REDACTED_TOKEN);
    let s = bearer_hex_re().replace_all(&s, REDACTED_TOKEN);
    let mut out = s.into_owned();
    if let Some(tok) = token.filter(|t| !t.is_empty()) {
        out = out.replace(tok, REDACTED_TOKEN);
    }
    if let Ok(env_tok) = std::env::var("FUSED_TOKEN") {
        if !env_tok.is_empty() {
            out = out.replace(&env_tok, REDACTED_TOKEN);
        }
    }
    out = scrub_env_home_paths(out);
    let out = bearer_literal_re().replace_all(&out, BEARER_TOKEN_SENTINEL);
    let out = bearer_any_re().replace_all(&out, "Bearer [REDACTED_TOKEN]");
    let out = email_re().replace_all(&out, "[REDACTED_EMAIL]");
    let out = ssn_re().replace_all(&out, "[REDACTED_PII]");
    let restored = out.replace(BEARER_TOKEN_SENTINEL, "Bearer token");
    scrub_sql_string_literals(&restored)
}

fn scrub_json_value(value: Value, token: Option<&str>) -> Value {
    match value {
        Value::String(s) => Value::String(scrub_sensitive_text(&s, token)),
        Value::Null | Value::Bool(_) | Value::Number(_) => value,
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|v| scrub_json_value(v, token))
                .collect(),
        ),
        Value::Object(map) => {
            let scrubbed: Map<String, Value> = map
                .into_iter()
                .map(|(k, v)| (k, scrub_json_value(v, token)))
                .collect();
            Value::Object(scrubbed)
        }
    }
}

/// Scrub a structured JSON log line while keeping only allow-listed metadata fields.
#[must_use]
pub fn scrub_json_log_line(line: &str, token: Option<&str>) -> String {
    let trimmed = line.trim();
    if trimmed.starts_with('{') {
        if let Ok(Value::Object(mut obj)) = serde_json::from_str::<Value>(trimmed) {
            let mut filtered = Map::new();
            for &key in JSON_LOG_ALLOWLIST {
                if let Some(val) = obj.remove(key) {
                    filtered.insert(key.to_string(), scrub_json_value(val, token));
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
    scrub_sensitive_text(line, token)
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
        file.read_to_end(&mut buf)?;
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

enum SnapshotOutcome {
    Reachable(String),
    Unreachable(String),
    TimedOut,
}

fn is_timeout_error(err: &ureq::Error) -> bool {
    match err {
        ureq::Error::Timeout(_) => true,
        ureq::Error::Io(io_err) => {
            matches!(
                io_err.kind(),
                io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
            )
        }
        _ => false,
    }
}

fn fetch_engine_snapshot(
    endpoint: &EngineEndpoint,
    token: Option<&str>,
    timeout: Duration,
) -> SnapshotOutcome {
    if timeout.is_zero() {
        return SnapshotOutcome::TimedOut;
    }
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .build()
        .new_agent();
    let url = format!(
        "http://127.0.0.1:{}/api/v1/system/diagnostics-snapshot",
        endpoint.port
    );
    let auth = format!("Bearer {}", token.unwrap_or(""));
    let mut resp = match agent.get(&url).header("Authorization", &auth).call() {
        Ok(r) => r,
        Err(err) if is_timeout_error(&err) => return SnapshotOutcome::TimedOut,
        Err(err) => {
            return SnapshotOutcome::Unreachable(scrub_sensitive_text(&err.to_string(), token));
        }
    };
    let raw = match resp.body_mut().read_to_string() {
        Ok(body) => body,
        Err(err) if is_timeout_error(&err) => return SnapshotOutcome::TimedOut,
        Err(err) => {
            return SnapshotOutcome::Unreachable(scrub_sensitive_text(&err.to_string(), token));
        }
    };
    let scrubbed = match serde_json::from_str::<Value>(&raw) {
        Ok(parsed) => {
            let cleaned = scrub_json_value(parsed, token);
            serde_json::to_string_pretty(&cleaned)
                .unwrap_or_else(|_| scrub_sensitive_text(&raw, token))
        }
        Err(_) => scrub_sensitive_text(&raw, token),
    };
    SnapshotOutcome::Reachable(scrubbed)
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
        let replace = match &best {
            None => true,
            Some((best_mtime, best_name, _)) => (&mtime, &name) > (best_mtime, best_name),
        };
        if replace {
            best = Some((mtime, name, path));
        }
    }
    best.map(|(_, _, path)| path)
}

fn dos_datetime_from_epoch(epoch_secs: u64) -> (u16, u16) {
    let dt = time::OffsetDateTime::from_unix_timestamp(i64::try_from(epoch_secs).unwrap_or(0))
        .unwrap_or(time::OffsetDateTime::UNIX_EPOCH);
    let yr = u16::try_from((dt.year().clamp(1980, 2107)) - 1980).unwrap_or(0);
    let mo = u16::from(u8::from(dt.month()));
    let dy = u16::from(dt.day());
    let hr = u16::from(dt.hour());
    let mn = u16::from(dt.minute());
    let sc = u16::from(dt.second() / 2);
    let dos_date = (yr << 9) | (mo << 5) | dy;
    let dos_time = (hr << 11) | (mn << 5) | sc;
    (dos_time, dos_date)
}

struct CentralDirEntry<'a> {
    name: &'a [u8],
    crc32: u32,
    compressed_len: u32,
    uncompressed_len: u32,
    local_header_offset: u32,
}

fn write_deflate_zip(
    output_path: &Path,
    entries: &[(String, Vec<u8>)],
    epoch_secs: u64,
) -> io::Result<()> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let (dos_time, dos_date) = dos_datetime_from_epoch(epoch_secs);
    let mut archive = Vec::new();
    let mut cd_entries = Vec::with_capacity(entries.len());

    for (name, data) in entries {
        let name_bytes = name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP entry name too long"))?;
        let uncomp_len = u32::try_from(data.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP entry too large"))?;
        let crc32 = crc32fast::hash(data);
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(data)?;
        let compressed = encoder.finish()?;
        let comp_len = u32::try_from(compressed.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "ZIP compressed entry too large")
        })?;
        let local_offset = u32::try_from(archive.len()).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "ZIP archive offset overflow")
        })?;

        archive.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
        archive.extend_from_slice(&20_u16.to_le_bytes()); // version needed: 2.0
        archive.extend_from_slice(&0x0800_u16.to_le_bytes()); // UTF-8 filename flag
        archive.extend_from_slice(&8_u16.to_le_bytes()); // Deflate
        archive.extend_from_slice(&dos_time.to_le_bytes());
        archive.extend_from_slice(&dos_date.to_le_bytes());
        archive.extend_from_slice(&crc32.to_le_bytes());
        archive.extend_from_slice(&comp_len.to_le_bytes());
        archive.extend_from_slice(&uncomp_len.to_le_bytes());
        archive.extend_from_slice(&name_len.to_le_bytes());
        archive.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        archive.extend_from_slice(name_bytes);
        archive.extend_from_slice(&compressed);

        cd_entries.push(CentralDirEntry {
            name: name_bytes,
            crc32,
            compressed_len: comp_len,
            uncompressed_len: uncomp_len,
            local_header_offset: local_offset,
        });
    }

    let cd_offset = u32::try_from(archive.len()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "ZIP central dir offset overflow",
        )
    })?;
    for entry in &cd_entries {
        let name_len = u16::try_from(entry.name.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP entry name too long"))?;
        archive.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
        archive.extend_from_slice(&20_u16.to_le_bytes()); // version made by
        archive.extend_from_slice(&20_u16.to_le_bytes()); // version needed
        archive.extend_from_slice(&0x0800_u16.to_le_bytes()); // UTF-8 flag
        archive.extend_from_slice(&8_u16.to_le_bytes()); // Deflate
        archive.extend_from_slice(&dos_time.to_le_bytes());
        archive.extend_from_slice(&dos_date.to_le_bytes());
        archive.extend_from_slice(&entry.crc32.to_le_bytes());
        archive.extend_from_slice(&entry.compressed_len.to_le_bytes());
        archive.extend_from_slice(&entry.uncompressed_len.to_le_bytes());
        archive.extend_from_slice(&name_len.to_le_bytes());
        archive.extend_from_slice(&0_u16.to_le_bytes()); // extra len
        archive.extend_from_slice(&0_u16.to_le_bytes()); // comment len
        archive.extend_from_slice(&0_u16.to_le_bytes()); // disk number start
        archive.extend_from_slice(&0_u16.to_le_bytes()); // internal attrs
        archive.extend_from_slice(&0_u32.to_le_bytes()); // external attrs
        archive.extend_from_slice(&entry.local_header_offset.to_le_bytes());
        archive.extend_from_slice(entry.name);
    }

    let cd_end = u32::try_from(archive.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP central dir size overflow"))?;
    let cd_size = cd_end - cd_offset;
    let entry_count = u16::try_from(cd_entries.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "ZIP too many entries"))?;

    archive.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
    archive.extend_from_slice(&0_u16.to_le_bytes()); // disk number
    archive.extend_from_slice(&0_u16.to_le_bytes()); // central dir start disk
    archive.extend_from_slice(&entry_count.to_le_bytes());
    archive.extend_from_slice(&entry_count.to_le_bytes());
    archive.extend_from_slice(&cd_size.to_le_bytes());
    archive.extend_from_slice(&cd_offset.to_le_bytes());
    archive.extend_from_slice(&0_u16.to_le_bytes()); // comment len

    fs::write(output_path, &archive)
}

/// Build a deflate-compressed, PII-redacted `.zip` diagnostic support bundle natively in Rust.
///
/// # Errors
/// Returns an error if `output_path` is not a valid `.zip` file path, the snapshot fetch times out,
/// or writing the archive fails.
pub fn build_diagnostics_bundle(
    output_path: &Path,
    logs_dir: &Path,
    endpoint: Option<&EngineEndpoint>,
) -> Result<PathBuf, SupervisorError> {
    build_diagnostics_bundle_with_timeout(output_path, logs_dir, endpoint, Duration::from_secs(15))
}

/// Build a `.zip` diagnostic support bundle natively in Rust with a configurable `timeout`.
///
/// # Errors
/// Returns an error if `output_path` is not a valid `.zip` file path, the loopback snapshot fetch
/// exceeds `timeout`, or writing the archive fails.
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
    let (engine_reachable, engine_error, snapshot) = match endpoint {
        None => (
            false,
            Some("Python engine endpoint not initialized".to_string()),
            None,
        ),
        Some(ep) => match fetch_engine_snapshot(ep, token, timeout) {
            SnapshotOutcome::Reachable(snap) => (true, None, Some(snap)),
            SnapshotOutcome::Unreachable(err) => (false, Some(err), None),
            SnapshotOutcome::TimedOut => {
                return Err(SupervisorError::DiagnosticsSubprocess(format!(
                    "Diagnostics bundle timed out after {timeout:?}"
                )));
            }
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
            let scrubbed = scrub_sensitive_text(&tail, token);
            entries.push((name.to_string_lossy().into_owned(), scrubbed.into_bytes()));
        }
    }

    let engine_log = logs_dir.join("fused_engine.log");
    if engine_log.is_file() {
        if let Ok(tail) = read_log_tail(&engine_log) {
            let scrubbed: String = tail
                .split('\n')
                .map(|line| scrub_json_log_line(line, token))
                .collect::<Vec<_>>()
                .join("\n");
            entries.push(("fused_engine.log".to_string(), scrubbed.into_bytes()));
        }
    }

    write_deflate_zip(output_path, &entries, epoch_seconds)?;
    Ok(output_path.to_path_buf())
}
