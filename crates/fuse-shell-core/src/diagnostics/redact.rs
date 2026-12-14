//! PII, bearer token, OS user path, and SQL string literal redaction for diagnostics bundles.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use super::sql_redact::scrub_sql_string_literals;
use regex::Regex;
use serde_json::{Map, Value};
use std::collections::HashSet;
use std::sync::LazyLock;

const REDACTED_TOKEN: &str = "[REDACTED_TOKEN]";
const REDACTED_WIN_PATH: &str = r"C:\Users\<REDACTED_USER>";
const REDACTED_WIN_PATH_ESC: &str = r"C:\\Users\\<REDACTED_USER>";
const REDACTED_UNC_PATH: &str = r"\\<REDACTED_HOST>\Users\<REDACTED_USER>";
const REDACTED_UNC_PATH_ESC: &str = r"\\\\<REDACTED_HOST>\\Users\\<REDACTED_USER>";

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
        r#"(?i)(?:\\"|["'])?\bfused_token(?:\\"|["'])?\s*[:=]\s*(?:\\"(?:[^"\\\r\n]|\\\\\\\\|\\\\\\"|\\\\[^"\\\r\n]|\\[^"\\\r\n])*(?:\\")?|"(?:[^"\\\r\n]|\\[^\r\n])*"?|'(?:[^'\\\r\n]|\\[^\r\n])*'?|[^\s"',;)\]}\\]*)"#,
    )
    .expect("valid FUSED_TOKEN_RE")
});
static BEARER_ANY_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\bBearer\s+([A-Za-z0-9._\-~+/=]+)").expect("valid BEARER_ANY_RE")
});
static EMAIL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b").expect("valid EMAIL_RE")
});
static SSN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)\b(?:SSN[-_ ]?)?\d{3}-\d{2}-\d{4}\b").expect("valid SSN_RE"));
static WIN_USERS_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)(?P<prefix>[a-z]:|(?:\\\\\\\\|[\\/]{2})(?:\?(?:\\\\|[\\/])unc(?:\\\\|[\\/]))?[^\\/"'\t\r\n,;)\]}>: ]+(?:(?:\\\\|[\\/])[^\\/"'\t\r\n,;)\]}>: ]+)?)(?P<sep>\\\\users\\\\|[\\/]users[\\/])(?P<first>(?:<REDACTED_USER>)?[^\\/"'\t\r\n,;)\]}>: ]+|<REDACTED_USER>)(?P<extra>(?: [^\\/"'\t\r\n,;)\]}>: ]+){1,4})?"#,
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
        let (Some(full), Some(prefix), Some(sep), Some(first)) = (
            caps.get(0),
            caps.name("prefix"),
            caps.name("sep"),
            caps.name("first"),
        ) else {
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
        let is_unc = !prefix.as_str().ends_with(':');
        let is_esc = sep.as_str().starts_with(r"\\");
        if !use_extra && first.as_str() == "<REDACTED_USER>" {
            out.push_str(&input[full.start()..end]);
        } else {
            let repl = match (is_unc, is_esc) {
                (true, true) => REDACTED_UNC_PATH_ESC,
                (true, false) => REDACTED_UNC_PATH,
                (false, true) => REDACTED_WIN_PATH_ESC,
                (false, false) => REDACTED_WIN_PATH,
            };
            out.push_str(repl);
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

pub(super) struct ScrubContext {
    tokens: Vec<String>,
    userprofile_variants: Vec<(String, &'static str)>,
    home_variants: Vec<String>,
    user_res: Vec<Regex>,
}

impl ScrubContext {
    pub(super) fn from_env(token: Option<&str>) -> Self {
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

    pub(super) fn scrub_text(&self, text: &str) -> String {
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
        let out = BEARER_ANY_RE.replace_all(&out, |caps: &regex::Captures<'_>| {
            if caps
                .get(1)
                .is_some_and(|m| m.as_str().eq_ignore_ascii_case("token"))
            {
                caps.get(0).map_or("", |m| m.as_str()).to_string()
            } else {
                "Bearer [REDACTED_TOKEN]".to_string()
            }
        });
        let out = EMAIL_RE.replace_all(&out, "[REDACTED_EMAIL]");
        let out = SSN_RE.replace_all(&out, "[REDACTED_PII]");
        scrub_sql_string_literals(&out)
    }

    pub(super) fn scrub_json_value(&self, value: Value) -> Value {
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
                    .map(|(k, v)| {
                        if k.trim().eq_ignore_ascii_case("fused_token") {
                            (k, Value::String(REDACTED_TOKEN.to_string()))
                        } else {
                            (self.scrub_text(&k), self.scrub_json_value(v))
                        }
                    })
                    .collect(),
            ),
        }
    }

    pub(super) fn scrub_json_log_line(&self, line: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_scrub_paths_and_json_allowlist() {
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
    }

    #[test]
    fn f054_scrubs_json_object_keys_and_unc_user_paths() {
        let ctx = ScrubContext::from_env(Some("tok_secret_key"));
        let val = serde_json::json!({
            "alice@example.com": "ok",
            "C:\\Users\\AliceSmith\\data.csv": {
                "\\\\fileserver\\Users\\BobJones\\file.csv": "SELECT 'Secret PII'AS alias",
                "123-45-6789": "Bearer tok_secret_key"
            },
            "items": [{ "FUSED_TOKEN=tok_secret_key": "nested" }]
        });
        let scrubbed = ctx.scrub_json_value(val);
        let serialized = serde_json::to_string(&scrubbed).expect("serialize scrubbed json");
        for leaked in [
            "alice@example.com",
            "AliceSmith",
            "fileserver",
            "BobJones",
            "Secret PII",
            "123-45-6789",
            "tok_secret_key",
        ] {
            assert!(
                !serialized.contains(leaked),
                "expected {leaked:?} to be scrubbed from {serialized}"
            );
        }
        assert!(serialized.contains("[REDACTED_EMAIL]"));
        assert!(serialized.contains("[REDACTED_PII]"));
        assert!(serialized.contains("[REDACTED_TOKEN]"));
        assert!(serialized.contains("<REDACTED_USER>"));

        for raw_unc in [
            r"\\fileserver\Users\AliceSmith\Documents\secret.csv",
            r"\\\\fileserver\\Users\\AliceSmith\\secret.csv",
            "//fileserver/Users/AliceSmith/secret.csv",
            r"\\fileserver\c$\Users\Alice Smith\secret.csv",
            r"\\?\UNC\fileserver\Users\AliceSmith\secret.csv",
        ] {
            let once = scrub_windows_users_paths(raw_unc);
            assert!(!once.contains("fileserver"), "leaked host in {once}");
            assert!(!once.contains("Alice"), "leaked user in {once}");
            assert!(once.contains("<REDACTED_USER>"), "missing marker in {once}");
            assert_eq!(scrub_windows_users_paths(&once), once, "not idempotent");
        }
    }

    #[test]
    fn f003_scrubs_json_quoted_escaped_and_object_keyed_fused_token() {
        let cases = [
            (
                r#"{"FUSED_TOKEN": "super_secret_1", "keep": "ok"}"#,
                "super_secret_1",
                r#""keep": "ok""#,
            ),
            (
                r#"{"fused_token":"sec\"ret_2","keep":"ok"}"#,
                "ret_2",
                r#","keep":"ok""#,
            ),
            (
                r#"{\"FUSED_TOKEN\": \"esc_secret_3\", \"keep\": \"ok\"}"#,
                "esc_secret_3",
                r#"\"keep\": \"ok\""#,
            ),
            (
                r#"{\"FUSED_TOKEN\": \"esc\\\"mid_4\", \"keep\": \"ok\"}"#,
                "mid_4",
                r#"\"keep\": \"ok\""#,
            ),
            (
                r#"{\"FUSED_TOKEN\":\"tail_bs_5\\\\\",\"keep\":\"ok\"}"#,
                "tail_bs_5",
                r#",\"keep\":\"ok\""#,
            ),
            (
                r"{'FUSED_TOKEN': 'single_sec\'6', keep: ok}",
                "single_sec",
                ", keep: ok}",
            ),
            (
                "\"FUSED_TOKEN\": \"unterminated_7\nKEEP_LINE",
                "unterminated_7",
                "\nKEEP_LINE",
            ),
        ];
        for (idx, (raw, needle, expected_preserved)) in cases.into_iter().enumerate() {
            let scrubbed = scrub_sensitive_text(raw, None);
            assert!(
                !scrubbed.contains(needle),
                "redaction failed for case #{idx}"
            );
            assert!(
                scrubbed.contains(REDACTED_TOKEN),
                "missing redaction marker for case #{idx}"
            );
            assert!(
                scrubbed.contains(expected_preserved),
                "over-consumed {expected_preserved:?} for case #{idx}"
            );
        }

        // Structured JSON traversal must redact all value types under FUSED_TOKEN even with no env token.
        let ctx = ScrubContext {
            tokens: Vec::new(),
            userprofile_variants: Vec::new(),
            home_variants: Vec::new(),
            user_res: Vec::new(),
        };
        let val = serde_json::json!({
            "FUSED_TOKEN": "rotated_tok_alpha",
            " fused_token ": {"nested": "rotated_tok_beta", "n": 42},
            "Fused_Token": ["rotated_tok_gamma", 99, true],
            "nested": {
                "FUSED_TOKEN": 987_654,
                "other": "keep_me"
            }
        });
        let scrubbed = ctx.scrub_json_value(val);
        assert_eq!(
            scrubbed["FUSED_TOKEN"],
            Value::String(REDACTED_TOKEN.to_string())
        );
        assert_eq!(
            scrubbed[" fused_token "],
            Value::String(REDACTED_TOKEN.to_string())
        );
        assert_eq!(
            scrubbed["Fused_Token"],
            Value::String(REDACTED_TOKEN.to_string())
        );
        assert_eq!(
            scrubbed["nested"]["FUSED_TOKEN"],
            Value::String(REDACTED_TOKEN.to_string())
        );
        assert_eq!(
            scrubbed["nested"]["other"],
            Value::String("keep_me".to_string())
        );
    }

    #[test]
    fn f005_redacts_bearer_token_prefixed_credentials_and_preserves_prose() {
        for (idx, cred) in [
            "Bearer token.secret",
            "Bearer token-abc",
            "Bearer token_123",
            "Bearer token+1",
            "Bearer token/a",
            "Bearer token=1",
            "Bearer token~x",
            "bearer TOKEN.jwt.payload",
            "Bearer token.",
        ]
        .into_iter()
        .enumerate()
        {
            let scrubbed = scrub_sensitive_text(cred, None);
            assert_eq!(
                scrubbed, "Bearer [REDACTED_TOKEN]",
                "bearer case #{idx} was not redacted"
            );
        }

        assert_eq!(
            scrub_sensitive_text("Missing Bearer token in Authorization header", None),
            "Missing Bearer token in Authorization header"
        );
        assert_eq!(
            scrub_sensitive_text("Expected Bearer token, got Bearer token.secret", None),
            "Expected Bearer token, got Bearer [REDACTED_TOKEN]"
        );
        // Raw sentinel bytes must never be rewritten into "Bearer token".
        assert_eq!(
            scrub_sensitive_text("raw \x00BT\x00 marker", None),
            "raw \x00BT\x00 marker"
        );
    }
}
