//! SQL string literal (single-quoted, escaped, typed, and dollar-quoted) scanner for redaction.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

fn is_word_byte(byte: Option<u8>) -> bool {
    matches!(byte, Some(b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z' | b'_'))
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

fn is_adjacent_sql_keyword(bytes: &[u8], start: usize) -> bool {
    let end = bytes[start..]
        .iter()
        .position(|&b| !is_word_byte(Some(b)))
        .map_or(bytes.len(), |rel| start + rel);
    let tok = &bytes[start..end];
    [
        b"as".as_slice(),
        b"from",
        b"where",
        b"and",
        b"or",
        b"union",
        b"in",
        b"is",
        b"then",
        b"else",
        b"end",
    ]
    .iter()
    .any(|kw| tok.eq_ignore_ascii_case(kw))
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
                } else if first_nl.is_some()
                    && is_word_byte(bytes.get(i + 1).copied())
                    && !is_adjacent_sql_keyword(bytes, i + 1)
                {
                    return first_nl;
                } else {
                    return Some(i + 1);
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

pub(super) fn scrub_sql_string_literals(input: &str) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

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
            ("'abc'def", "'?'def"),
            (
                "SELECT 'Alice Secret PII'AS full_name",
                "SELECT '?'AS full_name",
            ),
            ("SELECT 'secret'FROM users", "SELECT '?'FROM users"),
            (
                "WHERE a = 'line1\nline2'AS full_name",
                "WHERE a = '?'AS full_name",
            ),
            ("SELECT E'secret\\'s'AS alias", "SELECT '?'AS alias"),
            ("SELECT ''AS empty", "SELECT '?'AS empty"),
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
}
