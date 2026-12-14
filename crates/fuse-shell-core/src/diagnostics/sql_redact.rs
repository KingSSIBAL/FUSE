//! SQL string literal (single-quoted, escaped, typed, and dollar-quoted) scanner for redaction.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used)]

use std::collections::HashMap;

fn is_word_byte(byte: Option<u8>) -> bool {
    matches!(byte, Some(b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z' | b'_'))
}

fn scan_dollar_tag(bytes: &[u8], start: usize) -> Result<usize, usize> {
    if bytes.get(start) != Some(&b'$') {
        return Err((start + 1).min(bytes.len()));
    }
    let mut i = start + 1;
    let Some(&first) = bytes.get(i) else {
        return Err(bytes.len());
    };
    if first == b'$' {
        return Ok(i + 1);
    }
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return Err(i);
    }
    i += 1;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    if bytes.get(i) == Some(&b'$') {
        Ok(i + 1)
    } else {
        Err(i)
    }
}

fn match_dollar_tag(bytes: &[u8], start: usize) -> Option<usize> {
    scan_dollar_tag(bytes, start).ok()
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

fn is_sql_closing_punct(b: u8) -> bool {
    matches!(
        b,
        b',' | b')'
            | b']'
            | b'}'
            | b';'
            | b'+'
            | b'|'
            | b':'
            | b'.'
            | b'='
            | b'!'
            | b'<'
            | b'>'
            | b'-'
            | b'/'
            | b'*'
    )
}

fn is_sql_closing_keyword(bytes: &[u8], start: usize) -> bool {
    if is_adjacent_sql_keyword(bytes, start) {
        return true;
    }
    let end = bytes[start..]
        .iter()
        .position(|&b| !is_word_byte(Some(b)))
        .map_or(bytes.len(), |rel| start + rel);
    let tok = &bytes[start..end];
    [
        b"order".as_slice(),
        b"group",
        b"having",
        b"limit",
        b"offset",
        b"on",
        b"when",
        b"not",
        b"like",
        b"ilike",
        b"between",
        b"collate",
        b"escape",
        b"returning",
        b"except",
        b"intersect",
        b"using",
        b"join",
        b"left",
        b"right",
        b"inner",
        b"outer",
        b"cross",
        b"full",
    ]
    .iter()
    .any(|kw| tok.eq_ignore_ascii_case(kw))
}

fn is_e_prefix_before(bytes: &[u8], quote_pos: usize) -> bool {
    let Some(prev) = quote_pos.checked_sub(1).and_then(|p| bytes.get(p).copied()) else {
        return false;
    };
    matches!(prev, b'e' | b'E')
        && !is_word_byte(quote_pos.checked_sub(2).and_then(|p| bytes.get(p).copied()))
}

fn is_typed_prefix_before(bytes: &[u8], quote_pos: usize) -> bool {
    let Some(prev) = quote_pos.checked_sub(1).and_then(|p| bytes.get(p).copied()) else {
        return false;
    };
    matches!(prev, b'e' | b'E' | b'n' | b'N' | b'b' | b'B' | b'x' | b'X')
        && !is_word_byte(quote_pos.checked_sub(2).and_then(|p| bytes.get(p).copied()))
}

fn is_opening_position(bytes: &[u8], close_pos: usize) -> bool {
    let Some(prev) = close_pos.checked_sub(1).and_then(|p| bytes.get(p).copied()) else {
        return true;
    };
    if prev.is_ascii_whitespace() || matches!(prev, b'=' | b'(' | b',' | b'[' | b':') {
        return true;
    }
    bytes.get(close_pos) == Some(&b'\'') && is_typed_prefix_before(bytes, close_pos)
}

fn is_valid_sql_closing_follower(bytes: &[u8], after_pos: usize) -> bool {
    let Some(&b) = bytes.get(after_pos) else {
        return true;
    };
    if matches!(b, b'\r' | b'\n') || is_sql_closing_punct(b) {
        return true;
    }
    if matches!(b, b' ' | b'\t') {
        let mut j = after_pos + 1;
        while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
            j += 1;
        }
        let Some(&next) = bytes.get(j) else {
            return true;
        };
        return matches!(next, b'\r' | b'\n')
            || is_sql_closing_punct(next)
            || is_sql_closing_keyword(bytes, j);
    }
    false
}

fn should_reject_cross_newline_close(
    bytes: &[u8],
    close_pos: usize,
    after_close: usize,
    remaining_on_line: usize,
) -> bool {
    if remaining_on_line % 2 == 1 {
        return true;
    }
    if is_word_byte(bytes.get(after_close).copied()) && !is_adjacent_sql_keyword(bytes, after_close)
    {
        return true;
    }
    is_opening_position(bytes, close_pos) && !is_valid_sql_closing_follower(bytes, after_close)
}

fn count_remaining_single_quotes_on_line(bytes: &[u8], close_pos: usize, line_end: usize) -> usize {
    let mut count = 0usize;
    let mut allow_bs = is_e_prefix_before(bytes, close_pos);
    let mut j = close_pos + 1;
    while j < line_end {
        match bytes[j] {
            b'\\' if allow_bs => {
                j = (j + 2).min(line_end);
            }
            b'\\'
                if j + 1 < line_end
                    && bytes[j + 1] == b'\''
                    && is_word_byte(bytes.get(j + 2).copied()) =>
            {
                j += 2;
            }
            b'\'' => {
                if j + 1 < line_end && bytes[j + 1] == b'\'' {
                    j += 2;
                } else if is_word_byte(j.checked_sub(1).and_then(|p| bytes.get(p).copied()))
                    && is_word_byte(bytes.get(j + 1).copied())
                    && !is_typed_prefix_before(bytes, j)
                    && !is_adjacent_sql_keyword(bytes, j + 1)
                {
                    j += 1;
                } else {
                    allow_bs = !allow_bs && is_e_prefix_before(bytes, j);
                    count += 1;
                    j += 1;
                }
            }
            _ => j += 1,
        }
    }
    count
}

fn scan_single_quote(
    bytes: &[u8],
    quote_pos: usize,
    allow_backslash: bool,
    unclosed_from: &mut Option<usize>,
) -> usize {
    if unclosed_from.is_some_and(|pos| quote_pos >= pos) {
        return line_end_from(bytes, quote_pos + 1);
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
                } else if let Some(nl) = first_nl {
                    let line_end = line_end_from(bytes, i + 1);
                    let remaining = count_remaining_single_quotes_on_line(bytes, i, line_end);
                    if should_reject_cross_newline_close(bytes, i, i + 1, remaining) {
                        return nl;
                    }
                    return i + 1;
                } else {
                    return i + 1;
                }
            }
            _ => i += 1,
        }
    }
    // Redact EOF-truncated SQL literals to end-of-line in O(N) without swallowing later log lines.
    *unclosed_from = Some(quote_pos);
    first_nl.unwrap_or(bytes.len())
}

struct DollarTagIndex<'a> {
    tags: HashMap<&'a [u8], (Vec<usize>, usize)>,
    newlines: Vec<usize>,
}

impl<'a> DollarTagIndex<'a> {
    fn build(bytes: &'a [u8]) -> Self {
        let mut tags: HashMap<&'a [u8], (Vec<usize>, usize)> = HashMap::new();
        let mut newlines = Vec::new();
        let mut pos = 0;
        while pos < bytes.len() {
            match bytes[pos] {
                b'\r' | b'\n' => {
                    newlines.push(pos);
                    pos += 1;
                }
                b'$' => match scan_dollar_tag(bytes, pos) {
                    Ok(end) => {
                        tags.entry(&bytes[pos..end])
                            .or_insert_with(|| (Vec::new(), 0))
                            .0
                            .push(pos);
                        pos = end - 1;
                    }
                    Err(next) => {
                        pos = next;
                    }
                },
                _ => pos += 1,
            }
        }
        Self { tags, newlines }
    }
}

fn line_end_in(newlines: &[usize], start: usize, len: usize) -> usize {
    let idx = newlines.partition_point(|&nl| nl < start);
    newlines.get(idx).copied().unwrap_or(len)
}

fn consume_dollar_quote<'a>(
    bytes: &'a [u8],
    idx: usize,
    dollar_index: &mut Option<DollarTagIndex<'a>>,
) -> Option<usize> {
    let tag_end = match_dollar_tag(bytes, idx)?;
    let tag = &bytes[idx..tag_end];
    let index = dollar_index.get_or_insert_with(|| DollarTagIndex::build(bytes));
    let first_nl = line_end_in(&index.newlines, tag_end, bytes.len());
    let Some((positions, cursor)) = index.tags.get_mut(tag) else {
        return Some(first_nl);
    };
    while *cursor < positions.len() && positions[*cursor] < tag_end {
        *cursor += 1;
    }
    let Some(&close_pos) = positions.get(*cursor) else {
        return Some(first_nl);
    };
    let after_close = close_pos + tag.len();
    if close_pos < first_nl {
        return Some(after_close);
    }
    let close_line_end = line_end_in(&index.newlines, after_close, bytes.len());
    let mut remaining = 0usize;
    let mut min_next = after_close;
    let mut k = *cursor + 1;
    while k < positions.len() {
        let p = positions[k];
        if p >= close_line_end {
            break;
        }
        if p >= min_next {
            remaining += 1;
            min_next = p + tag.len();
        }
        k += 1;
    }
    if should_reject_cross_newline_close(bytes, close_pos, after_close, remaining) {
        Some(first_nl)
    } else {
        Some(after_close)
    }
}

fn try_consume_sql_literal<'a>(
    bytes: &'a [u8],
    idx: usize,
    unclosed_sq_from: &mut Option<usize>,
    dollar_index: &mut Option<DollarTagIndex<'a>>,
) -> Option<usize> {
    let prev = idx.checked_sub(1).and_then(|p| bytes.get(p).copied());
    match bytes[idx] {
        b'e' | b'E' if !is_word_byte(prev) && bytes.get(idx + 1) == Some(&b'\'') => {
            Some(scan_single_quote(bytes, idx + 1, true, unclosed_sq_from))
        }
        b'n' | b'N' | b'b' | b'B' | b'x' | b'X'
            if !is_word_byte(prev) && bytes.get(idx + 1) == Some(&b'\'') =>
        {
            Some(scan_single_quote(bytes, idx + 1, false, unclosed_sq_from))
        }
        b'\'' if !is_word_byte(prev) => {
            Some(scan_single_quote(bytes, idx, false, unclosed_sq_from))
        }
        b'$' => consume_dollar_quote(bytes, idx, dollar_index),
        _ => None,
    }
}

pub(super) fn scrub_sql_string_literals(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut last = 0;
    let mut idx = 0;
    let mut unclosed_sq_from = None;
    let mut dollar_index = None;
    while idx < bytes.len() {
        if let Some(end) =
            try_consume_sql_literal(bytes, idx, &mut unclosed_sq_from, &mut dollar_index)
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
    use std::time::{Duration, Instant};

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
            ("a $$unclosed\nb $$closed$$ c", "a '?'\nb '?' c"),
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
    fn f019_prevents_cross_newline_quote_parity_inversion_leaks() {
        let cases = [
            // Single-quote parity inversion cases
            ("a 'unclosed\nb ' secret PII'", "a '?'\nb '?'"),
            ("a 'unclosed\nb 'AS secret'", "a '?'\nb '?'"),
            ("a 'unclosed\nb 'AS unclosed_secret", "a '?'\nb '?'"),
            ("a 'unclosed\nb 'also_unclosed", "a '?'\nb '?'"),
            ("a 'unclosed\nb 'x' AND c = 'y'", "a '?'\nb '?' AND c = '?'"),
            ("a 'unclosed\nb E'O\\'Brien'", "a '?'\nb '?'"),
            ("a 'unclosed\nb 'secret'AS alias", "a '?'\nb '?'AS alias"),
            ("a 'unclosed\n' secret pii", "a '?'\n'?'"),
            // Even remaining_on_line (>= 2) must still enforce word-follower & opening-position guards
            (
                "a 'unclosed\nb 'secret PII' c 'unclosed2",
                "a '?'\nb '?' c '?'",
            ),
            (
                "a 'unclosed\nb ' secret PII' c 'unclosed2",
                "a '?'\nb '?' c '?'",
            ),
            (
                "a $$unclosed\nb $$secret PII$$ c $$unclosed2",
                "a '?'\nb '?' c '?'",
            ),
            (
                "a 'unclosed\nINFO: 'secret PII' and users' data",
                "a '?'\nINFO: '?' and users' data",
            ),
            (
                "a 'unclosed\nINFO: don't touch 'secret'",
                "a '?'\nINFO: don't touch '?'",
            ),
            // Dollar-quote parity inversion cases
            ("a $$unclosed\nb $$closed$$ c", "a '?'\nb '?' c"),
            ("a $$unclosed\nb $$$$ c", "a '?'\nb '?' c"),
            ("a $$unclosed\nb $$ secret PII$$", "a '?'\nb '?'"),
            ("a $$unclosed\nb $$ also unclosed", "a '?'\nb '?'"),
            ("a $$unclosed\nb $$also_unclosed", "a '?'\nb '?'"),
            (
                "a $tag$unclosed\nb $tag$secret PII$tag$ c",
                "a '?'\nb '?' c",
            ),
            // Legitimate multi-line literals still collapse cleanly
            ("WHERE a = 'line1\n' AND x = 1", "WHERE a = '?' AND x = 1"),
            (
                "WHERE a = 'line1\n' AND b = 'ok'",
                "WHERE a = '?' AND b = '?'",
            ),
            (
                "WHERE a = 'line1\nline2' AND E'foo\\' bar'",
                "WHERE a = '?' AND '?'",
            ),
            (
                "WHERE a = $$line1\nline2$$ AND b = $$ok$$",
                "WHERE a = '?' AND b = '?'",
            ),
            ("WHERE a = $$line1\n$$\nSELECT 1", "WHERE a = '?'\nSELECT 1"),
            ("$foo$secret$a$foo$", "'?'"),
        ];
        for (raw, expected) in cases {
            assert_eq!(scrub_sql_string_literals(raw), expected, "raw={raw:?}");
        }
    }

    #[test]
    fn f020_dollar_tag_redaction_scales_linearly_on_many_distinct_unclosed_tags() {
        use std::fmt::Write as _;

        let count = 5_000usize;
        let mut input = String::with_capacity(count * 32);
        for i in 0..count {
            let _ = writeln!(input, "row {i} $t{i}$secret_value_{i}");
        }
        let start = Instant::now();
        let scrubbed = scrub_sql_string_literals(&input);
        let elapsed = start.elapsed();

        assert!(
            elapsed < Duration::from_secs(1),
            "expected linear-time dollar-tag scan (<1s for {count} distinct unclosed tags), took {elapsed:?}"
        );
        assert!(!scrubbed.contains("secret_value_"));
        assert!(scrubbed.starts_with("row 0 '?'\n"));
        assert!(scrubbed.ends_with(&format!("row {} '?'\n", count - 1)));
    }

    #[test]
    fn sql_redact_helpers_and_cross_newline_boundary_conditions() {
        assert_eq!(scan_dollar_tag(b"abc", 2), Err(3));
        assert_eq!(line_end_in(&[5, 10], 5, 15), 5);
        assert_eq!(line_end_in(&[5, 10], 6, 15), 10);

        assert!(is_sql_closing_punct(b','));
        assert!(!is_sql_closing_punct(b'a'));

        assert!(is_e_prefix_before(b" E'x'", 2));
        assert!(!is_e_prefix_before(b"AE'x'", 2));
        assert!(!is_e_prefix_before(b" 'x'", 1));
        assert!(!is_e_prefix_before(b"'x'", 0));

        assert!(is_opening_position(b"E'x'", 1));
        assert!(is_opening_position(b"N'x'", 1));
        assert!(!is_opening_position(b"AE'x'", 2));
        assert!(!is_opening_position(b"E$$x$$", 1));
        assert!(!is_opening_position(b"a'x'", 1));

        // Non-adjacent closing keywords, punctuation, and multi-space followers
        assert_eq!(
            scrub_sql_string_literals("WHERE a = 'line1\n'   ORDER BY 1"),
            "WHERE a = '?'   ORDER BY 1"
        );
        assert_eq!(
            scrub_sql_string_literals("WHERE a = 'line1\n', b = 1"),
            "WHERE a = '?', b = 1"
        );
        assert_eq!(
            scrub_sql_string_literals("WHERE a = 'line1\n'   , b = 1"),
            "WHERE a = '?'   , b = 1"
        );
        assert_eq!(
            scrub_sql_string_literals("WHERE a = 'line1\n'   \nSELECT 1"),
            "WHERE a = '?'   \nSELECT 1"
        );
        assert_eq!(
            scrub_sql_string_literals("a 'unclosed\n'   secret_pii"),
            "a '?'\n'?'"
        );

        // Cross-newline parity rejection solely via odd remaining_on_line (non-opening + valid follower)
        assert_eq!(
            scrub_sql_string_literals("a 'unclosed\nfoo' AND 'unclosed2"),
            "a '?'\nfoo' AND '?'"
        );
        assert_eq!(
            scrub_sql_string_literals("a 'unclosed\n' AND 'unclosed2"),
            "a '?'\n'?'unclosed2"
        );

        // Doubled quote '' at index > 2 kills += 2 vs *= 2
        assert_eq!(
            scrub_sql_string_literals("WHERE name = 'O''Brien'"),
            "WHERE name = '?'"
        );

        // Overlapping dollar tags ($a$ shares trailing $ with closing $b$)
        assert_eq!(
            scrub_sql_string_literals("SELECT $b$hello$a$b$ tail"),
            "SELECT '?' tail"
        );

        // Cross-newline dollar-quote remaining count, close_line_end break, and overlap skip
        assert_eq!(
            scrub_sql_string_literals("a $$unclosed\nfoo$$ AND $$unclosed2\n$$bar$$"),
            "a '?'\nfoo'?'unclosed2\n'?'"
        );
        assert_eq!(
            scrub_sql_string_literals("a $$unclosed\nfoo$$$, x"),
            "a '?'$, x"
        );
        assert_eq!(
            scrub_sql_string_literals("a $$unclosed\nfoo$$ AND $$ok$$ AND $$unclosed2\n$$z$$"),
            "a '?'\nfoo'?'ok'?'unclosed2\n'?'"
        );
    }

    #[test]
    fn count_remaining_single_quotes_and_unclosed_cache_boundaries() {
        // Direct count_remaining_single_quotes_on_line cases (E-escape, \'word, '', apostrophe, toggle)
        let cases: &[(&[u8], usize, usize)] = &[
            (b"x' a 'b' c", 1, 2),
            (b"   E'abc\\'x'", 4, 1),
            (b"   E'abc\\", 4, 0),
            (b" 'O\\'Brien'", 1, 1),
            (b" 'path\\' ", 1, 1),
            (b" 'end\\", 1, 0),
            (b" 'ab''cd'", 1, 1),
            (b" 'a' don't", 1, 1),
            (b" 'a' x'AS foo", 1, 2),
            (b"x' AND E'a\\'b'", 1, 2),
            (b" E'a' E'b\\'c'", 2, 3),
            (b"x' E'a\\'b' E'c\\'d'", 1, 4),
        ];
        for &(raw, close_pos, expected) in cases {
            assert_eq!(
                count_remaining_single_quotes_on_line(raw, close_pos, raw.len()),
                expected,
                "raw={:?}",
                String::from_utf8_lossy(raw),
            );
        }

        // Direct scan_single_quote unclosed_from cache behavior
        let mut cached_unclosed = Some(5);
        assert_eq!(
            scan_single_quote(b"0123456789'abc\ndef", 10, false, &mut cached_unclosed),
            14
        );
        let mut cached_later = Some(10);
        assert_eq!(
            scan_single_quote(b"01'a\nb'", 2, false, &mut cached_later),
            7
        );
    }
}
