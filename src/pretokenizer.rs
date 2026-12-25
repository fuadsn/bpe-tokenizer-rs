//! Zero-dependency UTF-8 pre-tokenizer.
//!
//! Splits input text into contiguous slices covering the entire string without
//! loss: contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`),
//! optional-leading-space words, digit runs (up to 3 digits per chunk, matching
//! modern LLM tokenizers), whitespace runs, and punctuation runs.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Letter,
    Digit,
    Whitespace,
    Other,
}

fn classify(c: char) -> CharClass {
    if c.is_alphabetic() {
        CharClass::Letter
    } else if c.is_ascii_digit() || c.is_numeric() {
        CharClass::Digit
    } else if c.is_whitespace() {
        CharClass::Whitespace
    } else {
        CharClass::Other
    }
}

/// Checks for common English contractions starting at `s` (case-insensitive).
/// Returns the byte length of the contraction if matched.
fn match_contraction(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'\'') {
        return None;
    }
    let rest = &s[1..];
    let lower: String = rest.chars().take(2).flat_map(|c| c.to_lowercase()).collect();
    for two in ["re", "ve", "ll"] {
        if lower == two {
            let len = 1 + rest.chars().take(2).map(|c| c.len_utf8()).sum::<usize>();
            return Some(len);
        }
    }
    if let Some(first) = rest.chars().next() {
        let lo: String = first.to_lowercase().collect();
        if matches!(lo.as_str(), "s" | "t" | "m" | "d") {
            return Some(1 + first.len_utf8());
        }
    }
    None
}

/// Splits `text` into non-empty pre-token slices whose concatenation equals `text`.
pub fn pretokenize(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut i = 0;
    let n = text.len();

    while i < n {
        let rem = &text[i..];

        // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
        if let Some(clen) = match_contraction(rem) {
            chunks.push(&text[i..i + clen]);
            i += clen;
            continue;
        }

        let first = rem.chars().next().unwrap();

        // 2. Newline runs kept together (\r\n or repeated \n)
        if first == '\n' || first == '\r' {
            let mut end = i + first.len_utf8();
            while end < n {
                let c = text[end..].chars().next().unwrap();
                if c == '\n' || c == '\r' {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[i..end]);
            i = end;
            continue;
        }

        // 3. Single leading ASCII space attached to a following letter/punctuation chunk
        if first == ' ' {
            let after_space = i + 1;
            if after_space < n {
                let next_c = text[after_space..].chars().next().unwrap();
                match classify(next_c) {
                    CharClass::Letter => {
                        let mut end = after_space + next_c.len_utf8();
                        while end < n {
                            let c = text[end..].chars().next().unwrap();
                            if classify(c) == CharClass::Letter {
                                end += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        chunks.push(&text[i..end]);
                        i = end;
                        continue;
                    }
                    CharClass::Other if next_c != '\'' => {
                        let mut end = after_space + next_c.len_utf8();
                        while end < n {
                            let c = text[end..].chars().next().unwrap();
                            if classify(c) == CharClass::Other && c != '\'' {
                                end += c.len_utf8();
                            } else {
                                break;
                            }
                        }
                        chunks.push(&text[i..end]);
                        i = end;
                        continue;
                    }
                    _ => {}
                }
            }
        }

        // 4. General class runs
        match classify(first) {
            CharClass::Letter => {
                let mut end = i + first.len_utf8();
                while end < n {
                    let c = text[end..].chars().next().unwrap();
                    if classify(c) == CharClass::Letter {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                chunks.push(&text[i..end]);
                i = end;
            }
            CharClass::Digit => {
                // Chunk numbers in groups of up to 3 digits so BPE doesn't memorize arbitrary integers
                let mut end = i + first.len_utf8();
                let mut count = 1;
                while end < n && count < 3 {
                    let c = text[end..].chars().next().unwrap();
                    if classify(c) == CharClass::Digit {
                        end += c.len_utf8();
                        count += 1;
                    } else {
                        break;
                    }
                }
                chunks.push(&text[i..end]);
                i = end;
            }
            CharClass::Whitespace => {
                // Horizontal whitespace run, stopping before newlines or before a single space
                // that can attach to the next word.
                let mut end = i + first.len_utf8();
                while end < n {
                    let c = text[end..].chars().next().unwrap();
                    if c == '\n' || c == '\r' || classify(c) != CharClass::Whitespace {
                        break;
                    }
                    // If this is the last space before a letter, leave it to attach to that word.
                    if c == ' ' {
                        let next_pos = end + 1;
                        if next_pos < n {
                            let peek = text[next_pos..].chars().next().unwrap();
                            if classify(peek) == CharClass::Letter {
                                break;
                            }
                        }
                    }
                    end += c.len_utf8();
                }
                chunks.push(&text[i..end]);
                i = end;
            }
            CharClass::Other => {
                let mut end = i + first.len_utf8();
                if first != '\'' {
                    while end < n {
                        let c = text[end..].chars().next().unwrap();
                        if classify(c) == CharClass::Other && c != '\'' {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                chunks.push(&text[i..end]);
                i = end;
            }
        }
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lossless_concat_across_scripts() {
        let samples = [
            "",
            "Hello, world! It's 2026 — we're testing 1234567.",
            "   indented   code(x, y) -> Result<(), Error>\n\treturn Ok(());",
            "Rust 🦀 + BPE = 日本語と한국어!",
        ];
        for s in samples {
            let parts = pretokenize(s);
            let joined: String = parts.concat();
            assert_eq!(joined, s);
        }
    }

    #[test]
    fn splits_contractions_and_numbers() {
        let parts = pretokenize("don't count 12345");
        assert!(parts.contains(&"'t"));
        assert!(parts.contains(&"123"));
        assert!(parts.contains(&"45"));
    }
}
