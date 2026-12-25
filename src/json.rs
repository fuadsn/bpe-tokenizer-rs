//! Zero-dependency JSON serializer and parser for BPE tokenizer persistence.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::bpe::{BpeTokenizer, MergeRule};
use crate::BpeError;

#[derive(Debug, Clone, PartialEq)]
enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

/// Escapes a Rust string into a valid JSON string literal (including surrounding quotes).
pub fn escape_json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, BpeError> {
        self.skip_ws();
        let b = self
            .peek()
            .ok_or_else(|| BpeError::JsonParse("unexpected end of input".to_string()))?;
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonValue::String),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(BpeError::JsonParse(format!(
                "unexpected byte '{}' at offset {}",
                other as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, BpeError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(BpeError::JsonParse(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_number(&mut self) -> Result<JsonValue, BpeError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut has_digits = false;
        while let Some(b'0'..=b'9') = self.peek() {
            has_digits = true;
            self.pos += 1;
        }
        if !has_digits {
            return Err(BpeError::JsonParse(format!(
                "invalid number at offset {start}"
            )));
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| BpeError::JsonParse(e.to_string()))?;
        let n: f64 = slice
            .parse()
            .map_err(|e| BpeError::JsonParse(format!("bad number '{slice}': {e}")))?;
        Ok(JsonValue::Number(n))
    }

    fn parse_hex4(&mut self) -> Result<u16, BpeError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(BpeError::JsonParse("truncated \\u escape".to_string()));
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|e| BpeError::JsonParse(e.to_string()))?;
        let v = u16::from_str_radix(s, 16)
            .map_err(|e| BpeError::JsonParse(format!("invalid hex escape '{s}': {e}")))?;
        self.pos += 4;
        Ok(v)
    }

    fn parse_string(&mut self) -> Result<String, BpeError> {
        if self.peek() != Some(b'"') {
            return Err(BpeError::JsonParse(format!(
                "expected quote at offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    if self.pos >= self.bytes.len() {
                        return Err(BpeError::JsonParse("unterminated escape".to_string()));
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0C'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.pos + 2 > self.bytes.len()
                                    || self.bytes[self.pos] != b'\\'
                                    || self.bytes[self.pos + 1] != b'u'
                                {
                                    return Err(BpeError::JsonParse(
                                        "missing low surrogate".to_string(),
                                    ));
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(BpeError::JsonParse(
                                        "invalid low surrogate".to_string(),
                                    ));
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp).ok_or_else(|| {
                                    BpeError::JsonParse("invalid surrogate scalar".to_string())
                                })?;
                                out.push(ch);
                            } else {
                                let ch = char::from_u32(code as u32).ok_or_else(|| {
                                    BpeError::JsonParse("invalid unicode escape".to_string())
                                })?;
                                out.push(ch);
                            }
                        }
                        other => {
                            return Err(BpeError::JsonParse(format!(
                                "invalid escape '\\{}'",
                                other as char
                            )))
                        }
                    }
                }
                _ => {
                    let s = std::str::from_utf8(&self.bytes[self.pos..])
                        .map_err(|e| BpeError::JsonParse(e.to_string()))?;
                    let ch = s.chars().next().unwrap();
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(BpeError::JsonParse("unterminated string".to_string()))
    }

    fn parse_array(&mut self) -> Result<JsonValue, BpeError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(BpeError::JsonParse(format!(
                        "expected ',' or ']' at offset {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, BpeError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(BpeError::JsonParse(format!(
                    "expected ':' at offset {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(BpeError::JsonParse(format!(
                        "expected ',' or '}}' at offset {}",
                        self.pos
                    )))
                }
            }
        }
    }
}

fn as_u32(v: &JsonValue, field: &str) -> Result<u32, BpeError> {
    match v {
        JsonValue::Number(n) if *n >= 0.0 && n.fract() == 0.0 && *n <= u32::MAX as f64 => {
            Ok(*n as u32)
        }
        _ => Err(BpeError::JsonParse(format!(
            "expected non-negative integer for {field}"
        ))),
    }
}

impl BpeTokenizer {
    /// Serializes the trained tokenizer (version, vocab_size, merges, special_tokens) to JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\n");
        out.push_str("  \"version\": 1,\n");
        out.push_str(&format!("  \"vocab_size\": {},\n", self.vocab_size()));

        // Special tokens
        out.push_str("  \"special_tokens\": {");
        let specials = self.special_tokens();
        if !specials.is_empty() {
            out.push('\n');
            for (idx, (tok, id)) in specials.iter().enumerate() {
                let comma = if idx + 1 < specials.len() { "," } else { "" };
                out.push_str(&format!(
                    "    {}: {}{}\n",
                    escape_json_string(tok),
                    id,
                    comma
                ));
            }
            out.push_str("  ");
        }
        out.push_str("},\n");

        // Merges
        out.push_str("  \"merges\": [");
        if !self.merges.is_empty() {
            out.push('\n');
            for (idx, m) in self.merges.iter().enumerate() {
                let comma = if idx + 1 < self.merges.len() { "," } else { "" };
                out.push_str(&format!(
                    "    [{}, {}, {}]{}\n",
                    m.left, m.right, m.merged, comma
                ));
            }
            out.push_str("  ");
        }
        out.push_str("]\n");
        out.push_str("}\n");
        out
    }

    /// Deserializes a tokenizer from JSON produced by `to_json`.
    pub fn from_json(input: &str) -> Result<Self, BpeError> {
        let mut parser = Parser::new(input);
        let root = parser.parse_value()?;
        parser.skip_ws();
        if parser.pos != parser.bytes.len() {
            return Err(BpeError::JsonParse(format!(
                "trailing characters at offset {}",
                parser.pos
            )));
        }

        let obj = match root {
            JsonValue::Object(m) => m,
            _ => {
                return Err(BpeError::JsonParse(
                    "root JSON value must be an object".to_string(),
                ))
            }
        };

        let version = obj
            .get("version")
            .ok_or_else(|| BpeError::JsonParse("missing 'version'".to_string()))?;
        if as_u32(version, "version")? != 1 {
            return Err(BpeError::JsonParse(
                "unsupported tokenizer format version".to_string(),
            ));
        }

        let merges_val = obj
            .get("merges")
            .ok_or_else(|| BpeError::JsonParse("missing 'merges'".to_string()))?;
        let merges_arr = match merges_val {
            JsonValue::Array(a) => a,
            _ => return Err(BpeError::JsonParse("'merges' must be an array".to_string())),
        };

        let mut merges = Vec::with_capacity(merges_arr.len());
        for (idx, item) in merges_arr.iter().enumerate() {
            let triple = match item {
                JsonValue::Array(t) if t.len() == 3 => t,
                _ => {
                    return Err(BpeError::JsonParse(format!(
                        "merge entry {idx} must be a 3-element array"
                    )))
                }
            };
            merges.push(MergeRule {
                left: as_u32(&triple[0], "merge.left")?,
                right: as_u32(&triple[1], "merge.right")?,
                merged: as_u32(&triple[2], "merge.merged")?,
            });
        }

        let mut specials = Vec::new();
        if let Some(sp_val) = obj.get("special_tokens") {
            let sp_obj = match sp_val {
                JsonValue::Object(m) => m,
                _ => {
                    return Err(BpeError::JsonParse(
                        "'special_tokens' must be an object".to_string(),
                    ))
                }
            };
            for (k, v) in sp_obj {
                specials.push((k.clone(), as_u32(v, k)?));
            }
        }

        let tok = Self::from_parts(merges, specials)?;

        if let Some(vs_val) = obj.get("vocab_size") {
            let declared = as_u32(vs_val, "vocab_size")? as usize;
            if declared != tok.vocab_size() {
                return Err(BpeError::JsonParse(format!(
                    "vocab_size mismatch: declared {declared}, reconstructed {}",
                    tok.vocab_size()
                )));
            }
        }

        Ok(tok)
    }

    /// Saves the tokenizer JSON to a file.
    pub fn save_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), BpeError> {
        fs::write(path, self.to_json()).map_err(|e| BpeError::Io(e.to_string()))
    }

    /// Loads a tokenizer from a JSON file.
    pub fn load_from_file<P: AsRef<Path>>(path: P) -> Result<Self, BpeError> {
        let data = fs::read_to_string(path).map_err(|e| BpeError::Io(e.to_string()))?;
        Self::from_json(&data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::BpeConfig;

    #[test]
    fn json_round_trip_preserves_merges_and_specials() {
        let corpus = "fn main() { println!(\"hello world\"); } ".repeat(20);
        let cfg = BpeConfig {
            vocab_size: 290,
            min_frequency: 2,
            special_tokens: vec!["<|endoftext|>".to_string(), "<|im_start|>".to_string()],
        };
        let orig = BpeTokenizer::train(&corpus, &cfg).unwrap();
        let json = orig.to_json();
        let loaded = BpeTokenizer::from_json(&json).unwrap();
        assert_eq!(orig.vocab_size(), loaded.vocab_size());
        assert_eq!(orig.merges(), loaded.merges());
        assert_eq!(orig.special_tokens(), loaded.special_tokens());
        let sample = "<|im_start|>fn main() { println!(\"hello\"); }<|endoftext|>";
        assert_eq!(orig.encode(sample), loaded.encode(sample));
        assert_eq!(loaded.decode(&loaded.encode(sample)).unwrap(), sample);
    }
}
