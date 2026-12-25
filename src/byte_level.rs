//! Reversible GPT-2-style byte-to-Unicode printable mapping.
//!
//! Every raw byte `0..=255` maps bijectively to a printable Unicode scalar value
//! so control characters, newlines, and spaces can be inspected without ambiguity.

/// Returns a 256-entry lookup table mapping each byte value `0..=255` to a
/// unique printable Unicode `char`.
pub fn byte_to_unicode_table() -> [char; 256] {
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut table = ['\0'; 256];
    let mut extra: u32 = 256;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).expect("direct byte is valid scalar");
        } else {
            table[b] = char::from_u32(extra).expect("shifted scalar is valid");
            extra += 1;
        }
    }
    table
}

/// Encodes arbitrary bytes into their printable Unicode representation.
pub fn bytes_to_display(bytes: &[u8]) -> String {
    let table = byte_to_unicode_table();
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        out.push(table[b as usize]);
    }
    out
}

/// Decodes a string produced by `bytes_to_display` back into the original bytes.
pub fn display_to_bytes(s: &str) -> Option<Vec<u8>> {
    let table = byte_to_unicode_table();
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let pos = table.iter().position(|&c| c == ch)?;
        out.push(pos as u8);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn table_is_bijection_of_256_printable_chars() {
        let table = byte_to_unicode_table();
        let set: HashSet<char> = table.iter().copied().collect();
        assert_eq!(set.len(), 256);
        for &c in &table {
            assert!(!c.is_control());
            assert!(!c.is_whitespace());
        }
        let all: Vec<u8> = (0u8..=255u8).collect();
        let disp = bytes_to_display(&all);
        let back = display_to_bytes(&disp).expect("round-trip decode");
        assert_eq!(back, all);
    }
}
