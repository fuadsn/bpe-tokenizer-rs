//! Incremental Byte-Pair Encoding (BPE) trainer, rank-ordered encoder, and lossless decoder.

use std::collections::{HashMap, HashSet};

use crate::byte_level::bytes_to_display;
use crate::pretokenizer::pretokenize;
use crate::BpeError;

/// Configuration for training a byte-level BPE tokenizer.
#[derive(Debug, Clone)]
pub struct BpeConfig {
    /// Total target vocabulary size, including 256 base byte tokens and all special tokens.
    pub vocab_size: usize,
    /// Minimum pair occurrence count required to perform a merge.
    pub min_frequency: usize,
    /// Special tokens appended after merges (e.g. `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`).
    pub special_tokens: Vec<String>,
}

impl Default for BpeConfig {
    fn default() -> Self {
        Self {
            vocab_size: 512,
            min_frequency: 2,
            special_tokens: vec![
                "<|endoftext|>".to_string(),
                "<|im_start|>".to_string(),
                "<|im_end|>".to_string(),
            ],
        }
    }
}

/// A single BPE merge rule: `(left, right) -> merged`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeRule {
    pub left: u32,
    pub right: u32,
    pub merged: u32,
}

/// Detailed view of an encoded token for inspection and visualization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenPiece {
    pub id: u32,
    pub bytes: Vec<u8>,
    pub display: String,
    pub is_special: bool,
}

/// Compression statistics for a piece of text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EncodeStats {
    pub byte_len: usize,
    pub char_len: usize,
    pub token_count: usize,
    pub bytes_per_token: f64,
    pub chars_per_token: f64,
}

/// Trained byte-level BPE tokenizer.
#[derive(Debug, Clone)]
pub struct BpeTokenizer {
    /// Token ID -> raw byte sequence (for base 0..255, merged tokens, and special tokens).
    pub(crate) vocab: Vec<Vec<u8>>,
    /// Ordered merge rules in training priority order (index 0 = highest priority).
    pub(crate) merges: Vec<MergeRule>,
    /// Fast lookup: (left, right) -> (rank, merged_id).
    pub(crate) merge_ranks: HashMap<(u32, u32), (usize, u32)>,
    /// Special token literal -> token ID.
    pub(crate) special_to_id: HashMap<String, u32>,
    /// Token ID -> special token literal.
    pub(crate) id_to_special: HashMap<u32, String>,
    /// Special tokens sorted by descending byte length for longest-match splitting.
    pub(crate) special_sorted: Vec<(String, u32)>,
}

impl BpeTokenizer {
    /// Constructs a tokenizer from explicit merge rules and special tokens.
    pub fn from_parts(
        merges: Vec<MergeRule>,
        special_tokens: Vec<(String, u32)>,
    ) -> Result<Self, BpeError> {
        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        let mut merge_ranks = HashMap::with_capacity(merges.len());

        for (rank, rule) in merges.iter().enumerate() {
            let expected_id = vocab.len() as u32;
            if rule.merged != expected_id {
                return Err(BpeError::InvalidConfig(format!(
                    "merge rule {rank} has merged id {}, expected {expected_id}",
                    rule.merged
                )));
            }
            let left_bytes = vocab
                .get(rule.left as usize)
                .ok_or(BpeError::UnknownTokenId(rule.left))?;
            let right_bytes = vocab
                .get(rule.right as usize)
                .ok_or(BpeError::UnknownTokenId(rule.right))?;
            let mut combined = Vec::with_capacity(left_bytes.len() + right_bytes.len());
            combined.extend_from_slice(left_bytes);
            combined.extend_from_slice(right_bytes);
            vocab.push(combined);
            merge_ranks.insert((rule.left, rule.right), (rank, rule.merged));
        }

        let mut special_to_id = HashMap::with_capacity(special_tokens.len());
        let mut id_to_special = HashMap::with_capacity(special_tokens.len());
        let mut sorted_specials = special_tokens;
        sorted_specials.sort_by_key(|(_, id)| *id);

        for (tok, id) in &sorted_specials {
            if tok.is_empty() {
                return Err(BpeError::InvalidConfig(
                    "special token cannot be empty".to_string(),
                ));
            }
            let expected_id = vocab.len() as u32;
            if *id != expected_id {
                return Err(BpeError::InvalidConfig(format!(
                    "special token '{tok}' has id {id}, expected {expected_id}"
                )));
            }
            if special_to_id.contains_key(tok) {
                return Err(BpeError::InvalidConfig(format!(
                    "duplicate special token '{tok}'"
                )));
            }
            vocab.push(tok.as_bytes().to_vec());
            special_to_id.insert(tok.clone(), *id);
            id_to_special.insert(*id, tok.clone());
        }

        let mut special_sorted = sorted_specials;
        special_sorted.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        Ok(Self {
            vocab,
            merges,
            merge_ranks,
            special_to_id,
            id_to_special,
            special_sorted,
        })
    }

    /// Trains a byte-level BPE tokenizer on `corpus` using incremental pair-frequency updates.
    ///
    /// Tie-breaking is deterministic: highest frequency wins; on a tie, the
    /// lexicographically smallest `(left, right)` pair wins.
    pub fn train(corpus: &str, config: &BpeConfig) -> Result<Self, BpeError> {
        let mut dedup_specials = Vec::new();
        let mut seen = HashSet::new();
        for s in &config.special_tokens {
            if s.is_empty() {
                return Err(BpeError::InvalidConfig(
                    "special token cannot be empty".to_string(),
                ));
            }
            if seen.insert(s.clone()) {
                dedup_specials.push(s.clone());
            }
        }

        let min_vocab = 256 + dedup_specials.len();
        if config.vocab_size < min_vocab {
            return Err(BpeError::InvalidConfig(format!(
                "vocab_size ({}) must be at least 256 + special_tokens ({min_vocab})",
                config.vocab_size
            )));
        }
        let target_merges = config.vocab_size - min_vocab;

        // 1. Strip special tokens before pre-tokenization so merges never cross them
        let mut special_search = dedup_specials.clone();
        special_search.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));

        let mut word_counts: HashMap<Vec<u32>, usize> = HashMap::new();
        for span in split_around_specials(corpus, &special_search) {
            if let Span::Text(t) = span {
                for chunk in pretokenize(t) {
                    let ids: Vec<u32> = chunk.as_bytes().iter().map(|&b| b as u32).collect();
                    *word_counts.entry(ids).or_insert(0) += 1;
                }
            }
        }

        // Convert to indexed vectors for O(affected words) incremental updates
        let mut words: Vec<(Vec<u32>, usize)> = word_counts.into_iter().collect();
        // Sort deterministically (not required for correctness, aids debugging)
        words.sort_by(|a, b| a.0.cmp(&b.0));

        // 2. Build initial pair frequencies and inverted index: pair -> set of word indices
        let mut pair_counts: HashMap<(u32, u32), isize> = HashMap::new();
        let mut pair_to_words: HashMap<(u32, u32), HashSet<usize>> = HashMap::new();

        for (widx, (seq, count)) in words.iter().enumerate() {
            let c = *count as isize;
            for pair in seq.windows(2) {
                let p = (pair[0], pair[1]);
                *pair_counts.entry(p).or_insert(0) += c;
                pair_to_words.entry(p).or_default().insert(widx);
            }
        }

        let mut merges = Vec::with_capacity(target_merges);
        let mut next_id: u32 = 256;

        // 3. Iteratively pick best pair and incrementally update only affected words
        for _ in 0..target_merges {
            let mut best_pair: Option<(u32, u32)> = None;
            let mut best_freq: isize = 0;

            for (&pair, &freq) in &pair_counts {
                if freq < config.min_frequency as isize {
                    continue;
                }
                match best_pair {
                    None => {
                        best_pair = Some(pair);
                        best_freq = freq;
                    }
                    Some(cur) => {
                        if freq > best_freq || (freq == best_freq && pair < cur) {
                            best_pair = Some(pair);
                            best_freq = freq;
                        }
                    }
                }
            }

            let Some((a, b)) = best_pair else {
                break;
            };

            let merged_id = next_id;
            next_id += 1;
            merges.push(MergeRule {
                left: a,
                right: b,
                merged: merged_id,
            });

            let affected: Vec<usize> = pair_to_words
                .remove(&(a, b))
                .map(|s| s.into_iter().collect())
                .unwrap_or_default();
            pair_counts.remove(&(a, b));

            for widx in affected {
                let (seq, count) = &mut words[widx];
                let c = *count as isize;

                // Check if (a, b) is actually still present
                if !seq.windows(2).any(|w| w[0] == a && w[1] == b) {
                    continue;
                }

                // Subtract old adjacent pairs for this word
                for w in seq.windows(2) {
                    let p = (w[0], w[1]);
                    if p == (a, b) {
                        continue;
                    }
                    if let Some(entry) = pair_counts.get_mut(&p) {
                        *entry -= c;
                        if *entry <= 0 {
                            pair_counts.remove(&p);
                            pair_to_words.remove(&p);
                        }
                    }
                }

                // Perform merge in-place into new_seq
                let mut new_seq = Vec::with_capacity(seq.len());
                let mut i = 0;
                while i < seq.len() {
                    if i + 1 < seq.len() && seq[i] == a && seq[i + 1] == b {
                        new_seq.push(merged_id);
                        i += 2;
                    } else {
                        new_seq.push(seq[i]);
                        i += 1;
                    }
                }
                *seq = new_seq;

                // Add new adjacent pairs for this word
                for w in seq.windows(2) {
                    let p = (w[0], w[1]);
                    *pair_counts.entry(p).or_insert(0) += c;
                    pair_to_words.entry(p).or_default().insert(widx);
                }
            }
        }

        let mut special_pairs = Vec::with_capacity(dedup_specials.len());
        for tok in dedup_specials {
            special_pairs.push((tok, next_id));
            next_id += 1;
        }

        Self::from_parts(merges, special_pairs)
    }

    /// Total number of tokens in the vocabulary (base bytes + merges + special tokens).
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    /// Returns the ordered merge rules.
    pub fn merges(&self) -> &[MergeRule] {
        &self.merges
    }

    /// Returns the special tokens sorted by ID.
    pub fn special_tokens(&self) -> Vec<(String, u32)> {
        let mut out: Vec<(String, u32)> = self
            .special_to_id
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        out.sort_by_key(|(_, id)| *id);
        out
    }

    /// Returns the raw bytes for a token ID.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(|v| v.as_slice())
    }

    /// Returns the printable display string for a token ID.
    pub fn token_display(&self, id: u32) -> Option<String> {
        if let Some(special) = self.id_to_special.get(&id) {
            return Some(special.clone());
        }
        self.vocab.get(id as usize).map(|b| bytes_to_display(b))
    }

    /// Encodes a single pre-tokenized byte slice using rank-ordered BPE merges.
    pub fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        if bytes.is_empty() {
            return Vec::new();
        }
        if bytes.len() == 1 {
            return vec![bytes[0] as u32];
        }

        let mut ids: Vec<u32> = bytes.iter().map(|&b| b as u32).collect();
        loop {
            if ids.len() < 2 {
                break;
            }
            let mut best_rank = usize::MAX;
            let mut best_pair: Option<(u32, u32, u32)> = None;

            for w in ids.windows(2) {
                let p = (w[0], w[1]);
                if let Some(&(rank, merged)) = self.merge_ranks.get(&p) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = Some((p.0, p.1, merged));
                    }
                }
            }

            let Some((a, b, merged)) = best_pair else {
                break;
            };

            let mut next = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    next.push(merged);
                    i += 2;
                } else {
                    next.push(ids[i]);
                    i += 1;
                }
            }
            ids = next;
        }
        ids
    }

    /// Encodes `text` into token IDs, respecting special tokens and pre-tokenization.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut cache: HashMap<&str, Vec<u32>> = HashMap::new();

        let special_list: Vec<String> = self.special_sorted.iter().map(|(s, _)| s.clone()).collect();
        for span in split_around_specials(text, &special_list) {
            match span {
                Span::Special(s) => {
                    if let Some(&id) = self.special_to_id.get(s) {
                        out.push(id);
                    }
                }
                Span::Text(t) => {
                    for chunk in pretokenize(t) {
                        if let Some(cached) = cache.get(chunk) {
                            out.extend_from_slice(cached);
                        } else {
                            let ids = self.encode_bytes(chunk.as_bytes());
                            out.extend_from_slice(&ids);
                            cache.insert(chunk, ids);
                        }
                    }
                }
            }
        }
        out
    }

    /// Encodes `text` and returns rich `TokenPiece` records for each token.
    pub fn encode_with_pieces(&self, text: &str) -> Vec<TokenPiece> {
        self.encode(text)
            .into_iter()
            .map(|id| {
                let is_special = self.id_to_special.contains_key(&id);
                let bytes = self.vocab.get(id as usize).cloned().unwrap_or_default();
                let display = if is_special {
                    self.id_to_special[&id].clone()
                } else {
                    bytes_to_display(&bytes)
                };
                TokenPiece {
                    id,
                    bytes,
                    display,
                    is_special,
                }
            })
            .collect()
    }

    /// Decodes token IDs back into exact raw bytes.
    pub fn decode_bytes(&self, ids: &[u32]) -> Result<Vec<u8>, BpeError> {
        let mut out = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            let bytes = self
                .vocab
                .get(id as usize)
                .ok_or(BpeError::UnknownTokenId(id))?;
            out.extend_from_slice(bytes);
        }
        Ok(out)
    }

    /// Decodes token IDs into a UTF-8 `String` (exact for all valid UTF-8 inputs).
    pub fn decode(&self, ids: &[u32]) -> Result<String, BpeError> {
        let bytes = self.decode_bytes(ids)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Computes compression statistics for `text`.
    pub fn stats(&self, text: &str) -> EncodeStats {
        let ids = self.encode(text);
        let byte_len = text.len();
        let char_len = text.chars().count();
        let token_count = ids.len();
        let bytes_per_token = if token_count == 0 {
            0.0
        } else {
            byte_len as f64 / token_count as f64
        };
        let chars_per_token = if token_count == 0 {
            0.0
        } else {
            char_len as f64 / token_count as f64
        };
        EncodeStats {
            byte_len,
            char_len,
            token_count,
            bytes_per_token,
            chars_per_token,
        }
    }
}

enum Span<'a> {
    Text(&'a str),
    Special(&'a str),
}

/// Splits `text` around `specials` (assumed sorted longest-first).
fn split_around_specials<'a>(text: &'a str, specials: &[String]) -> Vec<Span<'a>> {
    if specials.is_empty() || text.is_empty() {
        return if text.is_empty() {
            Vec::new()
        } else {
            vec![Span::Text(text)]
        };
    }

    let mut spans = Vec::new();
    let mut start = 0;
    let mut i = 0;
    let bytes = text.as_bytes();

    while i < bytes.len() {
        let rest = &text[i..];
        let mut matched: Option<&str> = None;
        for sp in specials {
            if rest.starts_with(sp.as_str()) {
                matched = Some(sp.as_str());
                break;
            }
        }
        if let Some(sp) = matched {
            if i > start {
                spans.push(Span::Text(&text[start..i]));
            }
            spans.push(Span::Special(&text[i..i + sp.len()]));
            i += sp.len();
            start = i;
        } else {
            let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            i += ch_len;
        }
    }
    if start < text.len() {
        spans.push(Span::Text(&text[start..]));
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_train_encode_decode() {
        let corpus = "low low low low low lower lower widest widest widest newest newest newest newest newest newest";
        let cfg = BpeConfig {
            vocab_size: 270,
            min_frequency: 2,
            special_tokens: vec!["<|endoftext|>".to_string()],
        };
        let tok = BpeTokenizer::train(corpus, &cfg).unwrap();
        let ids = tok.encode("newest lower <|endoftext|> widest");
        let decoded = tok.decode(&ids).unwrap();
        assert_eq!(decoded, "newest lower <|endoftext|> widest");
        assert!(tok.merges().len() > 0);
    }
}
