//! Zero-dependency byte-level BPE tokenizer library.

pub mod bpe;
pub mod byte_level;
pub mod json;
pub mod pretokenizer;
pub mod web;

use std::fmt;

pub use bpe::{BpeConfig, BpeTokenizer, EncodeStats, MergeRule, TokenPiece};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BpeError {
    InvalidConfig(String),
    UnknownTokenId(u32),
    JsonParse(String),
    Io(String),
}

impl fmt::Display for BpeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BpeError::InvalidConfig(s) => write!(f, "invalid config: {s}"),
            BpeError::UnknownTokenId(id) => write!(f, "unknown token id: {id}"),
            BpeError::JsonParse(s) => write!(f, "json parse error: {s}"),
            BpeError::Io(s) => write!(f, "io error: {s}"),
        }
    }
}

impl std::error::Error for BpeError {}
