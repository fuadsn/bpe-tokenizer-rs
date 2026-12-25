use bpe_tokenizer_rs::byte_level::{bytes_to_display, display_to_bytes};
use bpe_tokenizer_rs::pretokenizer::pretokenize;
use bpe_tokenizer_rs::web::render_explorer_html;
use bpe_tokenizer_rs::{BpeConfig, BpeError, BpeTokenizer, MergeRule};

fn sample_corpus() -> String {
    include_str!("../examples/sample_corpus.txt").to_string()
}

#[test]
fn lossless_round_trip_ascii_utf8_emoji_cjk_empty() {
    let cfg = BpeConfig {
        vocab_size: 400,
        min_frequency: 2,
        special_tokens: vec![
            "<|endoftext|>".to_string(),
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
        ],
    };
    let tok = BpeTokenizer::train(&sample_corpus(), &cfg).unwrap();

    let cases = [
        "",
        " ",
        "\n\r\n\t  ",
        "Hello, world! Don't stop at 123456789.",
        "pub fn main() -> Result<(), Box<dyn std::error::Error>> { Ok(()) }",
        "日本語のテストと한국어와العربية",
        "Emojis: 🦀🚀🔥👨‍👩‍👧‍👦🏳️‍🌈👩🏽‍💻",
        "<|im_start|>user\nExplain BPE<|im_end|><|im_start|>assistant\nByte-level!<|im_end|><|endoftext|>",
    ];

    for case in cases {
        let ids = tok.encode(case);
        let decoded = tok.decode(&ids).unwrap();
        assert_eq!(decoded, case, "round-trip failed for: {case:?}");
    }
}

#[test]
fn lossless_round_trip_all_256_raw_bytes() {
    let cfg = BpeConfig {
        vocab_size: 320,
        min_frequency: 2,
        special_tokens: vec![],
    };
    let tok = BpeTokenizer::train(&sample_corpus(), &cfg).unwrap();
    let all_bytes: Vec<u8> = (0u8..=255u8).collect();
    let ids = tok.encode_bytes(&all_bytes);
    let back = tok.decode_bytes(&ids).unwrap();
    assert_eq!(back, all_bytes);
}

#[test]
fn special_tokens_are_atomic_and_longest_match_wins() {
    let cfg = BpeConfig {
        vocab_size: 300,
        min_frequency: 2,
        special_tokens: vec![
            "<|im|>".to_string(),
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
        ],
    };
    let tok = BpeTokenizer::train(&sample_corpus(), &cfg).unwrap();
    let specials: std::collections::HashMap<String, u32> =
        tok.special_tokens().into_iter().collect();

    let text = "<|im_start|>hi<|im|><|im_end|>";
    let ids = tok.encode(text);
    assert_eq!(ids[0], specials["<|im_start|>"]);
    assert_eq!(ids[ids.len() - 1], specials["<|im_end|>"]);
    assert!(ids.contains(&specials["<|im|>"]));
    assert_eq!(tok.decode(&ids).unwrap(), text);
}

#[test]
fn training_is_deterministic_with_lexicographic_tie_breaking() {
    // Two distinct pairs ("ab" and "cd") appear with identical frequency (5 each).
    // Deterministic tie-breaking must pick (b'a', b'b') before (b'c', b'd').
    let corpus = "ab\nab\nab\nab\nab\ncd\ncd\ncd\ncd\ncd";
    let cfg = BpeConfig {
        vocab_size: 258,
        min_frequency: 2,
        special_tokens: vec![],
    };
    let t1 = BpeTokenizer::train(corpus, &cfg).unwrap();
    let t2 = BpeTokenizer::train(corpus, &cfg).unwrap();
    assert_eq!(t1.merges(), t2.merges());
    assert_eq!(t1.merges().len(), 2);
    // Note: pretokenizer attaches leading space to words after the first, so " ab" and " cd"
    // each appear 4 times; first pair with max count 5 is (b'a', b'b') vs (b'c', b'd').
    assert_eq!(t1.merges()[0].left, b'a' as u32);
    assert_eq!(t1.merges()[0].right, b'b' as u32);
}

#[test]
fn encoder_respects_merge_rank_priority() {
    // Construct explicit merges where ('b', 'c') has higher priority (rank 0) than ('a', 'b') (rank 1).
    let merges = vec![
        MergeRule { left: b'b' as u32, right: b'c' as u32, merged: 256 },
        MergeRule { left: b'a' as u32, right: b'b' as u32, merged: 257 },
    ];
    let tok = BpeTokenizer::from_parts(merges, vec![]).unwrap();
    // Encoding "abc" must apply rank 0 ('b','c' -> 256) first, yielding [b'a', 256] instead of [257, b'c'].
    let ids = tok.encode_bytes(b"abc");
    assert_eq!(ids, vec![b'a' as u32, 256]);
    assert_eq!(tok.decode_bytes(&ids).unwrap(), b"abc");
}

#[test]
fn compression_ratio_improves_with_larger_vocab() {
    let corpus = sample_corpus();
    let mut prev_ratio = 0.0;
    for vocab_size in [260usize, 340, 512] {
        let cfg = BpeConfig {
            vocab_size,
            min_frequency: 2,
            special_tokens: vec!["<|endoftext|>".to_string()],
        };
        let tok = BpeTokenizer::train(&corpus, &cfg).unwrap();
        let stats = tok.stats(&corpus);
        assert!(
            stats.bytes_per_token > prev_ratio,
            "expected bytes/token at vocab {vocab_size} ({:.3}) > previous ({:.3})",
            stats.bytes_per_token,
            prev_ratio
        );
        prev_ratio = stats.bytes_per_token;
    }
    assert!(prev_ratio > 2.0, "expected >2.0 bytes/token at vocab 512, got {prev_ratio:.2}");
}

#[test]
fn json_persistence_round_trip_and_error_handling() {
    let cfg = BpeConfig {
        vocab_size: 350,
        min_frequency: 2,
        special_tokens: vec![
            "<|endoftext|>".to_string(),
            "<|im_start|>".to_string(),
            "<|im_end|>".to_string(),
        ],
    };
    let tok = BpeTokenizer::train(&sample_corpus(), &cfg).unwrap();
    let json = tok.to_json();
    let loaded = BpeTokenizer::from_json(&json).unwrap();

    assert_eq!(tok.vocab_size(), loaded.vocab_size());
    assert_eq!(tok.merges(), loaded.merges());
    assert_eq!(tok.special_tokens(), loaded.special_tokens());

    let probe = "<|im_start|>Byte-level BPE 🦀 2026<|im_end|>";
    assert_eq!(tok.encode(probe), loaded.encode(probe));
    assert_eq!(loaded.decode(&loaded.encode(probe)).unwrap(), probe);

    // Malformed JSON and invalid token IDs must fail cleanly
    assert!(matches!(
        BpeTokenizer::from_json("{not valid json"),
        Err(BpeError::JsonParse(_))
    ));
    assert!(matches!(
        BpeTokenizer::from_json("{\"version\": 99, \"merges\": []}"),
        Err(BpeError::JsonParse(_))
    ));
    assert!(matches!(
        loaded.decode(&[999_999]),
        Err(BpeError::UnknownTokenId(999_999))
    ));
}

#[test]
fn invalid_config_rejected() {
    let cfg = BpeConfig {
        vocab_size: 200,
        min_frequency: 2,
        special_tokens: vec![],
    };
    assert!(matches!(
        BpeTokenizer::train("hello", &cfg),
        Err(BpeError::InvalidConfig(_))
    ));
}

#[test]
fn pretokenizer_and_byte_display_invariants() {
    let text = "It's 2026: don't drop 123456 bytes!\n\t🦀";
    let chunks = pretokenize(text);
    assert_eq!(chunks.concat(), text);
    let disp = bytes_to_display(text.as_bytes());
    assert_eq!(display_to_bytes(&disp).unwrap(), text.as_bytes());
}

#[test]
fn offline_html_explorer_is_self_contained() {
    let cfg = BpeConfig {
        vocab_size: 320,
        min_frequency: 2,
        special_tokens: vec!["<|endoftext|>".to_string()],
    };
    let tok = BpeTokenizer::train(&sample_corpus(), &cfg).unwrap();
    let html = render_explorer_html(&tok);
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("id=\"bpe-model-data\""));
    assert!(html.contains("\"merges\": ["));
    assert!(!html.contains("http://"), "HTML must not contain external http:// URLs");
    assert!(!html.contains("https://"), "HTML must not contain external https:// URLs");
}
