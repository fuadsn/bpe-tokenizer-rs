# bpe-tokenizer-rs

A zero-dependency byte-level Byte-Pair Encoding (BPE) tokenizer trainer, encoder, decoder, CLI, and offline HTML5 token explorer written in pure Rust.

## Features

- **Zero third-party crates** (`[dependencies]` is empty).
- **Reversible byte-level alphabet**: 256 base byte tokens mapped bijectively to printable Unicode characters for inspection, guaranteeing lossless round-trips on arbitrary UTF-8, emojis, CJK, and raw binary bytes without `<unk>`.
- **Zero-regex pre-tokenizer**: splits text losslessly into words (with optional leading space), English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`), 3-digit number chunks, whitespace runs, and punctuation runs.
- **Incremental BPE trainer**: maintains a pair-frequency map and inverted word index so each merge only updates affected chunks, with deterministic tie-breaking (highest frequency, then lexicographically smallest `(left, right)` pair).
- **Custom special tokens**: longest-match atomic handling for tokens such as `<|endoftext|>`, `<|im_start|>`, and `<|im_end|>`.
- **Hand-written JSON persistence**: zero-dependency serializer and recursive-descent parser for saving and loading trained models.
- **Standalone offline HTML5 explorer**: embeds a trained model in a single self-contained HTML file (no external URLs) with live color-coded token chips, IDs, hex bytes, and bytes/token metrics.

## Build & Test

```bash
cargo test --offline
cargo test --release --offline
```

## CLI Usage

```bash
# Train a 512-token model on the bundled sample corpus
cargo run --release -- train \
  --input examples/sample_corpus.txt \
  --vocab-size 512 \
  --output model.json

# Encode text (including special tokens, CJK, and emojis)
cargo run --release -- encode \
  --model model.json \
  --text "<|im_start|>Hello, 世界! 🦀<|im_end|>"

# Decode token IDs back to exact UTF-8
cargo run --release -- decode \
  --model model.json \
  --ids "510,72,361,108,111,44,32,228,184,150,231,149,140,33,399,166,128,511"

# Inspect top learned merges
cargo run --release -- inspect --model model.json --top 10

# Generate the standalone offline HTML5 token explorer
cargo run --release -- web --model model.json --output explorer.html

# Run throughput benchmark
cargo run --release -- bench --input examples/sample_corpus.txt --vocab-size 512 --iters 200
```

## Measured Benchmark Output

Measured with `cargo run --release -- bench --input examples/sample_corpus.txt --vocab-size 512 --iters 200`:

```text
bpe-tokenizer-rs benchmark
  vocab_size:  512
  corpus_size: 10080 bytes (4536 tokens, 2.22 bytes/token)
  iterations:  200
  train:       1.11 ms
  encode:      36.07 MB/s (53.30 ms total)
  decode:      564.75 MB/s (3.40 ms total)
```

## Library Example

```rust
use bpe_tokenizer_rs::{BpeConfig, BpeTokenizer};

let cfg = BpeConfig {
    vocab_size: 512,
    min_frequency: 2,
    special_tokens: vec!["<|endoftext|>".into(), "<|im_start|>".into(), "<|im_end|>".into()],
};
let tok = BpeTokenizer::train("hello world hello rust", &cfg).unwrap();
let ids = tok.encode("<|im_start|>hello rust 🦀<|im_end|>");
assert_eq!(tok.decode(&ids).unwrap(), "<|im_start|>hello rust 🦀<|im_end|>");
```

## License

MIT
