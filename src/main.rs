use std::env;
use std::fs;
use std::process;
use std::time::Instant;

use bpe_tokenizer_rs::json::escape_json_string;
use bpe_tokenizer_rs::web::render_explorer_html;
use bpe_tokenizer_rs::{BpeConfig, BpeTokenizer};

const DEMO_CORPUS: &str = r#"
Byte-Pair Encoding (BPE) is a subword tokenization algorithm widely used in language models.
Starting from a 256-byte base alphabet, BPE iteratively merges the most frequent adjacent token pairs.
Because every token is defined over raw UTF-8 bytes, encoding and decoding are strictly lossless on
ASCII text, source code, punctuation, numbers like 1234567890, emojis 🦀🚀, and CJK characters 日本語.

fn train_bpe(corpus: &str, vocab_size: usize) -> Vec<(u32, u32)> {
    let mut merges = Vec::new();
    for step in 0..vocab_size {
        if step % 100 == 0 {
            println!("step {step}");
        }
    }
    merges
}

It's fast, deterministic, and doesn't rely on any third-party crates. We're testing contractions,
identifiers like `token_count`, `bytes_per_token`, `merge_ranks`, and structured JSON output.
"#;

fn print_usage() {
    eprintln!(
        "bpe-tokenizer — Zero-dependency byte-level BPE tokenizer CLI

         USAGE:
         	bpe-tokenizer train (--input <file> | --demo) --vocab-size <N> --output <model.json> [--min-freq <M>] [--special <tok1,tok2>]
         	bpe-tokenizer encode --model <model.json> (--text <str> | --input <file>) [--json]
         	bpe-tokenizer decode --model <model.json> --ids <id1,id2,...>
         	bpe-tokenizer inspect --model <model.json> [--top <N>] [--text <str>]
         	bpe-tokenizer bench [--model <model.json>] [--input <file>] [--vocab-size <N>] [--iters <N>]
         	bpe-tokenizer web --output <explorer.html> [--model <model.json>] [--vocab-size <N>]
"
    );
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].clone())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let corpus = if let Some(path) = get_arg(args, "--input") {
        fs::read_to_string(&path).map_err(|e| format!("failed to read {path}: {e}"))?
    } else if has_flag(args, "--demo") {
        DEMO_CORPUS.repeat(12)
    } else {
        return Err("train requires --input <file> or --demo".to_string());
    };

    let vocab_size: usize = get_arg(args, "--vocab-size")
        .unwrap_or_else(|| "512".to_string())
        .parse()
        .map_err(|_| "invalid --vocab-size".to_string())?;
    let min_frequency: usize = get_arg(args, "--min-freq")
        .unwrap_or_else(|| "2".to_string())
        .parse()
        .map_err(|_| "invalid --min-freq".to_string())?;
    let output = get_arg(args, "--output")
        .ok_or_else(|| "train requires --output <model.json>".to_string())?;

    let special_tokens = match get_arg(args, "--special") {
        Some(list) if list.is_empty() => Vec::new(),
        Some(list) => list.split(',').map(|s| s.to_string()).collect(),
        None => BpeConfig::default().special_tokens,
    };

    let cfg = BpeConfig {
        vocab_size,
        min_frequency,
        special_tokens,
    };

    let t0 = Instant::now();
    let tok = BpeTokenizer::train(&corpus, &cfg).map_err(|e| e.to_string())?;
    let elapsed = t0.elapsed();

    tok.save_to_file(&output).map_err(|e| e.to_string())?;
    let stats = tok.stats(&corpus);

    println!("Trained BPE model -> {output}");
    println!(
        "  vocab_size: {} (256 base + {} merges + {} special)",
        tok.vocab_size(),
        tok.merges().len(),
        tok.special_tokens().len()
    );
    println!(
        "  corpus: {} bytes -> {} tokens ({:.2} bytes/token)",
        stats.byte_len, stats.token_count, stats.bytes_per_token
    );
    println!("  train time: {:.2} ms", elapsed.as_secs_f64() * 1000.0);
    Ok(())
}

fn cmd_encode(args: &[String]) -> Result<(), String> {
    let model_path =
        get_arg(args, "--model").ok_or_else(|| "encode requires --model <model.json>".to_string())?;
    let tok = BpeTokenizer::load_from_file(&model_path).map_err(|e| e.to_string())?;

    let text = if let Some(t) = get_arg(args, "--text") {
        t
    } else if let Some(path) = get_arg(args, "--input") {
        fs::read_to_string(&path).map_err(|e| format!("failed to read {path}: {e}"))?
    } else {
        return Err("encode requires --text <str> or --input <file>".to_string());
    };

    let pieces = tok.encode_with_pieces(&text);
    let ids: Vec<u32> = pieces.iter().map(|p| p.id).collect();
    let stats = tok.stats(&text);

    if has_flag(args, "--json") {
        let id_str: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        let piece_str: Vec<String> = pieces
            .iter()
            .map(|p| escape_json_string(&p.display))
            .collect();
        println!(
            "{{\"bytes\":{},\"tokens\":{},\"bytes_per_token\":{:.4},\"ids\":[{}],\"pieces\":[{}]}}",
            stats.byte_len,
            stats.token_count,
            stats.bytes_per_token,
            id_str.join(","),
            piece_str.join(",")
        );
    } else {
        println!(
            "tokens: {} ({} bytes, {:.2} bytes/token)",
            stats.token_count, stats.byte_len, stats.bytes_per_token
        );
        let id_str: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        println!("ids: [{}]", id_str.join(", "));
        let view: Vec<String> = pieces
            .iter()
            .map(|p| format!("{}:{}", p.id, p.display))
            .collect();
        println!("pieces: {}", view.join(" | "));
    }
    Ok(())
}

fn cmd_decode(args: &[String]) -> Result<(), String> {
    let model_path =
        get_arg(args, "--model").ok_or_else(|| "decode requires --model <model.json>".to_string())?;
    let tok = BpeTokenizer::load_from_file(&model_path).map_err(|e| e.to_string())?;

    let ids_raw =
        get_arg(args, "--ids").ok_or_else(|| "decode requires --ids <id1,id2,...>".to_string())?;
    let mut ids = Vec::new();
    for part in ids_raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let id: u32 = trimmed
            .parse()
            .map_err(|_| format!("invalid token id '{trimmed}'"))?;
        ids.push(id);
    }

    let decoded = tok.decode(&ids).map_err(|e| e.to_string())?;
    println!("{decoded}");
    Ok(())
}

fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let model_path = get_arg(args, "--model")
        .ok_or_else(|| "inspect requires --model <model.json>".to_string())?;
    let tok = BpeTokenizer::load_from_file(&model_path).map_err(|e| e.to_string())?;
    let top: usize = get_arg(args, "--top")
        .unwrap_or_else(|| "15".to_string())
        .parse()
        .map_err(|_| "invalid --top".to_string())?;

    println!("Model: {model_path}");
    println!(
        "Vocab size: {} (256 base + {} merges + {} special)",
        tok.vocab_size(),
        tok.merges().len(),
        tok.special_tokens().len()
    );
    if !tok.special_tokens().is_empty() {
        let sp: Vec<String> = tok
            .special_tokens()
            .iter()
            .map(|(s, id)| format!("{s}={id}"))
            .collect();
        println!("Special tokens: {}", sp.join(", "));
    }

    println!("
First {} merge rules:", top.min(tok.merges().len()));
    for (rank, m) in tok.merges().iter().take(top).enumerate() {
        let ld = tok.token_display(m.left).unwrap_or_default();
        let rd = tok.token_display(m.right).unwrap_or_default();
        let md = tok.token_display(m.merged).unwrap_or_default();
        println!(
            "  rank {:>4}: ({:>4} '{}', {:>4} '{}') -> {:>4} '{}'",
            rank, m.left, ld, m.right, rd, m.merged, md
        );
    }

    if let Some(text) = get_arg(args, "--text") {
        let stats = tok.stats(&text);
        let pieces = tok.encode_with_pieces(&text);
        println!(
            "
Sample inspection ({} bytes -> {} tokens, {:.2} bytes/token):",
            stats.byte_len, stats.token_count, stats.bytes_per_token
        );
        for (i, p) in pieces.iter().enumerate() {
            println!("  [{i:>3}] id={:<5} special={:<5} piece='{}'", p.id, p.is_special, p.display);
        }
    }
    Ok(())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let iters: usize = get_arg(args, "--iters")
        .unwrap_or_else(|| "50".to_string())
        .parse()
        .map_err(|_| "invalid --iters".to_string())?;
    let vocab_size: usize = get_arg(args, "--vocab-size")
        .unwrap_or_else(|| "512".to_string())
        .parse()
        .map_err(|_| "invalid --vocab-size".to_string())?;

    let corpus = if let Some(path) = get_arg(args, "--input") {
        fs::read_to_string(&path).map_err(|e| format!("failed to read {path}: {e}"))?
    } else {
        DEMO_CORPUS.repeat(40)
    };

    let (tok, train_ms) = if let Some(model_path) = get_arg(args, "--model") {
        let t = BpeTokenizer::load_from_file(&model_path).map_err(|e| e.to_string())?;
        (t, None)
    } else {
        let cfg = BpeConfig {
            vocab_size,
            min_frequency: 2,
            ..BpeConfig::default()
        };
        let t0 = Instant::now();
        let t = BpeTokenizer::train(&corpus, &cfg).map_err(|e| e.to_string())?;
        (t, Some(t0.elapsed().as_secs_f64() * 1000.0))
    };

    let t_enc = Instant::now();
    let mut last_ids = Vec::new();
    for _ in 0..iters {
        last_ids = tok.encode(&corpus);
    }
    let enc_secs = t_enc.elapsed().as_secs_f64();

    let t_dec = Instant::now();
    let mut decoded_len = 0usize;
    for _ in 0..iters {
        let s = tok.decode(&last_ids).map_err(|e| e.to_string())?;
        decoded_len = s.len();
    }
    let dec_secs = t_dec.elapsed().as_secs_f64();

    assert_eq!(decoded_len, corpus.len(), "round-trip byte length mismatch");

    let total_mb = (corpus.len() * iters) as f64 / (1024.0 * 1024.0);
    let enc_mb_s = total_mb / enc_secs.max(1e-9);
    let dec_mb_s = total_mb / dec_secs.max(1e-9);
    let bpt = corpus.len() as f64 / last_ids.len().max(1) as f64;

    println!("bpe-tokenizer-rs benchmark");
    println!("  vocab_size:  {}", tok.vocab_size());
    println!("  corpus_size: {} bytes ({} tokens, {:.2} bytes/token)", corpus.len(), last_ids.len(), bpt);
    println!("  iterations:  {iters}");
    if let Some(ms) = train_ms {
        println!("  train:       {ms:.2} ms");
    }
    println!("  encode:      {:.2} MB/s ({:.2} ms total)", enc_mb_s, enc_secs * 1000.0);
    println!("  decode:      {:.2} MB/s ({:.2} ms total)", dec_mb_s, dec_secs * 1000.0);
    Ok(())
}

fn cmd_web(args: &[String]) -> Result<(), String> {
    let output =
        get_arg(args, "--output").ok_or_else(|| "web requires --output <explorer.html>".to_string())?;
    let tok = if let Some(model_path) = get_arg(args, "--model") {
        BpeTokenizer::load_from_file(&model_path).map_err(|e| e.to_string())?
    } else {
        let vocab_size: usize = get_arg(args, "--vocab-size")
            .unwrap_or_else(|| "512".to_string())
            .parse()
            .map_err(|_| "invalid --vocab-size".to_string())?;
        let cfg = BpeConfig {
            vocab_size,
            min_frequency: 2,
            ..BpeConfig::default()
        };
        BpeTokenizer::train(&DEMO_CORPUS.repeat(12), &cfg).map_err(|e| e.to_string())?
    };

    let html = render_explorer_html(&tok);
    fs::write(&output, &html).map_err(|e| format!("failed to write {output}: {e}"))?;
    println!(
        "Wrote standalone offline explorer -> {output} ({} bytes, vocab {})",
        html.len(),
        tok.vocab_size()
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || matches!(args[1].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }

    let sub = args[1].as_str();
    let rest = &args[2..];
    let result = match sub {
        "train" => cmd_train(rest),
        "encode" => cmd_encode(rest),
        "decode" => cmd_decode(rest),
        "inspect" => cmd_inspect(rest),
        "bench" => cmd_bench(rest),
        "web" => cmd_web(rest),
        other => Err(format!("unknown subcommand '{other}'")),
    };

    if let Err(err) = result {
        eprintln!("error: {err}");
        print_usage();
        process::exit(1);
    }
}
