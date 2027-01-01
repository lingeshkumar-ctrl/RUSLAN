use std::env;
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use infer_core::config::ModelConfig;
use infer_core::gguf::{GgufFile, DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3};
use infer_core::tokenizer::Tokenizer;
use infer_mmap::Mmap;

const DEFAULT_PROMPT: &str = "The quick brown fox jumps over the lazy dog in Bengaluru!";

fn main() -> ExitCode {
    if cfg!(debug_assertions) {
        eprintln!(
            "WARNING: debug build detected. Run with `cargo run --release -- ...` for accurate timings.\n"
        );
    }

    let args: Vec<String> = env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("inspect") => run_inspect(&args[1..]),
        Some("self-bench") => run_self_bench(&args[1..]),
        _ => Err(usage()),
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn usage() -> String {
    "usage:\n  infer-cli inspect <model.gguf> [--prompt TEXT] [--iters N]\n  infer-cli self-bench [--vocab N] [--tensors N] [--iters N] [--prompt TEXT]".into()
}

fn run_inspect(args: &[String]) -> Result<(), String> {
    let path = args.first().ok_or_else(usage)?;
    let prompt = find_flag_value(&args[1..], "--prompt").unwrap_or(DEFAULT_PROMPT);
    let iters = parse_usize_flag(&args[1..], "--iters", 50)?;
    bench_file(Path::new(path), prompt, iters)
}

fn run_self_bench(args: &[String]) -> Result<(), String> {
    let vocab = parse_usize_flag(args, "--vocab", 32_768)?;
    let tensors = parse_usize_flag(args, "--tensors", 256)?;
    let iters = parse_usize_flag(args, "--iters", 100)?;
    let prompt = find_flag_value(args, "--prompt").unwrap_or(DEFAULT_PROMPT);

    if vocab < 260 {
        return Err("--vocab must be at least 260".into());
    }

    let path = temp_bench_path();
    let build_start = Instant::now();
    let bytes = build_synthetic_gguf(vocab, tensors);
    fs::write(&path, &bytes).map_err(|e| format!("failed to write temp gguf: {e}"))?;
    let gen_ms = build_start.elapsed().as_secs_f64() * 1_000.0;
    println!(
        "Generated synthetic GGUF: {} ({:.2} MiB, vocab={vocab}, tensors={tensors}) in {gen_ms:.2} ms\n",
        path.display(),
        bytes.len() as f64 / (1024.0 * 1024.0)
    );

    let res = bench_file(&path, prompt, iters);
    let _ = fs::remove_file(&path);
    res
}

fn bench_file(path: &Path, prompt: &str, iters: usize) -> Result<(), String> {
    if iters == 0 {
        return Err("--iters must be >= 1".into());
    }

    let total_start = Instant::now();

    let t0 = Instant::now();
    #[allow(unsafe_code)]
    // SAFETY: Caller supplies a local static GGUF file not mutated during benchmarking.
    let mmap = unsafe { Mmap::open(path) }.map_err(|e| format!("mmap open failed: {e}"))?;
    let t_mmap = t0.elapsed();

    let t1 = Instant::now();
    let gguf = GgufFile::parse(&mmap).map_err(|e| format!("gguf parse failed: {e:?}"))?;
    let t_gguf = t1.elapsed();

    let t2 = Instant::now();
    let cfg = ModelConfig::from_gguf(&gguf).map_err(|e| format!("config parse failed: {e:?}"))?;
    let t_cfg = t2.elapsed();

    let t3 = Instant::now();
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer build failed: {e:?}"))?;
    let t_tok = t3.elapsed();

    let t_total_load = total_start.elapsed();

    // Warmup pass so caches and hash maps settle before timing.
    let mut ids = Vec::with_capacity(prompt.len());
    tok.encode_into(prompt, false, &mut ids)
        .map_err(|e| format!("warmup encode failed: {e:?}"))?;
    let decoded = tok
        .decode(&ids)
        .map_err(|e| format!("warmup decode failed: {e:?}"))?;
    let roundtrip_ok = decoded == prompt;

    let mut enc_samples = Vec::with_capacity(iters);
    let mut dec_samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let s = Instant::now();
        tok.encode_into(black_box(prompt), false, &mut ids)
            .map_err(|e| format!("encode failed: {e:?}"))?;
        black_box(&ids);
        enc_samples.push(s.elapsed());

        let d = Instant::now();
        let text = tok
            .decode(black_box(&ids))
            .map_err(|e| format!("decode failed: {e:?}"))?;
        black_box(text);
        dec_samples.push(d.elapsed());
    }

    let (enc_min, enc_med, enc_p95) = summarize(&mut enc_samples);
    let (dec_min, dec_med, dec_p95) = summarize(&mut dec_samples);
    let tok_per_sec = if enc_med.as_secs_f64() > 0.0 {
        ids.len() as f64 / enc_med.as_secs_f64()
    } else {
        0.0
    };

    let kv_512 = cfg
        .kv_cache_bytes(512.min(cfg.context_length), 2)
        .unwrap_or(0);
    let kv_full = cfg.kv_cache_bytes(cfg.context_length, 2).unwrap_or(0);

    println!("=== Model Summary ===");
    println!("Arch:          {:?}", cfg.arch);
    println!(
        "Name:          {}",
        cfg.name.as_deref().unwrap_or("(unnamed)")
    );
    println!(
        "File size:     {:.2} MiB",
        mmap.len() as f64 / (1024.0 * 1024.0)
    );
    println!("Tensors:       {}", gguf.header.tensor_count);
    println!(
        "Layers/Embd:   {} layers, {} embd, {}Q / {}KV heads, ctx={}",
        cfg.block_count,
        cfg.embedding_length,
        cfg.head_count,
        cfg.head_count_kv,
        cfg.context_length
    );
    println!(
        "Tokenizer:     {:?}, vocab={}, merges={}",
        tok.model,
        tok.vocab_size(),
        tok.merge_count()
    );
    println!(
        "KV-cache FP16: {:.2} MiB @ {} tok | {:.2} MiB @ {} tok",
        kv_512 as f64 / (1024.0 * 1024.0),
        512.min(cfg.context_length),
        kv_full as f64 / (1024.0 * 1024.0),
        cfg.context_length
    );
    println!(
        "Prompt check:  {} tokens, roundtrip_exact={roundtrip_ok}",
        ids.len()
    );

    println!("\n=== Load Timings ===");
    println!(
        "mmap_open:       {:>8.3} ms",
        t_mmap.as_secs_f64() * 1_000.0
    );
    println!(
        "gguf_parse:      {:>8.3} ms",
        t_gguf.as_secs_f64() * 1_000.0
    );
    println!("config_parse:    {:>8.3} ms", t_cfg.as_secs_f64() * 1_000.0);
    println!("tokenizer_build: {:>8.3} ms", t_tok.as_secs_f64() * 1_000.0);
    println!(
        "total_load:      {:>8.3} ms",
        t_total_load.as_secs_f64() * 1_000.0
    );

    println!("\n=== Tokenizer Timings ({iters} iters) ===");
    println!(
        "encode: min={:.1} us | p50={:.1} us | p95={:.1} us ({:.0} tok/s)",
        enc_min.as_secs_f64() * 1_000_000.0,
        enc_med.as_secs_f64() * 1_000_000.0,
        enc_p95.as_secs_f64() * 1_000_000.0,
        tok_per_sec
    );
    println!(
        "decode: min={:.1} us | p50={:.1} us | p95={:.1} us",
        dec_min.as_secs_f64() * 1_000_000.0,
        dec_med.as_secs_f64() * 1_000_000.0,
        dec_p95.as_secs_f64() * 1_000_000.0
    );

    // Drop mmap explicitly before the caller deletes temp files on Windows.
    drop(tok);
    drop(gguf);
    drop(mmap);
    Ok(())
}

fn summarize(samples: &mut [Duration]) -> (Duration, Duration, Duration) {
    samples.sort_unstable();
    let min = samples[0];
    let p50 = samples[samples.len() / 2];
    let p95_idx = (samples.len() * 95) / 100;
    let p95 = samples[p95_idx.min(samples.len() - 1)];
    (min, p50, p95)
}

fn find_flag_value<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.windows(2)
        .find(|w| w[0] == flag)
        .map(|w| w[1].as_str())
}

fn parse_usize_flag(args: &[String], flag: &str, default: usize) -> Result<usize, String> {
    match find_flag_value(args, flag) {
        Some(raw) => raw
            .parse::<usize>()
            .map_err(|_| format!("invalid integer for {flag}: '{raw}'")),
        None => Ok(default),
    }
}

fn temp_bench_path() -> PathBuf {
    std::env::temp_dir().join(format!("ruslan-self-bench-{}.gguf", std::process::id()))
}

fn build_synthetic_gguf(vocab: usize, tensor_count: usize) -> Vec<u8> {
    let mut tokens = Vec::with_capacity(vocab);
    let mut token_types = Vec::with_capacity(vocab);
    let mut next_cp = 256u32;

    for b in 0..=u8::MAX {
        if matches!(b, 33..=126 | 161..=172 | 174..=255) {
            tokens.push(char::from(b).to_string());
        } else {
            tokens.push(char::from_u32(next_cp).unwrap().to_string());
            next_cp += 1;
        }
        token_types.push(1i32);
    }

    let max_pairs = 94 * 94;
    let merge_count = (vocab - 258).min(max_pairs);
    let mut merges = Vec::with_capacity(merge_count);

    'outer: for a in 33u8..=126 {
        for b in 33u8..=126 {
            if merges.len() >= merge_count {
                break 'outer;
            }
            let ca = char::from(a);
            let cb = char::from(b);
            merges.push(format!("{ca} {cb}"));
            tokens.push(format!("{ca}{cb}"));
            token_types.push(1);
        }
    }

    let filler_count = vocab - 258 - merge_count;
    for i in 0..filler_count {
        tokens.push(format!("tok_{i}"));
        token_types.push(1);
    }

    let bos_id = tokens.len() as u32;
    tokens.push("<|begin_of_text|>".into());
    token_types.push(3);
    let eos_id = tokens.len() as u32;
    tokens.push("<|end_of_text|>".into());
    token_types.push(3);

    let mut buf = Vec::with_capacity(vocab * 24 + tensor_count * 192);
    buf.extend_from_slice(&GGUF_MAGIC);
    buf.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
    buf.extend_from_slice(&(tensor_count as u64).to_le_bytes());
    buf.extend_from_slice(&16u64.to_le_bytes());

    push_kv_str(&mut buf, "general.architecture", "llama");
    push_kv_str(&mut buf, "general.name", "RUSLAN-Synthetic-Bench");
    push_kv_u32(&mut buf, "general.alignment", DEFAULT_ALIGNMENT);
    push_kv_u32(&mut buf, "llama.context_length", 2048);
    push_kv_u32(&mut buf, "llama.embedding_length", 512);
    push_kv_u32(&mut buf, "llama.block_count", 4);
    push_kv_u32(&mut buf, "llama.feed_forward_length", 1024);
    push_kv_u32(&mut buf, "llama.attention.head_count", 8);
    push_kv_u32(&mut buf, "llama.attention.head_count_kv", 4);
    push_kv_u32(&mut buf, "llama.vocab_size", vocab as u32);
    push_kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");
    push_kv_str_array(&mut buf, "tokenizer.ggml.tokens", &tokens);
    push_kv_i32_array(&mut buf, "tokenizer.ggml.token_type", &token_types);
    push_kv_str_array(&mut buf, "tokenizer.ggml.merges", &merges);
    push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", bos_id);
    push_kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", eos_id);

    for i in 0..tensor_count {
        let name = format!("blk.{i}.attn_norm.weight");
        push_str(&mut buf, &name);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&32u64.to_le_bytes()); // 32 * 4 = 128 bytes
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&((i * 128) as u64).to_le_bytes());
    }

    let align = DEFAULT_ALIGNMENT as usize;
    let rem = buf.len() % align;
    if rem != 0 {
        buf.resize(buf.len() + (align - rem), 0);
    }
    buf.resize(buf.len() + tensor_count * 128, 0);
    buf
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    push_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(buf, v);
}

fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    push_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_kv_str_array(buf: &mut Vec<u8>, k: &str, items: &[String]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&8u32.to_le_bytes());
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for s in items {
        push_str(buf, s);
    }
}

fn push_kv_i32_array(buf: &mut Vec<u8>, k: &str, items: &[i32]) {
    push_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&5u32.to_le_bytes());
    buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for v in items {
        buf.extend_from_slice(&v.to_le_bytes());
    }
}
