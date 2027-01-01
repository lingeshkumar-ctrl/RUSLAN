//! RUSLAN command-line tool: `inspect`, `self-bench`, and `run`.

mod run;

use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use infer_core::config::ModelConfig;
use infer_core::gguf::{DEFAULT_ALIGNMENT, GGUF_MAGIC, GGUF_VERSION_V3, GgufFile};
use infer_core::tokenizer::Tokenizer;
use infer_mmap::Mmap;

const DEFAULT_BENCH_PROMPT: &str =
    "The quick brown fox jumps over the lazy dog and benchmarks RUSLAN fast GGUF parsing.";

const USAGE: &str = "usage:
  infer-cli inspect <model.gguf> [--prompt TEXT] [--iters N]
  infer-cli self-bench [--vocab N] [--tensors N] [--iters N] [--prompt TEXT]
  infer-cli run <model.gguf> [--prompt TEXT] [--max-tokens N] [--max-ctx N] [--temp F] [--top-p F] [--top-k N] [--seed N] [--no-bos]";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    match dispatch(&args[1..]) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[allow(unsafe_code)]
fn open_mmap(path: &Path) -> Result<Mmap, String> {
    // SAFETY: Model file must not be mutated or truncated externally while mapped.
    unsafe { Mmap::open(path) }.map_err(|e| format!("failed to mmap '{}': {e:?}", path.display()))
}

fn dispatch(args: &[String]) -> Result<(), String> {
    let Some((cmd, rest)) = args.split_first() else {
        return Err(USAGE.to_owned());
    };

    match cmd.as_str() {
        "inspect" => {
            let opts = parse_inspect_args(rest)?;
            inspect_path(Path::new(&opts.model_path), &opts.prompt, opts.iters)
        }
        "self-bench" => {
            let opts = parse_self_bench_args(rest)?;
            run_self_bench(&opts)
        }
        "run" => {
            let opts = run::parse_run_args(rest)?;
            let mmap = open_mmap(Path::new(&opts.model_path))?;
            run::run_from_bytes(mmap.as_bytes(), &opts)
        }
        _ => Err(USAGE.to_owned()),
    }
}

#[derive(Debug, PartialEq, Eq)]
struct InspectArgs {
    model_path: String,
    prompt: String,
    iters: usize,
}

fn parse_inspect_args(args: &[String]) -> Result<InspectArgs, String> {
    let mut model_path: Option<String> = None;
    let mut prompt = DEFAULT_BENCH_PROMPT.to_owned();
    let mut iters = 200usize;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--prompt" => prompt = run::next_value(&mut iter, "--prompt")?.to_owned(),
            "--iters" => iters = run::parse_value(&mut iter, "--iters")?,
            other if other.starts_with("--") => {
                return Err(format!("unknown flag for `inspect`: {other}"));
            }
            path => {
                if model_path.is_some() {
                    return Err(format!("unexpected extra positional argument: {path}"));
                }
                model_path = Some(path.to_owned());
            }
        }
    }

    if iters == 0 {
        return Err("--iters must be greater than 0".to_owned());
    }
    let model_path = model_path.ok_or_else(|| USAGE.to_owned())?;
    Ok(InspectArgs {
        model_path,
        prompt,
        iters,
    })
}

#[derive(Debug, PartialEq, Eq)]
struct SelfBenchArgs {
    vocab: usize,
    tensors: usize,
    iters: usize,
    prompt: String,
}

fn parse_self_bench_args(args: &[String]) -> Result<SelfBenchArgs, String> {
    let mut vocab = 32_768usize;
    let mut tensors = 256usize;
    let mut iters = 200usize;
    let mut prompt = DEFAULT_BENCH_PROMPT.to_owned();

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--vocab" => vocab = run::parse_value(&mut iter, "--vocab")?,
            "--tensors" => tensors = run::parse_value(&mut iter, "--tensors")?,
            "--iters" => iters = run::parse_value(&mut iter, "--iters")?,
            "--prompt" => prompt = run::next_value(&mut iter, "--prompt")?.to_owned(),
            other => return Err(format!("unknown flag for `self-bench`: {other}")),
        }
    }

    if vocab < 256 {
        return Err("--vocab must be at least 256".to_owned());
    }
    if iters == 0 {
        return Err("--iters must be greater than 0".to_owned());
    }
    Ok(SelfBenchArgs {
        vocab,
        tensors,
        iters,
        prompt,
    })
}

fn run_self_bench(opts: &SelfBenchArgs) -> Result<(), String> {
    let gen_start = Instant::now();
    let payload = build_synthetic_gguf(opts.vocab, opts.tensors)?;
    let temp_path =
        std::env::temp_dir().join(format!("ruslan-self-bench-{}.gguf", std::process::id()));
    fs::write(&temp_path, &payload)
        .map_err(|e| format!("failed to write '{}': {e}", temp_path.display()))?;
    let gen_ms = gen_start.elapsed().as_secs_f64() * 1000.0;

    println!(
        "Generated synthetic GGUF: {} ({:.2} MiB, vocab={}, tensors={}) in {gen_ms:.2} ms",
        temp_path.display(),
        bytes_to_mib(payload.len() as u64),
        opts.vocab,
        opts.tensors
    );
    println!();

    let result = inspect_path(&temp_path, &opts.prompt, opts.iters);
    let _ = fs::remove_file(&temp_path);
    result
}

fn inspect_path(path: &Path, prompt: &str, iters: usize) -> Result<(), String> {
    let t_total = Instant::now();

    let t0 = Instant::now();
    let mmap = open_mmap(path)?;
    let mmap_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let bytes = mmap.as_bytes();

    let t1 = Instant::now();
    let gguf = GgufFile::parse(bytes).map_err(|e| format!("gguf parse failed: {e:?}"))?;
    let gguf_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let t2 = Instant::now();
    let cfg = ModelConfig::from_gguf(&gguf).map_err(|e| format!("config parse failed: {e:?}"))?;
    let cfg_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let t3 = Instant::now();
    let tokenizer =
        Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer load failed: {e:?}"))?;
    let tok_ms = t3.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;

    let short_ctx = cfg.context_length.min(512);
    let kv_short = cfg
        .kv_cache_bytes(short_ctx, 2)
        .map_err(|e| format!("kv size calc failed: {e:?}"))?;
    let kv_full = cfg
        .kv_cache_bytes(cfg.context_length, 2)
        .map_err(|e| format!("kv size calc failed: {e:?}"))?;

    let prompt_tokens = tokenizer
        .encode(prompt, false)
        .map_err(|e| format!("prompt encode failed: {e:?}"))?;
    let decoded = tokenizer
        .decode(&prompt_tokens)
        .map_err(|e| format!("prompt decode failed: {e:?}"))?;
    let roundtrip_exact = decoded == prompt;

    println!("=== Model Summary ===");
    println!("Arch:          {:?}", cfg.arch);
    println!(
        "Name:          {}",
        cfg.name.as_deref().unwrap_or("unnamed")
    );
    println!("File size:     {:.2} MiB", bytes_to_mib(bytes.len() as u64));
    println!("Tensors:       {}", gguf.tensors.len());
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
        tokenizer.model,
        tokenizer.vocab_size(),
        tokenizer.merge_count()
    );
    println!(
        "KV-cache FP16: {:.2} MiB @ {short_ctx} tok | {:.2} MiB @ {} tok",
        bytes_to_mib(kv_short),
        bytes_to_mib(kv_full),
        cfg.context_length
    );
    println!(
        "Prompt check:  {} tokens, roundtrip_exact={roundtrip_exact}",
        prompt_tokens.len()
    );
    println!();

    println!("=== Load Timings ===");
    println!("mmap_open:       {mmap_ms:8.3} ms");
    println!("gguf_parse:      {gguf_ms:8.3} ms");
    println!("config_parse:    {cfg_ms:8.3} ms");
    println!("tokenizer_build: {tok_ms:8.3} ms");
    println!("total_load:      {total_ms:8.3} ms");
    println!();

    let mut scratch_ids = Vec::with_capacity(prompt_tokens.len());
    for _ in 0..5 {
        tokenizer
            .encode_into(prompt, false, &mut scratch_ids)
            .map_err(|e| format!("encode warmup failed: {e:?}"))?;
        let _ = tokenizer
            .decode(&scratch_ids)
            .map_err(|e| format!("decode warmup failed: {e:?}"))?;
    }

    let mut enc_us = Vec::with_capacity(iters);
    let mut dec_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let te = Instant::now();
        tokenizer
            .encode_into(prompt, false, &mut scratch_ids)
            .map_err(|e| format!("encode bench failed: {e:?}"))?;
        enc_us.push(te.elapsed().as_secs_f64() * 1e6);

        let td = Instant::now();
        let _ = tokenizer
            .decode(&scratch_ids)
            .map_err(|e| format!("decode bench failed: {e:?}"))?;
        dec_us.push(td.elapsed().as_secs_f64() * 1e6);
    }

    enc_us.sort_by(f64::total_cmp);
    dec_us.sort_by(f64::total_cmp);

    let enc_min = enc_us[0];
    let enc_p50 = percentile(&enc_us, 50, 100);
    let enc_p95 = percentile(&enc_us, 95, 100);
    let enc_tps = if enc_p50 > 0.0 {
        (prompt_tokens.len() as f64) / (enc_p50 * 1e-6)
    } else {
        0.0
    };

    let dec_min = dec_us[0];
    let dec_p50 = percentile(&dec_us, 50, 100);
    let dec_p95 = percentile(&dec_us, 95, 100);

    println!("=== Tokenizer Timings ({iters} iters) ===");
    println!(
        "encode: min={enc_min:.1} us | p50={enc_p50:.1} us | p95={enc_p95:.1} us ({enc_tps:.0} tok/s)"
    );
    println!("decode: min={dec_min:.1} us | p50={dec_p50:.1} us | p95={dec_p95:.1} us");
    Ok(())
}

fn build_synthetic_gguf(vocab: usize, tensor_count: usize) -> Result<Vec<u8>, String> {
    let vocab_u32 = u32::try_from(vocab).map_err(|_| "vocab exceeds u32::MAX".to_owned())?;
    let mut tokens = Vec::with_capacity(vocab);
    let mut next_cp = 256u32;
    for b in 0..=u8::MAX {
        if is_gpt2_direct_byte(b) {
            tokens.push(char::from(b).to_string());
        } else {
            let ch = char::from_u32(next_cp).expect("256..324 are valid Unicode scalar values");
            tokens.push(ch.to_string());
            next_cp += 1;
        }
    }

    let pair_budget = vocab - 256;
    let mut merges = Vec::with_capacity(pair_budget.min(94 * 94));
    'pairs: for b1 in 33u8..=126u8 {
        for b2 in 33u8..=126u8 {
            if merges.len() >= pair_budget {
                break 'pairs;
            }
            let c1 = char::from(b1);
            let c2 = char::from(b2);
            tokens.push(format!("{c1}{c2}"));
            merges.push(format!("{c1} {c2}"));
        }
    }
    while tokens.len() < vocab {
        tokens.push(format!("tok_{}", tokens.len()));
    }
    let token_types = vec![1i32; vocab];

    let mut b = BenchGguf::new();
    b.kv_str("general.architecture", "llama");
    b.kv_str("general.name", "RUSLAN-Synthetic-Bench");
    b.kv_u32("llama.context_length", 2048);
    b.kv_u32("llama.embedding_length", 512);
    b.kv_u32("llama.block_count", 4);
    b.kv_u32("llama.feed_forward_length", 1024);
    b.kv_u32("llama.attention.head_count", 8);
    b.kv_u32("llama.attention.head_count_kv", 4);
    b.kv_u32("llama.vocab_size", vocab_u32);
    b.kv_str("tokenizer.ggml.model", "gpt2");
    b.kv_str_array("tokenizer.ggml.tokens", &tokens);
    b.kv_i32_array("tokenizer.ggml.token_type", &token_types);
    b.kv_str_array("tokenizer.ggml.merges", &merges);

    let zeros = [0u8; 64]; // 16 F32 elements (aligned to 32 bytes)
    for i in 0..tensor_count {
        b.tensor_f32_1d(&format!("bench.t{i}"), 16, &zeros);
    }
    Ok(b.finish())
}

const fn is_gpt2_direct_byte(b: u8) -> bool {
    matches!(b, 33..=126 | 161..=172 | 174..=255)
}

struct BenchGguf {
    kvs: Vec<u8>,
    kv_count: u64,
    descs: Vec<u8>,
    tensor_count: u64,
    payload: Vec<u8>,
}

impl BenchGguf {
    fn new() -> Self {
        Self {
            kvs: Vec::new(),
            kv_count: 0,
            descs: Vec::new(),
            tensor_count: 0,
            payload: Vec::new(),
        }
    }

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(&mut self, key: &str, val: &str) {
        Self::push_str(&mut self.kvs, key);
        self.kvs.extend_from_slice(&8u32.to_le_bytes());
        Self::push_str(&mut self.kvs, val);
        self.kv_count += 1;
    }

    fn kv_u32(&mut self, key: &str, val: u32) {
        Self::push_str(&mut self.kvs, key);
        self.kvs.extend_from_slice(&4u32.to_le_bytes());
        self.kvs.extend_from_slice(&val.to_le_bytes());
        self.kv_count += 1;
    }

    fn kv_str_array(&mut self, key: &str, items: &[String]) {
        Self::push_str(&mut self.kvs, key);
        self.kvs.extend_from_slice(&9u32.to_le_bytes());
        self.kvs.extend_from_slice(&8u32.to_le_bytes());
        self.kvs
            .extend_from_slice(&(items.len() as u64).to_le_bytes());
        for s in items {
            Self::push_str(&mut self.kvs, s);
        }
        self.kv_count += 1;
    }

    fn kv_i32_array(&mut self, key: &str, items: &[i32]) {
        Self::push_str(&mut self.kvs, key);
        self.kvs.extend_from_slice(&9u32.to_le_bytes());
        self.kvs.extend_from_slice(&5u32.to_le_bytes());
        self.kvs
            .extend_from_slice(&(items.len() as u64).to_le_bytes());
        for v in items {
            self.kvs.extend_from_slice(&v.to_le_bytes());
        }
        self.kv_count += 1;
    }

    fn tensor_f32_1d(&mut self, name: &str, elems: u64, raw: &[u8]) {
        let align = DEFAULT_ALIGNMENT as usize;
        let rem = self.payload.len() % align;
        if rem != 0 {
            self.payload.resize(self.payload.len() + (align - rem), 0);
        }
        let offset = self.payload.len() as u64;
        self.payload.extend_from_slice(raw);

        Self::push_str(&mut self.descs, name);
        self.descs.extend_from_slice(&1u32.to_le_bytes());
        self.descs.extend_from_slice(&elems.to_le_bytes());
        self.descs.extend_from_slice(&0u32.to_le_bytes()); // F32
        self.descs.extend_from_slice(&offset.to_le_bytes());
        self.tensor_count += 1;
    }

    fn finish(self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&GGUF_MAGIC);
        buf.extend_from_slice(&GGUF_VERSION_V3.to_le_bytes());
        buf.extend_from_slice(&self.tensor_count.to_le_bytes());
        buf.extend_from_slice(&self.kv_count.to_le_bytes());
        buf.extend_from_slice(&self.kvs);
        buf.extend_from_slice(&self.descs);

        let align = DEFAULT_ALIGNMENT as usize;
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), 0);
        }
        buf.extend_from_slice(&self.payload);
        buf
    }
}

fn percentile(sorted: &[f64], num: usize, den: usize) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (sorted.len() - 1) * num / den;
    sorted[idx]
}

fn bytes_to_mib(bytes: u64) -> f64 {
    (bytes as f64) / (1024.0 * 1024.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|&v| v.to_owned()).collect()
    }

    #[test]
    fn parses_inspect_and_self_bench_args() {
        let insp = parse_inspect_args(&s(&["m.gguf", "--iters", "50", "--prompt", "hi"]))
            .expect("inspect args");
        assert_eq!(insp.model_path, "m.gguf");
        assert_eq!(insp.iters, 50);
        assert_eq!(insp.prompt, "hi");
        assert!(parse_inspect_args(&s(&["m.gguf", "--iters", "0"])).is_err());

        let sb = parse_self_bench_args(&s(&["--vocab", "1024", "--tensors", "8", "--iters", "10"]))
            .expect("self-bench args");
        assert_eq!(sb.vocab, 1024);
        assert_eq!(sb.tensors, 8);
        assert_eq!(sb.iters, 10);
        assert!(parse_self_bench_args(&s(&["--vocab", "64"])).is_err());
    }
}
