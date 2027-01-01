//! End-to-end CLI generation runner (`infer-cli run`) backed by `infer-cpu`.

use std::io::{self, Write};
use std::time::{Duration, Instant};

use infer_core::config::ModelConfig;
use infer_core::gguf::GgufFile;
use infer_core::tokenizer::Tokenizer;
use infer_cpu::model::{CpuModel, Rng, SamplerConfig, sample_token};
use infer_cpu::simd::active_backend_name;

/// Parsed command-line options for `infer-cli run`.
#[derive(Debug, Clone, PartialEq)]
pub struct RunArgs {
    pub model_path: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub max_ctx: Option<usize>,
    pub threads: Option<usize>,
    pub sampler: SamplerConfig,
    pub seed: u64,
    pub add_bos: bool,
}

/// Parses arguments following the `run` subcommand.
///
/// Usage:
/// `infer-cli run <model.gguf> [--prompt TEXT] [--max-tokens N] [--max-ctx N] [--threads N] [--temp F] [--top-p F] [--top-k N] [--seed N] [--no-bos]`
pub fn parse_run_args(args: &[String]) -> Result<RunArgs, String> {
    let mut model_path: Option<String> = None;
    let mut prompt = String::new();
    let mut max_tokens = 32usize;
    let mut max_ctx: Option<usize> = None;
    let mut threads: Option<usize> = None;
    let mut temperature = 0.0f32;
    let mut top_p = 1.0f32;
    let mut top_k = 0usize;
    let mut seed = 42u64;
    let mut add_bos = true;

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--prompt" => prompt = next_value(&mut iter, "--prompt")?.to_owned(),
            "--max-tokens" => max_tokens = parse_value(&mut iter, "--max-tokens")?,
            "--max-ctx" => max_ctx = Some(parse_value(&mut iter, "--max-ctx")?),
            "--threads" => threads = Some(parse_value(&mut iter, "--threads")?),
            "--temp" => temperature = parse_value(&mut iter, "--temp")?,
            "--top-p" => top_p = parse_value(&mut iter, "--top-p")?,
            "--top-k" => top_k = parse_value(&mut iter, "--top-k")?,
            "--seed" => seed = parse_value(&mut iter, "--seed")?,
            "--no-bos" => add_bos = false,
            other if other.starts_with("--") => {
                return Err(format!("unknown flag for `run`: {other}"));
            }
            path => {
                if model_path.is_some() {
                    return Err(format!("unexpected extra positional argument: {path}"));
                }
                model_path = Some(path.to_owned());
            }
        }
    }

    let model_path = model_path.ok_or_else(|| {
        "missing <model.gguf> path\nusage: infer-cli run <model.gguf> [--prompt TEXT] [--max-tokens N] [--max-ctx N] [--threads N] [--temp F] [--top-p F] [--top-k N] [--seed N] [--no-bos]".to_owned()
    })?;

    Ok(RunArgs {
        model_path,
        prompt,
        max_tokens,
        max_ctx,
        threads,
        sampler: SamplerConfig {
            temperature,
            top_p,
            top_k,
        },
        seed,
        add_bos,
    })
}

/// Runs prompt prefill and autoregressive token generation on a mapped GGUF slice.
pub fn run_from_bytes(bytes: &[u8], opts: &RunArgs) -> Result<(), String> {
    let parse_start = Instant::now();
    let gguf = GgufFile::parse(bytes).map_err(|e| format!("gguf parse failed: {e:?}"))?;
    let cfg = ModelConfig::from_gguf(&gguf).map_err(|e| format!("config parse failed: {e:?}"))?;
    let tokenizer =
        Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer load failed: {e:?}"))?;
    let meta_ms = parse_start.elapsed().as_secs_f64() * 1000.0;

    let prompt_tokens = tokenizer
        .encode(&opts.prompt, opts.add_bos)
        .map_err(|e| format!("prompt encode failed: {e:?}"))?;
    if prompt_tokens.is_empty() {
        return Err(
            "prompt encoded to 0 tokens; provide non-empty --prompt or omit --no-bos".to_owned(),
        );
    }

    let model_ctx =
        usize::try_from(cfg.context_length).map_err(|_| "context_length overflow".to_owned())?;
    let max_ctx = match opts.max_ctx {
        Some(c) => {
            if c == 0 || c > model_ctx {
                return Err(format!("--max-ctx ({c}) must be in 1..={model_ctx}"));
            }
            c
        }
        None => model_ctx,
    };
    if prompt_tokens.len() > max_ctx {
        return Err(format!(
            "prompt length ({}) exceeds max_ctx ({max_ctx})",
            prompt_tokens.len()
        ));
    }

    let gen_limit = opts.max_tokens.min(max_ctx - prompt_tokens.len());
    let max_seq_len = prompt_tokens
        .len()
        .checked_add(gen_limit.saturating_sub(1))
        .ok_or_else(|| "max_seq_len overflow".to_owned())?;

    let model_start = Instant::now();
    let mut model =
        CpuModel::from_gguf(&gguf, max_seq_len).map_err(|e| format!("model load failed: {e:?}"))?;
    if let Some(t) = opts.threads {
        model.set_num_threads(t);
    }
    let model_ms = model_start.elapsed().as_secs_f64() * 1000.0;
    let kv_mib = (model.kv_cache().byte_len() as f64) / (1024.0 * 1024.0);

    eprintln!("=== RUSLAN CPU Run ===");
    eprintln!(
        "Model:    {} ({}, {} layers, {} embd, {}Q/{}KV, ctx={}, kv_alloc={kv_mib:.2} MiB)",
        cfg.name.as_deref().unwrap_or("unnamed"),
        cfg.arch.as_str(),
        cfg.block_count,
        cfg.embedding_length,
        cfg.head_count,
        cfg.head_count_kv,
        max_seq_len,
    );
    eprintln!(
        "Engine:   simd={} | threads={} | meta={meta_ms:.2} ms | model={model_ms:.2} ms | prompt_tokens={} | max_gen={gen_limit}",
        active_backend_name(),
        model.num_threads(),
        prompt_tokens.len(),
    );
    eprintln!("---");

    let mut rng = Rng::new(opts.seed);
    let prefill_start = Instant::now();
    let mut next_token_opt = None;
    {
        let mut logits = &[][..];
        for (pos, &tok) in prompt_tokens.iter().enumerate() {
            logits = model
                .forward_token(tok, pos)
                .map_err(|e| format!("prefill failed at pos {pos}: {e:?}"))?;
        }
        if gen_limit > 0 {
            let tok = sample_token(logits, opts.sampler, &mut rng)
                .map_err(|e| format!("sampling failed: {e:?}"))?;
            next_token_opt = Some(tok);
        }
    }
    let prefill_dur = prefill_start.elapsed();

    let mut generated = Vec::with_capacity(gen_limit);
    let mut printed_len = 0usize;
    let mut last_decoded = String::new();
    let mut decode_dur = Duration::ZERO;
    let mut decode_forwards = 0usize;
    let mut stopped_on_eos = false;
    let eos = tokenizer.eos_token_id;
    let mut stdout = io::stdout();

    if let Some(mut next_token) = next_token_opt {
        for step in 0..gen_limit {
            if Some(next_token) == eos {
                stopped_on_eos = true;
                break;
            }
            generated.push(next_token);
            let decoded = tokenizer
                .decode(&generated)
                .map_err(|e| format!("decode failed: {e:?}"))?;
            if let Some(delta) = decoded.get(printed_len..)
                && !delta.is_empty()
                && !delta.ends_with('\u{FFFD}')
            {
                print!("{delta}");
                let _ = stdout.flush();
                printed_len = decoded.len();
            }
            last_decoded = decoded;

            if step + 1 == gen_limit {
                break;
            }

            let pos = prompt_tokens.len() + step;
            let step_start = Instant::now();
            let logits = model
                .forward_token(next_token, pos)
                .map_err(|e| format!("decode failed at pos {pos}: {e:?}"))?;
            decode_dur += step_start.elapsed();
            decode_forwards += 1;
            next_token = sample_token(logits, opts.sampler, &mut rng)
                .map_err(|e| format!("sampling failed: {e:?}"))?;
        }
    }

    if let Some(tail) = last_decoded.get(printed_len..)
        && !tail.is_empty()
    {
        print!("{tail}");
    }
    println!();
    let _ = stdout.flush();

    let prefill_s = prefill_dur.as_secs_f64();
    let prefill_tps = if prefill_s > 0.0 {
        (prompt_tokens.len() as f64) / prefill_s
    } else {
        0.0
    };
    let decode_s = decode_dur.as_secs_f64();
    let decode_tps = if decode_s > 0.0 {
        (decode_forwards as f64) / decode_s
    } else {
        0.0
    };

    eprintln!("---");
    eprintln!(
        "Prefill:  {} tok in {:.2} ms ({prefill_tps:.2} tok/s)",
        prompt_tokens.len(),
        prefill_s * 1000.0
    );
    eprintln!(
        "Decode:   {} tok emitted ({decode_forwards} fwd in {:.2} ms, {decode_tps:.2} tok/s) | eos={stopped_on_eos}",
        generated.len(),
        decode_s * 1000.0
    );
    Ok(())
}

pub(crate) fn next_value<'a>(
    iter: &mut core::slice::Iter<'a, String>,
    flag: &str,
) -> Result<&'a str, String> {
    iter.next()
        .map(String::as_str)
        .ok_or_else(|| format!("missing value for {flag}"))
}

pub(crate) fn parse_value<T>(
    iter: &mut core::slice::Iter<'_, String>,
    flag: &str,
) -> Result<T, String>
where
    T: core::str::FromStr,
    T::Err: core::fmt::Display,
{
    let raw = next_value(iter, flag)?;
    raw.parse::<T>()
        .map_err(|e| format!("invalid value '{raw}' for {flag}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|&v| v.to_owned()).collect()
    }

    #[test]
    fn parses_defaults_and_custom_flags() {
        let def = parse_run_args(&s(&["model.gguf"])).expect("defaults");
        assert_eq!(def.model_path, "model.gguf");
        assert_eq!(def.prompt, "");
        assert_eq!(def.max_tokens, 32);
        assert_eq!(def.max_ctx, None);
        assert_eq!(def.threads, None);
        assert_eq!(def.sampler, SamplerConfig::default());
        assert_eq!(def.seed, 42);
        assert!(def.add_bos);

        let full = parse_run_args(&s(&[
            "--prompt",
            "Hello world",
            "qwen.gguf",
            "--max-tokens",
            "16",
            "--max-ctx",
            "128",
            "--threads",
            "6",
            "--temp",
            "0.7",
            "--top-p",
            "0.9",
            "--top-k",
            "40",
            "--seed",
            "7",
            "--no-bos",
        ]))
        .expect("custom flags");
        assert_eq!(full.model_path, "qwen.gguf");
        assert_eq!(full.prompt, "Hello world");
        assert_eq!(full.max_tokens, 16);
        assert_eq!(full.max_ctx, Some(128));
        assert_eq!(full.threads, Some(6));
        assert_eq!(full.sampler.temperature, 0.7);
        assert_eq!(full.sampler.top_p, 0.9);
        assert_eq!(full.sampler.top_k, 40);
        assert_eq!(full.seed, 7);
        assert!(!full.add_bos);
    }

    #[test]
    fn rejects_invalid_args() {
        assert!(parse_run_args(&s(&[])).is_err());
        assert!(parse_run_args(&s(&["a.gguf", "b.gguf"])).is_err());
        assert!(parse_run_args(&s(&["a.gguf", "--bogus"])).is_err());
        assert!(parse_run_args(&s(&["a.gguf", "--prompt"])).is_err());
        assert!(parse_run_args(&s(&["a.gguf", "--max-tokens", "abc"])).is_err());
    }
}
