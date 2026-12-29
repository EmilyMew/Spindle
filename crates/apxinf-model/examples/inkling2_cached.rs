//! Header inspection or one short plain-text greedy request on original Mini Base.
//!
//! The shared driver reserves KV for the prompt and output limit. It reads a
//! checked ID for publication and keeps the device ID for the next requested
//! step. EOS and the output limit leave the last published token unconsumed.
//! Set `APXINF_MLX_SYNC_DECODE=1` to use synchronous host inputs instead.
#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("inkling2_cached requires Apple Silicon");
    std::process::exit(1);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use apxinf_core::Device;
    use apxinf_mlx::{memory_stats, reset_peak_memory, MlxBackend};
    use apxinf_model::{
        llm_trait::{LlmInput, LlmTrait},
        metal_inkling2::{inspect_mini_cached, MetalInkling2},
    };
    use apxinf_tokenizer::Tokenizer;
    use std::{path::Path, time::Instant};

    const MAX_NEW_TOKENS: usize = 25;

    let args: Vec<_> = std::env::args().skip(1).collect();
    if !matches!(args.as_slice(), [s,_] if s=="--inspect")
        && !matches!(args.as_slice(), [s,_,_] if s=="--run")
    {
        return Err("usage: inkling2_cached --inspect DIR | --run DIR PROMPT".into());
    }
    let dir = Path::new(&args[1]);
    let info = inspect_mini_cached(dir)?;
    println!("{info:?}");
    if args[0] == "--inspect" {
        return Ok(());
    }
    let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
    let ids = tokenizer.encode(&args[2])?;
    let archive = std::env::var_os("APXINF_INKLING2_MINI_PREFIX_DIR").is_some();
    let limit = if archive { 2048 } else { 128 };
    if !(1..=limit).contains(&ids.len()) {
        return Err(format!("expected 1..={limit} prompt tokens").into());
    }
    let backend = MlxBackend::new(0)?;
    reset_peak_memory()?;
    let mut model = MetalInkling2::load(dir, Device::Metal(0), backend, Some("mini-cached"))?;
    let eos = model.config().eos_token_id;
    let mut ttft = None;
    let mut first_interval = None;
    let mut total = std::time::Duration::ZERO;
    // The shared driver plans KV before prefill. Time publication through the
    // last token, excluding the subsequent stream drain and detokenization.
    let start = Instant::now();
    let (output, _) = model.generate_streaming(
        LlmInput::text(&ids),
        MAX_NEW_TOKENS,
        |_| {
            total = start.elapsed();
            match ttft {
                None => ttft = Some(total),
                Some(first) => {
                    first_interval.get_or_insert(total - first);
                }
            }
        },
        Some(eos),
    )?;
    let ttft = ttft.ok_or("expected at least one generated token")?;
    println!("prompt={} output={output:?}", ids.len());
    if archive {
        println!("prefix={:?}", model.mini_prefix_status());
    }
    println!(
        "ttft={ttft:?} first_decode={first_interval:?} decode={:?} total={total:?}",
        total - ttft
    );
    println!(
        "{:?} {:?}",
        model.mini_cache_stats().unwrap(),
        memory_stats()?
    );
    if let Some(visits) = model.mini_cache_visits() {
        for v in visits {
            println!("{v:?}");
        }
    }
    println!("{}", tokenizer.decode(&output)?);
    Ok(())
}
