//! Header inspection or one short plain-text greedy request on original Mini Base.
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
    if !(1..=128).contains(&ids.len()) {
        return Err("expected 1..=128 prompt tokens".into());
    }
    let backend = MlxBackend::new(0)?;
    reset_peak_memory()?;
    let mut model =
        MetalInkling2::load(dir, Device::Metal(0), backend.clone(), Some("mini-cached"))?;
    let mut output = Vec::new();
    let start = Instant::now();
    model.prewarm_decode(ids.len(), MAX_NEW_TOKENS);
    let logits = model.prefill(LlmInput::text(&ids))?;
    let mut id = backend.array(&logits)?.argmax(1)?.to_u32_scalar()?;
    let ttft = start.elapsed();
    output.push(id);
    let mut first_interval = None;
    // Prefill already produced the first token.
    for step in 0..(MAX_NEW_TOKENS - 1) {
        if id == model.config().eos_token_id {
            break;
        }
        let logits = model.forward(&[id], (ids.len() + step) as u32)?;
        id = backend.array(&logits)?.argmax(1)?.to_u32_scalar()?;
        first_interval.get_or_insert_with(|| start.elapsed() - ttft);
        output.push(id);
    }
    let total = start.elapsed();
    println!("prompt={} output={output:?}", ids.len());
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
