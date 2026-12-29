//! Device-only parity checks. Serial loads, no benchmark timings.
use super::*;
use sha2::{Digest, Sha256};

#[derive(Debug)]
struct Frame {
    routes: Vec<u32>,
    logits: [u8; 32],
    token: u32,
}

fn capture(dir: &Path, variant: &str) -> Result<Vec<Frame>> {
    let backend = MlxBackend::new(0)?;
    let mut model = MetalInkling2::load(dir, Device::Metal(0), backend.clone(), Some(variant))?;
    *model.parity_routes.borrow_mut() = Some(Vec::new());
    let mut frames = Vec::new();
    // Reuse the instance to exercise request reset. No external prompt corpus.
    for n in [32usize, 64] {
        // The resident reset() intentionally preserves prefixes.
        model.invalidate_cache();
        let prompt: Vec<_> = (1..=n as u32).collect();
        let mut token = 0;
        for step in 0..=24 {
            let input = if step == 0 {
                &prompt[..]
            } else {
                std::slice::from_ref(&token)
            };
            let pos = if step == 0 { 0 } else { n + step - 1 };
            let output = model.forward(input, pos as u32)?;
            let logits = backend.array(&output)?;
            let last = logits.slice_axis(0, input.len() - 1, input.len())?;
            let next = last.argmax(1)?.to_u32_scalar()?;
            let routes = std::mem::take(model.parity_routes.borrow_mut().as_mut().unwrap());
            assert_eq!(routes.len(), 48 * 8 * input.len());
            frames.push(Frame {
                routes,
                logits: Sha256::digest(logits.to_bytes()?).into(),
                token: next,
            });
            token = next;
        }
        if let Some(stats) = model.mini_cache_stats() {
            assert_eq!(stats.decode_slots, 24 * 48 * 8);
            assert!(stats.misses <= stats.decode_slots && stats.prefill_bytes > 0);
            let seeded =
                super::super::MiniOptions::from_env()?.seed != super::super::MiniSeed::Cold;
            assert_eq!(stats.seed_bytes > 0, seeded);
            assert!(stats.redeemed_bytes + stats.discarded_seed_bytes <= stats.seed_bytes);
            assert!(stats.slot_bytes > 0 && stats.prepared_fixed_bytes > 0);
            if let Some(visits) = model.mini_cache_visits() {
                assert_eq!(visits.len(), 25 * 48);
                for (i, v) in visits.iter().enumerate() {
                    assert_eq!(v.step, (i / 48) as u64);
                    assert_eq!((v.layer, v.pass), model.schedule[i % 48]);
                    if let Some(s) = v.decode {
                        assert_eq!(s.misses + s.hits + s.redeemed, 8);
                    }
                    assert_eq!(v.decode.is_none(), i < 48);
                }
                assert_eq!(
                    visits.iter().map(|v| v.read_bytes).sum::<u64>(),
                    stats.prefill_bytes + stats.decode_bytes
                );
                assert_eq!(
                    visits.iter().map(|v| v.seed_bytes).sum::<u64>(),
                    stats.seed_bytes
                );
            }
        }
    }
    Ok(frames)
}

#[test]
#[ignore = "requires Apple Silicon and original INKLING2_BASE_DIR"]
fn mini_cached_matches_eager() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("INKLING2_BASE_DIR").unwrap());
    let resident = capture(&dir, "nvfp4-mixed")?;
    apxinf_mlx::clear_cache()?;
    let cached = capture(&dir, "mini-cached")?;
    assert_eq!(resident.len(), cached.len());
    for (i, (a, b)) in resident.iter().zip(cached).enumerate() {
        if let Some(j) = a.routes.iter().zip(&b.routes).position(|(x, y)| x != y) {
            panic!(
                "route divergence at frame {i}, index {j}: {} vs {}",
                a.routes[j], b.routes[j]
            );
        }
        assert_eq!(a.logits, b.logits, "logit bytes at frame {i}");
        assert_eq!(a.token, b.token, "greedy token at frame {i}");
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon with Metal"]
fn mini_attention_window_matches_eager() -> Result<()> {
    const C: usize = 2304;
    let stream = Stream::metal(0)?;
    let glue = LoopGlueKernels::new(stream.clone());
    let values = |n: usize, offset: usize| -> Vec<f32> {
        (0..n)
            .map(|i| (((i * 73 + offset) % 251) as f32 - 125.0) / 71.0)
            .collect()
    };
    let bf = MlxDType::BF16;
    let w = Array::from_f32(&stream, &[C, 4], &values(C * 4, 31))?.cast(bf)?;
    let h = Array::from_f32(&stream, &[1, 1, C], &values(C, 97))?.cast(bf)?;
    let scale = 1.0 / 5.0_f32.sqrt();
    let mut reference = Array::from_f32(&stream, &[1, 3, C], &values(C * 3, 11))?;
    let mut history = reference.clone();
    let bad = history.cast(bf)?;
    assert!(mini_attention_window(&glue, &h, &w, &bad, scale, &h, false).is_err());
    let multi = Array::zeros(&stream, &[1, 2, C], bf)?;
    assert!(mini_attention_window(&glue, &multi, &w, &history, scale, &multi, true).is_err());

    // Exercise both residual branches through two full history rollovers.
    for step in 0..6 {
        let a = Array::from_f32(&stream, &[1, 1, C], &values(C, step * 47))?.cast(bf)?;
        let boundary = step % 2 == 0;
        let (conv, window) = static_conv_eager(&a, &w, &reference, scale)?;
        let expected = if boundary {
            conv.cast(MlxDType::F32)?
        } else {
            h.cast(MlxDType::F32)?.add(&conv.cast(MlxDType::F32)?)?
        };
        let (actual, xp) = mini_attention_window(&glue, &a, &w, &history, scale, &h, boundary)?;
        assert_eq!(actual.shape(), &[1, 1, C]);
        assert_eq!(actual.dtype(), MlxDType::F32);
        assert_eq!(xp.shape(), &[1, 4, C]);
        assert_eq!(xp.dtype(), MlxDType::F32);
        assert!(
            actual.to_bytes()? == expected.to_bytes()?,
            "attention residual at step {step}"
        );
        assert!(
            xp.to_bytes()? == window.to_bytes()?,
            "window at step {step}"
        );
        reference = window.slice_axis(1, 1, 4)?.copy()?;
        history = xp.slice_axis(1, 1, 4)?.copy()?;
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon and original INKLING2_BASE_DIR"]
fn mini_cached_streaming_mlp_tail_parity() -> Result<()> {
    streaming_parity(&[
        (AttentionStart::Eager, MlpTail::Eager),
        (AttentionStart::Eager, MlpTail::Fused),
    ])
}

#[test]
#[ignore = "requires Apple Silicon and original INKLING2_BASE_DIR"]
fn mini_cached_streaming_attention_window_parity() -> Result<()> {
    streaming_parity(&[
        (AttentionStart::Eager, MlpTail::Eager),
        (AttentionStart::FusedWindow, MlpTail::Eager),
        (AttentionStart::Eager, MlpTail::Fused),
        (AttentionStart::FusedWindow, MlpTail::Fused),
    ])
}

fn streaming_parity(modes: &[(AttentionStart, MlpTail)]) -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("INKLING2_BASE_DIR").unwrap());
    let backend = MlxBackend::new(0)?;
    let mut model = MetalInkling2::load(&dir, Device::Metal(0), backend, Some("mini-cached"))?;
    let tokens = [1u32, 2, 3, 4];
    // Exercise the real streaming driver, including reset and a one-token prompt.
    // Set both switches on this instance only. Never mutate the process environment.
    for prompt in [&tokens[..1], &tokens[..]] {
        let mut observations = Vec::new();
        for &(start, tail) in modes {
            model.mini_attn_start = start;
            model.mini_mlp_tail = tail;
            model.attention_window_visits.set(0);
            model.fused_tail_visits.set(0);
            *model.parity_routes.borrow_mut() = Some(Vec::new());
            let mut published = Vec::new();
            let (output, _) = model.generate_streaming(
                LlmInput::text(prompt),
                5,
                |token| published.push(token),
                None,
            )?;
            assert_eq!(published, output);
            assert_eq!(published.len(), 5);
            let end = prompt.len() + 4;
            let windows = match start {
                AttentionStart::Eager => 0,
                AttentionStart::FusedWindow => 4 * 48,
            };
            assert_eq!(model.attention_window_visits.get(), windows);
            let expected = if tail == MlpTail::Fused { 4 * 48 } else { 0 };
            assert_eq!(model.fused_tail_visits.get(), expected);
            let routes = model.parity_routes.borrow_mut().take().unwrap();
            assert_eq!(routes.len(), end * 48 * 8);
            let stats = model.mini_cache_stats().unwrap();
            assert_eq!(stats.decode_slots, 4 * 48 * 8);
            let mut history = Sha256::new();
            for visit in &model.cache.visits {
                assert_eq!(visit.kv.offset, end);
                for slot in [2, 3] {
                    let state = visit.conv[slot].as_array(model.stream(), 3, 2304)?;
                    assert_eq!(state.shape(), &[1, 3, 2304]);
                    assert_eq!(state.dtype(), MlxDType::F32);
                    history.update(state.to_bytes()?);
                }
            }
            let cache = (
                stats.decode_bytes,
                stats.hits,
                stats.misses,
                stats.evictions,
            );
            observations.push((published, routes, cache, history.finalize()));
        }
        for (mode, other) in modes.iter().zip(&observations).skip(1) {
            assert_eq!(
                &observations[0],
                other,
                "mode {mode:?}, prompt length {}",
                prompt.len()
            );
        }
    }
    Ok(())
}
