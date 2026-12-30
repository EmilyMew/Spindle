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
fn mini_attention_window_matches_eager_and_next() -> Result<()> {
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
    let mut direct = reference.clone();
    let bad = history.cast(bf)?;
    assert!(mini_attention_window(&glue, &h, &w, &bad, scale, &h, false).is_err());
    let multi = Array::zeros(&stream, &[1, 2, C], bf)?;
    assert!(mini_attention_window(&glue, &multi, &w, &history, scale, &multi, true).is_err());

    let rows = mini_history_rows(&direct, C)?;
    assert!(glue
        .conv_decode_residual_start(&multi, &w, &rows, scale, &multi, true)
        .is_err());
    assert!(glue
        .conv_decode_residual_start(&h, &w, &rows, scale, &rows[0], false)
        .is_err());
    let short = Array::zeros(&stream, &[C, 3], bf)?;
    assert!(glue
        .conv_decode_residual_start(&h, &short, &rows, scale, &h, false)
        .is_err());
    let mut bad_rows = rows;
    bad_rows[1] = h.clone();
    assert!(glue
        .conv_decode_residual_start(&h, &w, &bad_rows, scale, &h, true)
        .is_err());

    // Use one kernel cache, but roll each mode's own history through both
    // residual branches. A full window and a direct next state differ in size.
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
        let rows = mini_history_rows(&direct, C)?;
        let (res, next) = glue.conv_decode_residual_start(&a, &w, &rows, scale, &h, boundary)?;
        assert_eq!(actual.shape(), &[1, 1, C]);
        assert_eq!(actual.dtype(), MlxDType::F32);
        assert_eq!(xp.shape(), &[1, 4, C]);
        assert_eq!(xp.dtype(), MlxDType::F32);
        assert_eq!(res.shape(), &[1, 1, C]);
        assert_eq!(res.dtype(), MlxDType::F32);
        assert_eq!(next.shape(), &[1, 3, C]);
        assert_eq!(next.dtype(), MlxDType::F32);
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
        assert!(
            res.to_bytes()? == expected.to_bytes()?,
            "direct residual at step {step}"
        );
        assert!(
            next.to_bytes()? == reference.to_bytes()?,
            "direct history at step {step}"
        );
        direct = next;
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon with Metal"]
fn mini_sliding_kv_matches_eager() -> Result<()> {
    const C: usize = 1024;
    let stream = Stream::metal(0)?;
    let glue = LoopGlueKernels::new(stream.clone());
    let data = |shape: &[usize], seed: usize| {
        let values: Vec<_> = (0..shape.iter().product::<usize>())
            .map(|i| (((i * 37 + seed) % 251) as f32 - 125.0) / 128.0)
            .collect();
        Array::from_f32(&stream, shape, &values)
    };
    let bf = MlxDType::BF16;
    let weights = [data(&[C, 4], 13)?.cast(bf)?, data(&[C, 4], 59)?.cast(bf)?];
    let mut reference = [data(&[1, 3, C], 7)?, data(&[1, 3, C], 89)?];
    let mut history = reference.clone();
    let scale = 1.0 / 5.0_f32.sqrt();
    let x = data(&[1, 1, C], 42)?.cast(bf)?;
    let bad = history[0].cast(bf)?;
    assert!(mini_sliding_conv(&glue, &x, &weights[0], &bad, scale).is_err());
    let short = weights[1].slice_axis(1, 0, 3)?;
    assert!(mini_sliding_conv(&glue, &x, &short, &history[1], scale).is_err());

    // Roll both histories twice, alternating packed and interleaved K/V views.
    for step in 0..6 {
        let owner = data(&[1, 1, 2 * C], 41 * step)?.cast(bf)?;
        for lane in 0..2 {
            let x = if step % 2 == 0 {
                owner.slice_axis(2, lane * C, (lane + 1) * C)?
            } else {
                owner.slice_strided(&[0, 0, lane], &[1, 1, 2 * C], &[1, 1, 2])?
            };
            let w = &weights[lane];
            let (expected, window) = static_conv_eager(&x, w, &reference[lane], scale)?;
            let (actual, xp) = mini_sliding_conv(&glue, &x, w, &history[lane], scale)?;
            assert_eq!(actual.shape(), &[1, 1, C]);
            assert_eq!(actual.dtype(), bf);
            assert_eq!(xp.shape(), &[1, 4, C]);
            assert_eq!(xp.dtype(), MlxDType::F32);
            assert!(
                actual.to_bytes()? == expected.to_bytes()?,
                "output at step {step}, lane {lane}"
            );
            assert!(
                xp.to_bytes()? == window.to_bytes()?,
                "window at step {step}, lane {lane}"
            );
            reference[lane] = window.slice_axis(1, 1, 4)?.copy()?;
            history[lane] = xp.slice_axis(1, 1, 4)?.copy()?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon and original INKLING2_BASE_DIR"]
fn mini_cached_streaming_mlp_tail_parity() -> Result<()> {
    streaming_parity(
        &[SlidingKv::Eager],
        &[
            (AttentionStart::Eager, MlpTail::Eager),
            (AttentionStart::Eager, MlpTail::Fused),
        ],
    )
}

const ATTENTION_TAIL_MODES: &[(AttentionStart, MlpTail)] = &[
    (AttentionStart::Eager, MlpTail::Eager),
    (AttentionStart::FusedWindow, MlpTail::Eager),
    (AttentionStart::FusedNext, MlpTail::Eager),
    (AttentionStart::Eager, MlpTail::Fused),
    (AttentionStart::FusedWindow, MlpTail::Fused),
    (AttentionStart::FusedNext, MlpTail::Fused),
];

fn assert_attention_visits(model: &MetalInkling2, decode_steps: usize) {
    let visits = decode_steps * 48;
    let expected = match model.mini_attn_start {
        AttentionStart::Eager => (0, 0),
        AttentionStart::FusedWindow => (visits, 0),
        AttentionStart::FusedNext => (0, visits),
    };
    assert_eq!(
        (
            model.attention_window_visits.get(),
            model.attention_next_visits.get()
        ),
        expected,
    );
}

#[test]
#[ignore = "requires Apple Silicon and original INKLING2_BASE_DIR"]
fn mini_cached_streaming_attention_window_parity() -> Result<()> {
    streaming_parity(&[SlidingKv::Eager], ATTENTION_TAIL_MODES)
}

#[test]
#[ignore = "requires Apple Silicon and original INKLING2_BASE_DIR"]
fn mini_cached_streaming_sliding_kv_parity() -> Result<()> {
    streaming_parity(&[SlidingKv::Eager, SlidingKv::Split], ATTENTION_TAIL_MODES)
}

fn streaming_parity(
    kv_modes: &[SlidingKv],
    other_modes: &[(AttentionStart, MlpTail)],
) -> Result<()> {
    let modes: Vec<_> = kv_modes
        .iter()
        .flat_map(|&kv| {
            other_modes
                .iter()
                .map(move |&(start, tail)| (kv, start, tail))
        })
        .collect();
    let dir = std::path::PathBuf::from(std::env::var_os("INKLING2_BASE_DIR").unwrap());
    let backend = MlxBackend::new(0)?;
    let mut model = MetalInkling2::load(&dir, Device::Metal(0), backend, Some("mini-cached"))?;
    let tokens = [1u32, 2, 3, 4];
    // Exercise the real streaming driver, including reset and a one-token prompt.
    // Set the switches on this instance only. Never mutate the process environment.
    for prompt in [&tokens[..1], &tokens[..]] {
        let mut observations = Vec::new();
        for &(kv, start, tail) in &modes {
            model.mini_sliding_kv = kv;
            model.split_kv_visits.set(0);
            model.mini_attn_start = start;
            model.mini_mlp_tail = tail;
            model.attention_window_visits.set(0);
            model.attention_next_visits.set(0);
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
            // Each decode visits 40 sliding and 8 global attention slots.
            let split = if kv == SlidingKv::Split { 4 * 40 } else { 0 };
            assert_eq!(model.split_kv_visits.get(), split);
            assert_attention_visits(&model, 4);
            let expected = if tail == MlpTail::Fused { 4 * 48 } else { 0 };
            assert_eq!(model.fused_tail_visits.get(), expected);
            let routes = model.parity_routes.borrow_mut().take().unwrap();
            assert_eq!(routes.len(), end * 48 * 8);
            let stats = model.mini_cache_stats().unwrap();
            assert_eq!(stats.decode_slots, 4 * 48 * 8);
            let mut history = Sha256::new();
            for visit in &model.cache.visits {
                assert_eq!(visit.kv.offset, end);
                // Compare only valid cache positions, excluding unused capacity.
                assert_eq!(visit.kv.buf_len, end);
                for plane in [&visit.kv.keys, &visit.kv.values] {
                    let valid = plane.as_ref().unwrap().slice_axis(2, 0, end)?;
                    assert_eq!(valid.shape(), &[1, 8, end, 128]);
                    assert_eq!(valid.dtype(), MlxDType::BF16);
                    history.update(valid.contiguous()?.to_bytes()?);
                }
                for (slot, width) in [1024, 1024, 2304, 2304].into_iter().enumerate() {
                    let state = visit.conv[slot].as_array(model.stream(), 3, width)?;
                    assert_eq!(state.shape(), &[1, 3, width]);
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

/// Compare a cold archive write, a partial fork, both warm hits and a page-aligned prompt
/// with fresh whole-prompt computation. The temporary store is isolated from the user cache.
#[test]
#[ignore = "requires Apple Silicon, original INKLING2_BASE_DIR and cold/304"]
fn mini_cached_archive_parity() -> Result<()> {
    use super::super::mini_archive::Store;
    let dir = std::path::PathBuf::from(std::env::var_os("INKLING2_BASE_DIR").unwrap());
    let backend = MlxBackend::new(0)?;
    let mut model =
        MetalInkling2::load(&dir, Device::Metal(0), backend.clone(), Some("mini-cached"))?;
    let root = tempfile::tempdir()?;
    let a: Vec<u32> = (1..=257).collect();
    let mut b: Vec<u32> = (1..=265).collect();
    b[128] = 902;
    let page_aligned = &a[..256];
    let configured = model.mini_attn_start;
    // Fresh reference runs do not access the archive. Check the last projection,
    // every decoded distribution and valid KV/conv state after each step.
    type Snapshot = ([u8; 32], Vec<u32>);
    let mut run = |ids: &[u32], expected: Option<(usize, usize)>, start| -> Result<Snapshot> {
        model.mini_attn_start = start;
        model.attention_window_visits.set(0);
        model.attention_next_visits.set(0);
        model.mini_archive = match expected {
            None => None,
            Some(_) => Some(Store::new(root.path().join("prefix"), [1; 32], 1 << 30)?),
        };
        model.reset();
        model.prewarm_decode(ids.len(), 4);
        *model.parity_routes.borrow_mut() = Some(Vec::new());
        let mut result = model.prefill(LlmInput::text(ids))?;
        let status = model.mini_prefix_status();
        let (reuse, stored) = expected.unwrap_or_default();
        assert_eq!(
            status,
            MiniPrefixStatus {
                enabled: expected.is_some(),
                reused_tokens: reuse,
                stored_pages: stored,
                ..Default::default()
            }
        );
        assert_eq!(model.last_reused_prompt_tokens(), reuse);
        let mut hash = Sha256::new();
        let mut observed = Vec::new();
        for step in 0..4 {
            assert_attention_visits(&model, step);
            let end = ids.len() + step;
            let logits = backend.array(&result)?;
            hash.update(logits.to_bytes()?);
            let next = logits.argmax(1)?.to_u32_scalar()?;
            for visit in &model.cache.visits {
                assert_eq!((visit.kv.offset, visit.kv.buf_len), (end, end));
                for plane in [&visit.kv.keys, &visit.kv.values] {
                    hash.update(
                        plane
                            .as_ref()
                            .unwrap()
                            .slice_axis(2, 0, end)?
                            .contiguous()?
                            .to_bytes()?,
                    );
                }
                for (slot, width) in visit.conv.iter().zip([1024, 1024, 2304, 2304]) {
                    hash.update(
                        slot.as_array(model.stream(), 3, width)?
                            .contiguous()?
                            .to_bytes()?,
                    );
                }
            }
            let routes = std::mem::take(model.parity_routes.borrow_mut().as_mut().unwrap());
            let rows = if step == 0 { ids.len() - reuse } else { 1 };
            assert_eq!(routes.len(), 48 * rows * 8);
            observed.extend(routes);
            if step < 3 {
                result = model.forward(&[next], end as u32)?;
            }
        }
        Ok((hash.finalize().into(), observed))
    };
    let baseline_a = run(&a, None, configured)?;
    let baseline_b = run(&b, None, configured)?;
    let aligned = run(page_aligned, None, configured)?;
    for (prompt, reference, reuse, writes) in [
        (a.as_slice(), &baseline_a, 0usize, 2),
        (b.as_slice(), &baseline_b, 128, 1),
        (b.as_slice(), &baseline_b, 256, 0),
        (a.as_slice(), &baseline_a, 256, 0),
        (page_aligned, &aligned, 0, 1),
        (page_aligned, &aligned, 128, 0),
    ] {
        let mut expected = Vec::new();
        let prefill = 48 * prompt.len() * 8;
        for visit in reference.1[..prefill].chunks_exact(prompt.len() * 8) {
            expected.extend_from_slice(&visit[reuse * 8..]);
        }
        expected.extend_from_slice(&reference.1[prefill..]);
        // Reopen the same two pages for both the one- and nine-token suffixes.
        // The attention choice may change only the subsequent decode work.
        let modes = if reuse == 256 {
            &[
                AttentionStart::Eager,
                AttentionStart::FusedWindow,
                AttentionStart::FusedNext,
            ][..]
        } else {
            std::slice::from_ref(&configured)
        };
        for &start in modes {
            let (actual, routes) = run(prompt, Some((reuse, writes)), start)?;
            assert_eq!(
                actual,
                reference.0,
                "{start:?} prompt={} reuse={reuse}",
                prompt.len()
            );
            assert_eq!(
                routes,
                expected,
                "{start:?} prompt={} reuse={reuse}",
                prompt.len()
            );
        }
    }
    Ok(())
}
