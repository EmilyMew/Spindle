//! Optional disk checkpointing for Mini Base. Capture internal cuts during one
//! ordinary prefill. On a hit only the suffix is embedded, routed and committed.
use super::super::mini_archive::{Session, Store, HISTORY, KV, PAGE, VISITS, WIDTHS};
use super::*;
use sha2::{Digest, Sha256};
use std::os::unix::fs::MetadataExt;

/// Archival activity during the last Mini prefill. No paths, keys or token IDs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MiniPrefixStatus {
    pub enabled: bool,
    /// No eligible prompt, incompatible expert policy or unavailable archive.
    pub bypassed: bool,
    pub reused_tokens: usize,
    pub stored_pages: usize,
    pub write_failed: bool,
}

pub(super) fn configured_store(dir: &Path, stream: &Stream) -> Result<Option<Store>> {
    let Some((path, budget)) = super::super::mini_archive::settings_from_env()? else {
        return Ok(None);
    };
    let caps = stream.metal_caps().ok_or(Error::Contract(
        "Mini prefix requires Metal device identity",
    ))?;
    // Local invalidation for the immutable, single-file checkpoint. Include the
    // executable and MLX image so a rebuild cannot pick up an old numeric policy.
    let mut hash = Sha256::new().chain_update(b"spindle-mini-archive-v1\0");
    for path in [
        dir.join(super::super::mini_layout::SHARD),
        dir.join("config.json"),
        dir.join("tokenizer.json"),
        std::env::current_exe()?,
        apxinf_mlx::loaded_library_path()?,
    ] {
        let metadata = path.metadata()?;
        for field in [
            metadata.dev(),
            metadata.ino(),
            metadata.len(),
            metadata.mtime() as u64,
            metadata.mtime_nsec() as u64,
            metadata.ctime() as u64,
            metadata.ctime_nsec() as u64,
        ] {
            hash.update(field.to_le_bytes());
        }
    }
    for value in [
        caps.device_name.as_str(),
        caps.architecture.as_str(),
        apxinf_mlx::runtime_version(),
    ] {
        hash.update(value.as_bytes());
        hash.update([0]);
    }
    hash.update([apxinf_mlx::banded_attn::is_nax_available(stream) as u8]);
    Ok(Some(Store::new(path, hash.finalize().into(), budget)?))
}

pub(super) struct Capture {
    writer: Option<Session>,
    // Raw convolution inputs at every missing interior boundary, in visit order.
    histories: Vec<Vec<Array>>,
    pub(super) work_rows: usize,
    pub(super) projection_rows: usize,
}

impl Capture {
    pub(super) fn record(
        &mut self,
        stream: &Stream,
        signals: [&Array; 4],
        real: usize,
    ) -> Result<()> {
        for (i, history) in self.histories.iter_mut().enumerate() {
            let end = (i + 1) * PAGE;
            let at = history.len();
            for (x, width) in signals.iter().zip(WIDTHS) {
                if end >= real || x.shape() != [1, self.work_rows, width] {
                    return Err(Error::Contract("Mini prefix history geometry"));
                }
                history.push(
                    x.slice_axis(1, end - 3, end)?
                        .cast(MlxDType::F32)?
                        .contiguous()?
                        .copy()?,
                );
            }
            // Do not retain the entire prefill graph until the archive write.
            stream.async_eval(&history[at..])?;
        }
        Ok(())
    }
}

pub(super) fn pad_rows(x: &Array, axis: usize, target: usize, stream: &Stream) -> Result<Array> {
    let mut shape = x.shape().to_vec();
    shape[axis] = target
        .checked_sub(shape[axis])
        .ok_or(Error::Contract("Mini padding extent"))?;
    if shape[axis] == 0 {
        return Ok(x.clone());
    }
    let zeros = Array::zeros(stream, &shape, x.dtype())?;
    Array::concat(&[x, &zeros], axis)
}

// Only the local arithmetic batch grows. The file reader and expert bank
// have already consumed the true top-k IDs. Extra lanes contribute zero.
pub(super) fn pad_local_experts(
    stream: &Stream,
    flat: Array,
    inds: Array,
    weights: Array,
    work: usize,
) -> Result<(Array, Array, Array)> {
    let n = flat.shape()[0];
    if n == 0 || n >= work || inds.shape() != [n, 8] || weights.shape() != [n, 8] {
        return Err(Error::Contract("Mini local expert extent"));
    }
    let local = inds.slice_axis(0, 0, 1)?.broadcast_to(&[work - n, 8])?;
    Ok((
        pad_rows(&flat, 0, work, stream)?,
        Array::concat(&[&inds, &local], 0)?,
        pad_rows(&weights, 0, work, stream)?,
    ))
}

impl MetalInkling2 {
    pub fn mini_prefix_status(&self) -> MiniPrefixStatus {
        self.mini_prefix_status
    }

    pub(super) fn begin_mini_prefix(&mut self, ids: &[u32]) -> Result<Option<Capture>> {
        self.last_prefix_reuse = 0;
        self.mini_prefix_status = MiniPrefixStatus::default();
        let Some(store) = &self.mini_archive else {
            return Ok(None);
        };
        self.mini_prefix_status.enabled = true;
        self.mini_prefix_status.bypassed = true;
        if ids
            .iter()
            .any(|&t| t as usize >= self.config.unpadded_vocab_size())
        {
            return Err(Error::Contract("Mini prefix input outside vocabulary"));
        }
        if self.weights.layers.len() != 24
            || self.cache.visits.len() != VISITS
            || !self.weights.layers.iter().all(|l| {
                matches!(&l.experts,
                LayerExperts::Cached(c) if c.supports_prefix_reuse())
            })
        {
            return Ok(None);
        }
        let Ok(mut session) = store.begin(ids) else {
            return Ok(None);
        };
        let Ok(pages) = session.read() else {
            return Ok(None);
        };
        let reuse = pages.len() * PAGE;
        if reuse > 0 {
            self.restore_mini_pages(pages)?;
        }
        self.mini_prefix_status.bypassed = false;
        self.mini_prefix_status.reused_tokens = reuse;
        self.last_prefix_reuse = reuse;
        let (work_rows, projection_rows) = super::super::mini_archive::work_shape(ids.len(), reuse);
        let histories = (0..session.missing())
            .map(|_| Vec::with_capacity(VISITS * 4))
            .collect();
        // Full hits no longer need the registry lock during inference.
        let writer = (session.missing() != 0).then_some(session);
        Ok(Some(Capture {
            writer,
            histories,
            work_rows,
            projection_rows,
        }))
    }

    fn restore_mini_pages(&mut self, pages: Vec<Vec<u8>>) -> Result<()> {
        let stream = self.stream().clone();
        let end = pages.len() * PAGE;
        for (i, bytes) in pages.into_iter().enumerate() {
            let mut pairs = bytes[..KV].chunks_exact(KV / VISITS);
            for visit in &mut self.cache.visits {
                let pair = pairs.next().ok_or(Error::Contract("Mini KV page"))?;
                let (k, v) = pair.split_at(pair.len() / 2);
                let array = |src: &[u8]| {
                    Array::from_bytes(&stream, &[1, 8, PAGE, 128], MlxDType::BF16, src)
                };
                visit.kv.update_and_fetch(&array(k)?, &array(v)?)?;
            }
            if (i + 1) * PAGE == end {
                // Earlier recurrent snapshots are superseded by the final cut.
                let mut tail = &bytes[KV..];
                for visit in &mut self.cache.visits {
                    if visit.kv.offset != end || visit.kv.base_pos != 0 || visit.kv.buf_len != end {
                        return Err(Error::Contract("Mini restored cursor"));
                    }
                    for (slot, width) in visit.conv.iter_mut().zip(WIDTHS) {
                        let (data, rest) = tail.split_at(3 * width * 4);
                        *slot = ConvSlotState::Array(Array::from_bytes(
                            &stream,
                            &[1, 3, width],
                            MlxDType::F32,
                            data,
                        )?);
                        tail = rest;
                    }
                }
                if !tail.is_empty() {
                    return Err(Error::Contract("Mini history page"));
                }
            }
            stream.eval(&self.cache.state_arrays())?;
        }
        Ok(())
    }

    pub(super) fn finish_mini_prefix(&mut self, capture: Capture) -> Result<()> {
        let Some(mut session) = capture.writer else {
            return Ok(());
        };
        for history in capture.histories {
            let start = session.hits() * PAGE;
            let end = start + PAGE;
            let mut planes = Vec::with_capacity(VISITS * 2);
            for visit in &self.cache.visits {
                let kv = &visit.kv;
                if kv.base_pos != 0 || kv.buf_len < end || kv.offset != kv.buf_len {
                    return Err(Error::Contract("Mini prefix KV cursor"));
                }
                for plane in [&kv.keys, &kv.values] {
                    let a = plane.as_ref().ok_or(Error::Contract("Mini missing KV"))?;
                    if a.dtype() != MlxDType::BF16 || a.shape() != [1, 8, kv.capacity, 128] {
                        return Err(Error::Contract("Mini prefix KV geometry"));
                    }
                    planes.push(a.slice_axis(2, start, end)?.contiguous()?);
                }
            }
            if history.len() != VISITS * 4 {
                return Err(Error::Contract("Mini history count"));
            }
            self.stream().eval(&planes)?;
            self.stream().eval(&history)?;
            let mut data = Vec::with_capacity(KV + HISTORY);
            for a in planes.iter().chain(&history) {
                data.extend_from_slice(&a.to_bytes()?);
            }
            if session.append(&data).is_err() {
                self.mini_prefix_status.write_failed = true;
                break;
            }
            self.mini_prefix_status.stored_pages += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prefix_attention(
        &self,
        start: usize,
        real: usize,
        layer: &LayerWeights,
        q: &Array,
        keys: &Array,
        values: &Array,
        rel: &Array,
        sink: &Array,
    ) -> Result<Array> {
        if keys.shape() != [1, 8, start + real, 128]
            || values.shape() != keys.shape()
            || q.dtype() != MlxDType::BF16
            || start % PAGE != 0
        {
            return Err(Error::Contract("Mini prefix attention extent"));
        }
        let qt = q.slice_axis(1, 0, real)?.transpose(&[0, 2, 1, 3])?;
        let rt = rel.slice_axis(1, 0, real)?;
        let st = sink.slice_axis(1, 0, real)?;
        if layer.window == 0 && apxinf_mlx::banded_attn::is_nax_available(self.stream()) {
            self.kernels
                .banded
                .nax_full_attention(&qt, keys, values, &rt, &st, layer.attn_scale)
        } else {
            self.kernels.banded.flash_banded_attention(
                &qt,
                keys,
                values,
                &rt,
                &st,
                layer.attn_scale,
                layer.window,
            )
        }
    }
}
