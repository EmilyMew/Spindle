//! Original Mini Base. One eager text request, one slot bank per physical layer.
//! File reads create fresh arrays. Decode can use functional plane updates
//! or independently owned, immutable expert rows.
use super::{
    config::QuantSpec,
    mini_layout::{self, FillMode, Layout, MiniInfo, Options, Ranking, Seed, Span, SHARD},
    weights::{ExpertProjWeight, LayerExperts},
    Config,
};
use apxinf_core::{Error, Result};
use apxinf_loader::experts::{ExpertSlots, Fill, Phase, VisitStats};
use apxinf_mlx::{Array, FileRows, MetalFiles, MlxDType, Stream};
use std::time::{Duration, Instant};
use std::{
    cell::RefCell, collections::HashMap, fs::File, os::unix::fs::FileExt, path::Path, rc::Rc,
};

pub(super) fn validate(c: &Config) -> Result<()> {
    let t = &c.text_config;
    if c.model_type != "inkling2_loop"
        || c.is_mlx_quantized()
        || (
            t.num_hidden_layers,
            t.hidden_size,
            t.intermediate_size,
            t.n_routed_experts,
            t.num_experts_per_tok,
            t.n_shared_experts,
        ) != (24, 2304, 1152, 128, 8, 0)
        || !matches!(&t.loop_config,Some(l) if (l.core_start,l.core_end,l.num_passes)==(6,18,3) && !l.is_varloop)
        || (
            t.vocab_size,
            t.num_attention_heads,
            t.num_key_value_heads,
            t.head_dim,
            t.n_layers_per_attn_res_block,
            t.sconv_kernel_size,
        ) != (201024, 24, 8, 128, 6, 4)
    {
        return Err(Error::Contract(
            "mini-cached requires original looped Inkling-2-Mini Base",
        ));
    }
    Ok(())
}

pub fn inspect_mini_cached(dir: &Path) -> Result<MiniInfo> {
    super::mini_archive::settings_from_env()?;
    let fill = FillMode::from_env()?;
    mini_layout::SlidingKv::from_env()?;
    mini_layout::AttentionStart::from_env()?;
    mini_layout::MlpTail::from_env()?;
    let config = Config::from_json(&std::fs::read_to_string(dir.join("config.json"))?)?;
    validate(&config)?;
    let options = Options::from_env()?;
    fill.validate_seed(options.seed)?;
    Ok(Layout::scan(dir, options)?.info)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    /// Logical fixed tensor bytes after sanitization, before model assembly.
    pub prepared_fixed_bytes: u64,
    /// Logical slot capacity. In rows mode only filled slots own arrays.
    pub slot_bytes: u64,
    pub prefill_bytes: u64,
    pub decode_bytes: u64,
    pub seed_bytes: u64,
    pub decode_slots: u64,
    pub misses: u64,
    pub hits: u64,
    pub redeemed_bytes: u64,
    pub discarded_seed_bytes: u64,
    pub evictions: u64,
}

/// Request-local diagnostics. Step zero is prefill, passes are zero based.
/// Elapsed time covers host-side gather, including route download and waits.
#[derive(Clone, Debug)]
pub struct CacheVisit {
    pub layer: usize,
    pub pass: usize,
    pub step: u64,
    pub read_bytes: u64,
    pub seed_bytes: u64,
    pub decode: Option<VisitStats>,
    pub elapsed: Duration,
}

enum BankStorage {
    Planes(Vec<Array>),
    Rows(Vec<Option<[Array; 4]>>),
}

struct Bank {
    trace: Option<Vec<CacheVisit>>,
    prompt: [usize; 128],
    map: ExpertSlots,
    storage: BankStorage,
    owners: Vec<u32>,
    stats: CacheStats,
}

pub(super) struct CachedExperts {
    files: Rc<MetalFiles>,
    fields: Vec<FileRows>,
    spec: QuantSpec,
    global: Option<[Array; 2]>,
    seed: Seed,
    ranking: Ranking,
    fill: FillMode,
    period: u8,
    layer: usize,
    cap: usize,
    prepared_fixed_bytes: u64,
    row_bytes: u64,
    state: RefCell<Bank>,
}

fn empty_map(cap: usize, ids: &[usize]) -> Result<ExpertSlots> {
    let mut map = ExpertSlots::new(128, cap, 8)?;
    map.prime(ids)?;
    Ok(map)
}

pub(super) fn load(
    stream: &Stream,
    dir: &Path,
    config: &Config,
) -> Result<(HashMap<String, Array>, Vec<LayerExperts>)> {
    validate(config)?;
    let fill = FillMode::from_env()?;
    let options = Options::from_env()?;
    fill.validate_seed(options.seed)?;
    let layout = Layout::scan(dir, options)?;
    let path = dir.join(SHARD);
    let tiny = File::open(&path)?;
    let files = Rc::new(MetalFiles::open(stream, &[path])?);
    let mut raw = HashMap::new();
    // Do not load the full shard then discard experts. Metal I/O requires
    // >256 byte destinations, so read tiny scalars via the same file offsets.
    for (name, t) in layout.fixed {
        let dtype = if t.dtype == "BF16" {
            MlxDType::BF16
        } else {
            MlxDType::F32
        };
        let offset = layout.base + t.data_offsets[0];
        let size = t.data_offsets[1] - t.data_offsets[0];
        let array = if size <= 256 {
            let mut bytes = vec![0; size];
            tiny.read_exact_at(&mut bytes, offset as u64)?;
            Array::from_bytes(stream, &t.shape, dtype, &bytes)?
        } else {
            let mut shape = vec![1];
            shape.extend_from_slice(&t.shape);
            let f = FileRows {
                file: 0,
                offset,
                shape,
                dtype,
            };
            files.read_rows(&[f], &[0])?.remove(0).reshape(&t.shape)?
        };
        raw.insert(name, array);
    }
    let mut fixed = super::weights::sanitize_original_weights(stream, config, raw, true)?;
    let prepared: usize = fixed
        .values()
        .map(|a| a.numel() * a.dtype().size_in_bytes())
        .sum();
    layout.info.plan.check_budget(prepared)?;
    let tracing = match std::env::var("APXINF_INKLING2_TRACE") {
        Ok(v) if v == "1" => true,
        Ok(v) if v == "0" => false,
        Err(std::env::VarError::NotPresent) => false,
        _ => return Err(Error::Contract("expected Mini trace 0 or 1")),
    };
    let mut layers = Vec::new();
    for (i, fields) in layout.planes.into_iter().enumerate() {
        let spec = if i < 20 {
            QuantSpec::NVFP4
        } else {
            QuantSpec::MXFP8
        };
        let global = if i < 20 {
            let mut take = |p: &str| {
                fixed
                    .remove(&format!("model.layers.{i}.mlp.experts.{p}.global_scale"))
                    .ok_or(Error::Contract("missing Mini global scale"))
            };
            Some([take("w13")?, take("w2")?])
        } else {
            None
        };
        let cap = layout.info.plan.capacity(i);
        let mut planes = Vec::new();
        let mut rows = Vec::new();
        let mut row_bytes = 0;
        for (j, t) in fields.into_iter().enumerate() {
            // Interpret the original byte carriers bitwise, with no requantization.
            let mut shape = t.shape;
            let dtype = if j % 2 == 0 {
                shape[2] /= 4;
                MlxDType::U32
            } else {
                MlxDType::U8
            };
            row_bytes += ((t.data_offsets[1] - t.data_offsets[0]) / 128) as u64;
            if fill != FillMode::Rows {
                planes.push(Array::zeros(stream, &[cap, shape[1], shape[2]], dtype)?);
            }
            rows.push(FileRows {
                file: 0,
                offset: layout.base + t.data_offsets[0],
                shape,
                dtype,
            });
        }
        let storage = if fill == FillMode::Rows {
            BankStorage::Rows(vec![None; cap])
        } else {
            stream.eval(&planes)?;
            BankStorage::Planes(planes)
        };
        let state = RefCell::new(Bank {
            prompt: [0; 128],
            trace: tracing.then(Vec::new),
            map: empty_map(cap, &[])?,
            storage,
            owners: vec![0; cap],
            stats: CacheStats::default(),
        });
        layers.push(LayerExperts::Cached(Box::new(CachedExperts {
            files: files.clone(),
            fields: rows,
            spec,
            global,
            seed: options.seed,
            ranking: layout.info.ranking,
            fill,
            layer: i,
            period: if (6..18).contains(&i) { 3 } else { 1 },
            cap,
            prepared_fixed_bytes: prepared as u64,
            row_bytes,
            state,
        })));
    }
    Ok((fixed, layers))
}

type ProjectionPair = (ExpertProjWeight, ExpertProjWeight, Array);

impl CachedExperts {
    pub(super) fn supports_prefix_reuse(&self) -> bool {
        self.seed == Seed::Cold && self.ranking == Ranking::Decayed
    }

    pub(super) fn reset(&self) -> Result<()> {
        let mut bank = self.state.borrow_mut();
        bank.prompt.fill(0);
        if let Some(trace) = &mut bank.trace {
            trace.clear();
        }
        bank.map = empty_map(self.cap, &[])?;
        if let BankStorage::Rows(rows) = &mut bank.storage {
            rows.fill(None);
            bank.owners.fill(0);
        }
        bank.stats = CacheStats::default();
        Ok(())
    }
    pub(super) fn append_trace(&self, out: &mut Vec<CacheVisit>) -> Option<()> {
        out.extend_from_slice(self.state.borrow().trace.as_ref()?);
        Some(())
    }
    pub(super) fn stats(&self) -> CacheStats {
        CacheStats {
            prepared_fixed_bytes: self.prepared_fixed_bytes,
            slot_bytes: self.cap as u64 * self.row_bytes,
            ..self.state.borrow().stats
        }
    }

    fn project(
        &self,
        stream: &Stream,
        planes: &[Array],
        owners: &[u32],
        local: &[u32],
        shape: &[usize],
    ) -> Result<ProjectionPair> {
        let idx = Array::from_u32(stream, &[owners.len()], owners)?;
        let projection = |i: usize| -> Result<ExpertProjWeight> {
            let global_scale = self
                .global
                .as_ref()
                .map(|g| g[i].take(&idx, 0))
                .transpose()?;
            Ok(ExpertProjWeight {
                weight: planes[2 * i].clone(),
                scales: planes[2 * i + 1].clone(),
                biases: None,
                global_scale,
                mode: self.spec.mode,
                bits: self.spec.bits,
                group_size: self.spec.group_size,
            })
        };
        Ok((
            projection(0)?,
            projection(1)?,
            Array::from_u32(stream, shape, local)?,
        ))
    }

    pub(super) fn gather(
        &self,
        stream: &Stream,
        indices: &Array,
        prefill: bool,
        pass: usize,
    ) -> Result<ProjectionPair> {
        let start = self.state.borrow().trace.as_ref().map(|_| Instant::now());
        let last_pass = pass + 1 == self.period as usize;
        let ids = indices.to_u32_vec()?;
        if ids.is_empty()
            || ids.len() % 8 != 0
            || ids.iter().any(|&x| x >= 128)
            || ids
                .chunks_exact(8)
                .any(|row| row.iter().enumerate().any(|(i, v)| row[..i].contains(v)))
        {
            return Err(Error::Contract("invalid Mini top-8 route"));
        }
        let mut bank = self.state.borrow_mut();
        if prefill {
            let mut rows = ids.clone();
            rows.sort_unstable();
            rows.dedup();
            let mut rank = [0; 128];
            for (j, &k) in rows.iter().enumerate() {
                rank[k as usize] = j as u32;
            }
            let local: Vec<_> = ids.iter().map(|&k| rank[k as usize]).collect();
            let packed = self.files.read_rows(&self.fields, &rows)?;
            bank.stats.prefill_bytes += self.row_bytes * rows.len() as u64;
            if self.ranking == Ranking::Gh {
                for &id in &ids {
                    bank.prompt[id as usize] += 1;
                }
            }
            // Compact prefill may touch more experts than the bank can hold.
            // Seed only the final visit. Both consumers read immutable packed planes.
            let order = if last_pass {
                mini_layout::seeds(&ids, self.cap, self.seed)
            } else {
                Vec::new()
            };
            if !order.is_empty() {
                let src: Vec<_> = order.iter().map(|&k| rank[k]).collect();
                let src = Array::from_u32(stream, &[src.len()], &src)?;
                let mut next = Vec::new();
                let BankStorage::Planes(planes) = &bank.storage else {
                    return Err(Error::Contract("Mini rows cannot accept prefill seeds"));
                };
                for (plane, source) in planes.iter().zip(&packed) {
                    next.push(put(plane, &source.take(&src, 0)?, 0)?);
                }
                stream.eval(&next)?;
                bank.storage = BankStorage::Planes(next);
                for (j, &id) in order.iter().enumerate() {
                    bank.owners[j] = id as u32;
                }

                bank.stats.seed_bytes += self.row_bytes * order.len() as u64;
            }
            if last_pass {
                bank.map = match self.ranking {
                    Ranking::Decayed => empty_map(self.cap, &order)?,
                    Ranking::Gh => {
                        let mut map = ExpertSlots::with_gh(
                            self.cap,
                            8,
                            self.period,
                            &bank.prompt,
                            (ids.len() / 8) * self.period as usize,
                        )?;
                        map.prime(&order)?;
                        map
                    }
                };
            }
            let result = self.project(stream, &packed, &rows, &local, indices.shape())?;
            if let (Some(trace), Some(start)) = (&mut bank.trace, start) {
                trace.push(CacheVisit {
                    layer: self.layer,
                    pass,
                    step: 0,
                    read_bytes: self.row_bytes * rows.len() as u64,
                    seed_bytes: self.row_bytes * order.len() as u64,
                    decode: None,
                    elapsed: start.elapsed(),
                });
            }
            return Ok(result);
        }
        if ids.len() != 8 {
            return Err(Error::Contract("mini-cached requires single-token decode"));
        }
        let request: Vec<_> = ids.iter().map(|&k| k as usize).collect();
        let Bank {
            map,
            storage,
            owners,
            stats,
            trace,
            ..
        } = &mut *bank;
        let (slots, visit) = map.ensure_report(&request, Phase::Decode, |fills| {
            // One batch at most (top-8). Publish only after all four fields
            // are ready. The loader commits the mapping after this callback.
            let mut sorted = fills.to_vec();
            sorted.sort_by_key(|f| f.slot);
            let rows: Vec<_> = sorted.iter().map(|f| f.expert as u32).collect();
            let mut install = || -> Result<()> {
                match &mut *storage {
                    BankStorage::Planes(planes) => {
                        let data = self.files.read_rows(&self.fields, &rows)?;
                        let next = fill_planes(planes, &data, &sorted, self.fill)?;
                        stream.eval(&next)?;
                        *planes = next;
                    }
                    BankStorage::Rows(table) => {
                        let dst: Vec<_> = sorted.iter().map(|f| f.slot).collect();
                        let spans = row_spans(&self.fields, &rows)?;
                        // One synchronous batch, one independent array per field
                        // per missing expert. Never retain a slice of a batch.
                        let data = self.files.read_rows(&spans, &[0])?;
                        if data.len() != spans.len()
                            || data.iter().zip(&spans).any(|(a, s)| {
                                a.shape() != s.shape.as_slice() || a.dtype() != s.dtype
                            })
                        {
                            return Err(Error::Contract("Mini immutable row layout"));
                        }
                        mini_layout::publish_rows(table, &dst, &data)?;
                    }
                }
                Ok(())
            };
            install().map_err(|e| std::io::Error::other(e.to_string()))?;
            for f in fills {
                owners[f.slot] = f.expert as u32;
            }
            stats.misses += rows.len() as u64;
            stats.decode_bytes += self.row_bytes * rows.len() as u64;
            Ok(())
        })?;
        if slots.iter().zip(&ids).any(|(&s, &id)| owners[s] != id) {
            return Err(Error::Contract("Mini slot owner mismatch"));
        }
        stats.decode_slots += slots.len() as u64;
        stats.hits += visit.hits as u64;
        stats.redeemed_bytes += visit.redeemed as u64 * self.row_bytes;
        stats.discarded_seed_bytes += visit.discarded_seeds as u64 * self.row_bytes;
        stats.evictions += visit.evictions as u64;
        let result = match &*storage {
            BankStorage::Planes(planes) => {
                let local: Vec<_> = slots.iter().map(|&s| s as u32).collect();
                self.project(stream, planes, owners, &local, indices.shape())?
            }
            BankStorage::Rows(table) => {
                let packed = pack_active(table, &slots)?;
                // Weights and global scales both follow the unpermuted route.
                let local = [0, 1, 2, 3, 4, 5, 6, 7];
                self.project(stream, &packed, &ids, &local, indices.shape())?
            }
        };
        if let (Some(trace), Some(start)) = (trace, start) {
            trace.push(CacheVisit {
                layer: self.layer,
                pass,
                step: 1 + (visit.visit - 1) / self.period as u64,
                read_bytes: visit.misses as u64 * self.row_bytes,
                seed_bytes: 0,
                decode: Some(visit),
                elapsed: start.elapsed(),
            });
        }
        Ok(result)
    }
}

// Preserve the original MetalFiles read contract while allocating each
// expert separately. read_rows sorts the same source offsets for submission.
fn row_spans(fields: &[FileRows], ids: &[u32]) -> Result<Vec<FileRows>> {
    if fields.len() != 4 || !(1..=8).contains(&ids.len()) {
        return Err(Error::Contract("Mini row field count"));
    }
    let mut spans = Vec::with_capacity(4 * ids.len());
    for &id in ids {
        for f in fields {
            let offset = mini_layout::expert_row_offset(
                f.offset,
                &f.shape,
                f.dtype.size_in_bytes(),
                id,
            )?;
            spans.push(FileRows {
                file: f.file,
                offset,
                shape: vec![1, f.shape[1], f.shape[2]],
                dtype: f.dtype,
            });
        }
    }
    Ok(spans)
}

fn pack_active(table: &[Option<[Array; 4]>], slots: &[usize]) -> Result<Vec<Array>> {
    if slots.len() != 8 {
        return Err(Error::Contract("Mini row pack needs eight experts"));
    }
    let active = slots
        .iter()
        .map(|&i| {
            table
                .get(i)
                .and_then(Option::as_ref)
                .ok_or(Error::Contract("missing Mini expert row"))
        })
        .collect::<Result<Vec<_>>>()?;
    (0..4)
        .map(|j| {
            let fields: Vec<_> = active.iter().map(|row| &row[j]).collect();
            Array::concat(&fields, 0)
        })
        .collect()
}

// Keep a single contiguous replacement on the original slice path. For
// fragmented writes, splice can build each plane from the original resident
// and incoming views without a chain of intermediate full-plane updates.
fn fill_planes(
    planes: &[Array],
    data: &[Array],
    sorted: &[Fill],
    mode: FillMode,
) -> Result<Vec<Array>> {
    if planes.len() != 4 || data.len() != planes.len() {
        return Err(Error::Contract("expected four Mini expert planes"));
    }
    if mode == FillMode::Splice && sorted.windows(2).any(|w| w[0].slot + 1 != w[1].slot) {
        let slots: Vec<_> = sorted.iter().map(|f| f.slot).collect();
        let spans = mini_layout::splice_plan(planes[0].shape()[0], &slots)?;
        return planes
            .iter()
            .zip(data)
            .map(|(plane, incoming)| {
                let parts = spans
                    .iter()
                    .map(|span| match span {
                        Span::Resident(r) => plane.slice_axis(0, r.start, r.end),
                        Span::Packed(r) => incoming.slice_axis(0, r.start, r.end),
                    })
                    .collect::<Result<Vec<_>>>()?;
                Array::concat(&parts.iter().collect::<Vec<_>>(), 0)
            })
            .collect();
    }
    let mut next = planes.to_vec();
    let mut begin = 0;
    for run in sorted.chunk_by(|a, b| a.slot + 1 == b.slot) {
        let end = begin + run.len();
        for (p, source) in next.iter_mut().zip(data) {
            *p = put(p, &source.slice_axis(0, begin, end)?, run[0].slot)?;
        }
        begin = end;
    }
    Ok(next)
}

fn put(plane: &Array, src: &Array, slot: usize) -> Result<Array> {
    let shape = plane.shape();
    plane.slice_update_static(
        src,
        &[slot, 0, 0],
        &[slot + src.shape()[0], shape[1], shape[2]],
    )
}

#[test]
#[ignore = "requires MLX on Apple Metal, no checkpoint"]
fn mini_splice_matches_slice_on_metal() -> Result<()> {
    let stream = Stream::metal(0)?;
    let make = |rows: usize, tag: u8| -> Result<Vec<Array>> {
        [MlxDType::U32, MlxDType::U8, MlxDType::U32, MlxDType::U8]
            .into_iter()
            .enumerate()
            .map(|(i, dtype)| {
                let shape = [rows, 3 + i, 16];
                let stride = shape[1] * shape[2] * dtype.size_in_bytes();
                let bytes: Vec<_> = (0..rows * stride)
                    .map(|j| {
                        (j as u8)
                            .wrapping_mul(37)
                            .wrapping_add((j / stride) as u8 ^ tag)
                    })
                    .collect();
                Array::from_bytes(&stream, &shape, dtype, &bytes)
            })
            .collect()
    };
    let mut original = make(18, 0)?;
    for slots in [&[0, 1, 2][..], &[0, 3, 4, 17], &[1, 3, 5, 7, 9, 11, 13, 15]] {
        let fills: Vec<_> = slots
            .iter()
            .enumerate()
            .map(|(i, &slot)| Fill {
                expert: 127 - i,
                slot,
            })
            .collect();
        let incoming = make(slots.len(), 0x80 | ((slots.len() as u8) << 3))?;
        let reference = fill_planes(&original, &incoming, &fills, FillMode::Slice)?;
        let next = fill_planes(&original, &incoming, &fills, FillMode::Splice)?;
        stream.eval(&reference)?;
        stream.eval(&next)?;
        for (a, b) in reference.iter().zip(&next) {
            assert_eq!(a.shape(), b.shape());
            assert_eq!(a.dtype(), b.dtype());
            assert_eq!(a.to_bytes()?, b.to_bytes()?);
        }
        original = next;
    }
    Ok(())
}
