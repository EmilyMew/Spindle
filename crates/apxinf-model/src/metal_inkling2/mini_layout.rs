//! Portable original Mini checkpoint planning. No model, GPU or tensor payload reads.
use super::header::{Header, TensorInfo};
use apxinf_core::{Error, Result};
use serde::Deserializer;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, io::Read, path::Path};

pub const SHARD: &str = "model-00001-of-00001.safetensors";

/// Separate K and V convolutions for Mini cached sliding attention.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum SlidingKv {
    Eager,
    Split,
}

impl SlidingKv {
    pub(super) fn parse(name: Option<&std::ffi::OsStr>) -> Result<Self> {
        match name {
            None => Ok(Self::Eager),
            Some(v) if v == "eager" => Ok(Self::Eager),
            Some(v) if v == "split" => Ok(Self::Split),
            _ => Err(Error::Contract(
                "expected APXINF_INKLING2_SLIDING_KV=eager or split",
            )),
        }
    }

    pub(super) fn from_env() -> Result<Self> {
        Self::parse(std::env::var_os("APXINF_INKLING2_SLIDING_KV").as_deref())
    }

    pub(super) fn fuses(self, prefill: bool, batch: usize, length: usize) -> bool {
        self == Self::Split && !prefill && batch == 1 && length == 1
    }
}

/// Attention output convolution and residual start for Mini cached decode.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum AttentionStart {
    Eager,
    FusedWindow,
    FusedNext,
}

impl AttentionStart {
    pub(super) fn parse(name: Option<&std::ffi::OsStr>) -> Result<Self> {
        match name {
            None => Ok(Self::Eager),
            Some(v) if v == "eager" => Ok(Self::Eager),
            Some(v) if v == "window" => Ok(Self::FusedWindow),
            Some(v) if v == "next" => Ok(Self::FusedNext),
            _ => Err(Error::Contract(
                "expected APXINF_INKLING2_ATTN_START=eager, window or next",
            )),
        }
    }

    pub(super) fn from_env() -> Result<Self> {
        Self::parse(std::env::var_os("APXINF_INKLING2_ATTN_START").as_deref())
    }

    /// A one-token prompt or restored suffix still needs the prefill path.
    pub(super) fn for_step(self, prefill: bool, batch: usize, length: usize) -> Self {
        if !prefill && batch == 1 && length == 1 {
            self
        } else {
            Self::Eager
        }
    }
}

/// Post-MoE convolution and residual for Mini cached decode.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum MlpTail {
    Eager,
    Fused,
}

impl MlpTail {
    pub(super) fn parse(name: Option<&std::ffi::OsStr>) -> Result<Self> {
        match name {
            None => Ok(Self::Eager),
            Some(v) if v == "eager" => Ok(Self::Eager),
            Some(v) if v == "fused" => Ok(Self::Fused),
            _ => Err(Error::Contract(
                "expected APXINF_INKLING2_MLP_TAIL=eager or fused",
            )),
        }
    }

    pub(super) fn from_env() -> Result<Self> {
        Self::parse(std::env::var_os("APXINF_INKLING2_MLP_TAIL").as_deref())
    }

    pub(super) fn fuses(self, prefill: bool, batch: usize, length: usize) -> bool {
        self == Self::Fused && !prefill && batch == 1 && length == 1
    }
}

/// Physical update of decode planes, independent of slot selection.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) enum FillMode {
    Slice,
    Splice,
    Rows,
}

impl FillMode {
    pub(super) fn validate_seed(self, seed: Seed) -> Result<()> {
        if self == Self::Rows && seed != Seed::Cold {
            return Err(Error::Contract("Mini row storage requires cold seeding"));
        }
        Ok(())
    }

    pub(super) fn parse(name: &str) -> Result<Self> {
        match name {
            "slice" => Ok(Self::Slice),
            "splice" => Ok(Self::Splice),
            "rows" => Ok(Self::Rows),
            _ => Err(Error::Contract("expected Mini fill slice, splice or rows")),
        }
    }

    pub(super) fn from_env() -> Result<Self> {
        let name = std::env::var_os("APXINF_INKLING2_FILL").unwrap_or_else(|| "slice".into());
        Self::parse(name.to_str().ok_or(Error::Contract("invalid Mini fill"))?)
    }
}

/// Byte offset of one native expert in a Mini file plane. Carrier words have
/// already been reinterpreted by the loader. Do not apply a second conversion.
pub(super) fn expert_row_offset(
    offset: usize,
    shape: &[usize],
    item_bytes: usize,
    id: u32,
) -> Result<usize> {
    if shape.len() != 3 || shape[0] != 128 || id >= 128 || shape.contains(&0)
        || !matches!(item_bytes, 1 | 4)
    {
        return Err(Error::Contract("invalid Mini expert row"));
    }
    let stride = shape[1]
        .checked_mul(shape[2])
        .and_then(|v| v.checked_mul(item_bytes))
        .ok_or(Error::Contract("Mini row stride overflow"))?;
    let begin = stride
        .checked_mul(id as usize)
        .and_then(|v| offset.checked_add(v))
        .ok_or(Error::Contract("Mini row offset overflow"))?;
    begin.checked_add(stride).ok_or(Error::Contract("Mini row end overflow"))?;
    Ok(begin)
}

/// A slot owns four handles. Validate the entire batch before publishing any
/// handle. Dropping an old handle cannot mutate an outstanding reader.
pub(super) fn publish_rows<T: Clone>(
    bank: &mut [Option<[T; 4]>],
    slots: &[usize],
    data: &[T],
) -> Result<()> {
    if !(1..=8).contains(&slots.len())
        || 4 * slots.len() != data.len()
        || slots.iter().any(|&s| s >= bank.len())
        || slots.windows(2).any(|p| p[0] >= p[1])
    {
        return Err(Error::Contract("invalid Mini row transaction"));
    }
    for (&slot, row) in slots.iter().zip(data.chunks_exact(4)) {
        bank[slot] = Some(std::array::from_fn(|plane| row[plane].clone()));
    }
    Ok(())
}

/// Leading-axis views in destination order. Packed offsets count incoming
/// rows, while resident offsets count slots in the original plane.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Span {
    Resident(std::ops::Range<usize>),
    Packed(std::ops::Range<usize>),
}

pub(super) fn splice_plan(cap: usize, slots: &[usize]) -> Result<Vec<Span>> {
    if slots.is_empty()
        || slots.len() > 8
        || slots.iter().any(|&s| s >= cap)
        || slots.windows(2).any(|w| w[0] >= w[1])
    {
        return Err(Error::Contract("invalid Mini fill destinations"));
    }
    let mut spans = Vec::with_capacity(2 * slots.len() + 1);
    let mut cursor = 0;
    let mut start = 0;
    for run in slots.chunk_by(|a, b| *a + 1 == *b) {
        if cursor < run[0] {
            spans.push(Span::Resident(cursor..run[0]));
        }
        spans.push(Span::Packed(start..start + run.len()));
        cursor = run[0] + run.len();
        start += run.len();
    }
    if cursor < cap {
        spans.push(Span::Resident(cursor..cap));
    }
    Ok(spans)
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Ranking {
    Decayed,
    Gh,
}

impl Ranking {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "304" => Ok(Self::Decayed),
            "gh" => Ok(Self::Gh),
            _ => Err(Error::Contract("expected Mini policy 304 or gh")),
        }
    }
    pub fn from_env() -> Result<Self> {
        let name = std::env::var_os("APXINF_INKLING2_POLICY").unwrap_or_else(|| "304".into());
        Self::parse(
            name.to_str()
                .ok_or(Error::Contract("invalid Mini policy"))?,
        )
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Seed {
    Cold,
    Freq8,
    FreqCap,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub struct Options {
    pub slots: [usize; 3],
    pub seed: Seed,
}

impl Options {
    pub fn parse(slots: &str, seed: &str) -> Result<Self> {
        let invalid =
            || Error::Contract("mini-cached needs 3 comma-separated capacities in 8..=128");
        let slots: [usize; 3] = slots
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| invalid())?
            .try_into()
            .map_err(|_| invalid())?;
        if slots.iter().any(|c| !(8..=128).contains(c)) {
            return Err(invalid());
        }
        let seed = match seed {
            "cold" => Seed::Cold,
            "freq8" => Seed::Freq8,
            "freq_cap" => Seed::FreqCap,
            _ => return Err(Error::Contract("expected cold, freq8 or freq_cap")),
        };
        Ok(Self { slots, seed })
    }
    pub fn from_env() -> Result<Self> {
        fn setting(key: &str, default: &str) -> Result<String> {
            match std::env::var(key) {
                Ok(s) => Ok(s),
                Err(std::env::VarError::NotPresent) => Ok(default.into()),
                Err(_) => Err(Error::Other(format!("invalid UTF-8 in {key}"))),
            }
        }
        Self::parse(
            &setting("APXINF_INKLING2_SLOTS", "48,16,16")?,
            &setting("APXINF_INKLING2_SEED", "cold")?,
        )
    }
    pub fn capacity(self, i: usize) -> usize {
        self.slots[match i {
            6..=17 => 0,
            20..=23 => 2,
            _ => 1,
        }]
    }
}

/// Conservative logical charge for fixed weights in the reference replay.
/// Distinct from the text bytes in the checkpoint and device allocator peak.
pub const FIXED_RESERVE: usize = 3_897_893_888;
const SIX_GIB: usize = 6 << 30;
const OPEN: [usize; 24] = [
    14, 14, 16, 15, 11, 18, 31, 26, 23, 23, 25, 31, 31, 22, 25, 30, 36, 39, 15, 13, 11, 19, 15, 15,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CapacityPlan {
    layers: [usize; 24],
    pub budget_bytes: Option<usize>,
}

fn row_bytes(i: usize) -> usize {
    if i < 20 { 4_478_976 } else { 8_211_456 }
}

fn resident_bytes(value: &str) -> Result<usize> {
    let invalid = || Error::Contract("expected a positive Mini size in bytes or with K/M/G suffix");
    let split = value.find(|c: char| !c.is_ascii_digit()).unwrap_or(value.len());
    let (digits, suffix) = value.split_at(split);
    let factor = match suffix.to_ascii_lowercase().as_str() {
        "" | "b" => 1,
        "k" | "kib" => 1 << 10,
        "m" | "mib" => 1 << 20,
        "g" | "gib" => 1 << 30,
        _ => return Err(invalid()),
    };
    digits
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(factor))
        .filter(|&n| n > 0)
        .ok_or_else(invalid)
}

impl CapacityPlan {
    /// Fixed at load. Take the longest affordable prefix of a route-independent
    /// sequence. This bounds logical weights, not the MLX allocator or RSS.
    pub fn from_max_resident(value: &str) -> Result<Self> {
        let limit = resident_bytes(value)?;
        let mut plan = Self {
            layers: [8; 24],
            budget_bytes: Some(limit),
        };
        let mut used = plan.check_budget(0)?;
        // Grow from one top-8 per layer through the historical open profile,
        // then toward 128 per layer. A prefix never skips an expensive slot.
        for target in [OPEN, [128; 24]] {
            let start = plan.layers;
            let mut steps = Vec::new();
            for i in 0..24 {
                let room = target[i] - start[i];
                for j in 1..=room {
                    steps.push((j, room, i));
                }
            }
            // Compare j / room exactly, then break ties by physical layer.
            steps.sort_unstable_by(|&(a, b, i), &(c, d, j)| {
                (a * d).cmp(&(c * b)).then(i.cmp(&j))
            });
            for (_, _, i) in steps {
                let price = row_bytes(i);
                if price > limit - used {
                    return Ok(plan);
                }
                plan.layers[i] += 1;
                used += price;
            }
        }
        Ok(plan)
    }

    /// A per-layer override replaces the three legacy groups. The named open
    /// profile always enforces its ceiling, even with a larger caller budget.
    pub fn parse(grouped: Options, layers: Option<&str>, budget: Option<&str>) -> Result<Self> {
        let mut budget_bytes = budget
            .map(|v| {
                v.parse::<usize>()
                    .map_err(|_| Error::Contract("invalid Mini logical budget in bytes"))
            })
            .transpose()?;
        let layers = match layers {
            None => std::array::from_fn(|i| grouped.capacity(i)),
            Some("open") => {
                budget_bytes = Some(budget_bytes.unwrap_or(SIX_GIB).min(SIX_GIB));
                OPEN
            }
            Some(csv) => csv
                .split(',')
                .map(str::parse)
                .collect::<std::result::Result<Vec<_>, _>>()
                .ok()
                .and_then(|v| v.try_into().ok())
                .ok_or(Error::Contract("expected open or 24 Mini capacities"))?,
        };
        if layers.iter().any(|c| !(8..=128).contains(c)) {
            return Err(Error::Contract("Mini layer capacity outside 8..=128"));
        }
        let plan = Self {
            layers,
            budget_bytes,
        };
        plan.check_budget(0)?;
        Ok(plan)
    }

    fn from_env(options: Options) -> Result<Self> {
        let env = |name| {
            std::env::var_os(name)
                .map(|v| {
                    v.into_string()
                        .map_err(|_| Error::Other(format!("invalid UTF-8 in {name}")))
                })
                .transpose()
        };
        if let Some(value) = env("APXINF_INKLING2_MAX_RESIDENT")? {
            if [
                "APXINF_INKLING2_SLOTS",
                "APXINF_INKLING2_LAYER_SLOTS",
                "APXINF_INKLING2_BUDGET_BYTES",
            ]
            .iter()
            .any(|name| std::env::var_os(name).is_some())
            {
                return Err(Error::Contract(
                    "Mini MAX_RESIDENT conflicts with SLOTS, LAYER_SLOTS or BUDGET_BYTES",
                ));
            }
            return Self::from_max_resident(&value);
        }
        Self::parse(
            options,
            env("APXINF_INKLING2_LAYER_SLOTS")?.as_deref(),
            env("APXINF_INKLING2_BUDGET_BYTES")?.as_deref(),
        )
    }

    pub fn capacity(&self, i: usize) -> usize {
        self.layers[i]
    }

    pub fn slot_bytes(&self) -> usize {
        self.layers
            .iter()
            .enumerate()
            .map(|(i, c)| *c * row_bytes(i))
            .sum()
    }

    pub fn check_budget(&self, prepared: usize) -> Result<usize> {
        let total = prepared
            .max(FIXED_RESERVE)
            .checked_add(self.slot_bytes())
            .ok_or(Error::Contract("Mini logical budget overflow"))?;
        if let Some(limit) = self.budget_bytes.filter(|&limit| total > limit) {
            return Err(Error::Other(format!(
                "Mini logical charge {total} exceeds {} bytes",
                limit
            )));
        }
        Ok(total)
    }
}

#[derive(Debug)]
pub struct MiniInfo {
    /// Legacy groups and seed policy. Use plan for effective capacities.
    pub options: Options,
    pub plan: CapacityPlan,
    pub ranking: Ranking,
    pub logical_bytes: usize,
    pub fixed_text_bytes: usize,
    pub skipped_vision_bytes: usize,
    pub expert_bytes: usize,
    pub slot_bytes: usize,
}

pub(super) struct Layout {
    pub info: MiniInfo,
    pub base: usize,
    pub fixed: HashMap<String, TensorInfo>,
    pub planes: Vec<Vec<TensorInfo>>,
}

impl Layout {
    pub fn scan(dir: &Path, options: Options) -> Result<Self> {
        let mut file = File::open(dir.join(SHARD))?;
        let size = usize::try_from(file.metadata()?.len())
            .map_err(|_| Error::Contract("file too large"))?;
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let n = u64::from_le_bytes(prefix);
        if !(2..=4 * 1024 * 1024).contains(&n) || n as usize > size.saturating_sub(8) {
            return Err(Error::Contract("bad Mini header length"));
        }
        let mut bytes = vec![0; n as usize];
        file.read_exact(&mut bytes)?;
        let mut layout = Self::with_plan(&bytes, size, options, CapacityPlan::from_env(options)?)?;
        layout.info.ranking = Ranking::from_env()?;
        Ok(layout)
    }

    pub(super) fn with_plan(
        bytes: &[u8],
        size: usize,
        options: Options,
        plan: CapacityPlan,
    ) -> Result<Self> {
        let base = 8 + bytes.len();
        let mut parser = serde_json::Deserializer::from_slice(bytes);
        let mut tensors = parser
            .deserialize_map(Header)
            .and_then(|map| parser.end().map(|_| map))
            .map_err(|e| Error::Other(format!("Mini header: {e}")))?;
        let mut intervals = Vec::new();
        let mut info = MiniInfo {
            options,
            plan,
            logical_bytes: plan.check_budget(0)?,
            ranking: Ranking::Decayed,
            fixed_text_bytes: 0,
            skipped_vision_bytes: 0,
            expert_bytes: 0,
            slot_bytes: 0,
        };
        for (key, t) in &tensors {
            let width: usize = match t.dtype.as_str() {
                "F32" => 4,
                "BF16" => 2,
                "U8" | "F8_E4M3" => 1,
                _ => return Err(Error::Other(format!("unexpected Mini dtype {key}"))),
            };
            let [a, b] = t.data_offsets;
            if a >= b
                || b > size.saturating_sub(base)
                || t.shape.len() > 16
                || t.shape.iter().try_fold(width, |v, &d| v.checked_mul(d)) != Some(b - a)
            {
                return Err(Error::Other(format!("bad Mini tensor extent {key}")));
            }
            intervals.push((a, b));
            if key.starts_with("model.visual.") {
                info.skipped_vision_bytes += b - a;
            } else if !key.starts_with("model.llm.") {
                return Err(Error::Other(format!("unexpected Mini tensor {key}")));
            }
        }
        intervals.sort_unstable();
        let mut cursor = 0;
        for (a, b) in intervals {
            if a != cursor {
                return Err(Error::Contract("overlapping or missing Mini tensor bytes"));
            }
            cursor = b;
        }
        if base.checked_add(cursor) != Some(size) {
            return Err(Error::Contract("wrong Mini file size"));
        }
        tensors.retain(|k, _| k.starts_with("model.llm."));
        let mut planes = Vec::new();
        for i in 0..24 {
            let mut fields = Vec::new();
            let nv = i < 20;
            for (proj, input) in [("w13", 2304), ("w2", 1152)] {
                let prefix = format!("model.llm.layers.{i}.mlp.experts.{proj}_weight");
                for (suffix, dtype, width) in [
                    (
                        "",
                        if nv { "U8" } else { "F8_E4M3" },
                        if nv { input / 2 } else { input },
                    ),
                    (
                        "_scale",
                        if nv { "F8_E4M3" } else { "U8" },
                        input / if nv { 16 } else { 32 },
                    ),
                ] {
                    let k = format!("{prefix}{suffix}");
                    let t = tensors
                        .remove(&k)
                        .ok_or_else(|| Error::Other(format!("missing {k}")))?;
                    if t.dtype != dtype || t.shape != [128, 2304, width] {
                        return Err(Error::Other(format!("invalid {k}")));
                    }
                    let bytes = t.data_offsets[1] - t.data_offsets[0];
                    info.expert_bytes += bytes;
                    info.slot_bytes += bytes / 128 * plan.capacity(i);
                    fields.push(t);
                }
                for (suffix, len) in [("_amax", 128), ("_outer_scale_denominator", 1)] {
                    let key = format!("{prefix}{suffix}");
                    match (nv, tensors.get(&key)) {
                        (true, Some(t)) if t.dtype == "F32" && t.shape == [len] => {}
                        (false, None) => {}
                        _ => return Err(Error::Other(format!("bad Mini global scale {key}"))),
                    }
                }
            }
            planes.push(fields);
        }
        for (key, t) in &tensors {
            if !matches!(t.dtype.as_str(), "BF16" | "F32") {
                return Err(Error::Other(format!("unexpected packed tensor {key}")));
            }
            info.fixed_text_bytes += t.data_offsets[1] - t.data_offsets[0];
        }
        // Pin the original Base schema, independent of file order and offsets.
        // The same byte total could conceal a renamed or reshaped fixed tensor.
        // This fingerprints metadata only, never checkpoint contents.
        let mut fixed_keys: Vec<_> = tensors.keys().collect();
        fixed_keys.sort_unstable();
        let mut schema = Sha256::new();
        for name in fixed_keys {
            let t = &tensors[name];
            schema.update(format!("{name} {} {:?}\n", t.dtype, t.shape));
        }
        if info.slot_bytes != plan.slot_bytes() {
            return Err(Error::Contract("Mini slot byte mismatch"));
        }
        if info.fixed_text_bytes != 3_218_914_464
            || format!("{:x}", schema.finalize())
                != "963b0ed728aae2eedc2bea4326519e29b6bfec00b8a2e9c677a7e42a59ced829"
        {
            return Err(Error::Contract("unsupported Mini Base fixed text layout"));
        }
        Ok(Self {
            info,
            base,
            fixed: tensors,
            planes,
        })
    }
}

/// Visit-local counts. Prefer later token positions, then lower expert IDs.
pub(super) fn seeds(ids: &[u32], cap: usize, seed: Seed) -> Vec<usize> {
    if seed == Seed::Cold {
        return Vec::new();
    }
    let mut rank = [(0usize, 0usize); 128];
    for (j, &id) in ids.iter().enumerate() {
        rank[id as usize].0 += 1;
        rank[id as usize].1 = j / 8;
    }
    let mut keys: Vec<_> = (0..128).filter(|&i| rank[i].0 > 0).collect();
    keys.sort_by_key(|&i| (std::cmp::Reverse(rank[i]), i));
    keys.truncate(if seed == Seed::Freq8 { 8 } else { cap });
    keys
}

// Only the GatherQMM hint changes. Sorting and its inverse stay paired.
pub(super) fn compact_hint(layer: usize, rows: usize, experts: usize) -> bool {
    !((6..18).contains(&layer) && rows >= 16 && rows / experts >= 4 && rows / 128 < 4)
}
