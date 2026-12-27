//! Portable original Mini checkpoint planning. No model, GPU or tensor payload reads.
use super::header::{Header, TensorInfo};
use apxinf_core::{Error, Result};
use serde::Deserializer;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs::File, io::Read, path::Path};

pub const SHARD: &str = "model-00001-of-00001.safetensors";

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

#[derive(Debug)]
pub struct MiniInfo {
    pub options: Options,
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
        Self::plan(&bytes, size, options)
    }

    pub fn plan(bytes: &[u8], size: usize, options: Options) -> Result<Self> {
        let base = 8 + bytes.len();
        let mut parser = serde_json::Deserializer::from_slice(bytes);
        let mut tensors = parser
            .deserialize_map(Header)
            .and_then(|map| parser.end().map(|_| map))
            .map_err(|e| Error::Other(format!("Mini header: {e}")))?;
        let mut intervals = Vec::new();
        let mut info = MiniInfo {
            options,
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
                    info.slot_bytes += bytes / 128 * options.capacity(i);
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
