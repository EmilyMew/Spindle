//! Native Inkling-2 on Apple Metal. Small has an explicit text-only
//! streaming variant with eager routing. Mini supports resident and opt-in cached weights,
//! 3-pass looped attention residuals,
//! banded relative-bias NAX/flash attention, NVFP4/MXFP8/affine routed MoE,
//! compiled single-token decode & exact multi-row verify envelopes, certified
//! q8/g64 LM-head screen, and 3-layer DSpark MTP drafting.

pub mod cache;
pub mod config;
pub mod draft;
mod expert_store;
mod header;
mod mini_archive;
mod mini_cached;
mod mini_layout;
pub use expert_store::{inspect_streaming, StreamingInfo};
pub use mini_cached::{inspect_mini_cached, CacheStats, CacheVisit};
pub use mini_layout::{
    CapacityPlan, MiniInfo, Options as MiniOptions, Ranking as MiniRanking, Seed as MiniSeed,
};
pub mod model;
mod ngram;
pub mod weights;

pub use config::{Config, MAX_CONTEXT};
pub use model::{BatchRequestState, BenchmarkRun, MetalInkling2, MiniPrefixStatus, MtpCycleStats, MtpStats};

use crate::{LoadOptions, LoadedModel};
use apxinf_core::{Backend, Device, Error, Result};
use apxinf_mlx::MlxBackend;
use std::{path::Path, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    Nvfp4Mixed,
    Oq4eMtp,
    Oq4eStream,
    MiniCached,
}

impl Variant {
    fn resolve(config: &Config, raw: Option<&str>) -> Result<Self> {
        let variant = match raw {
            None | Some("auto") if config.is_mlx_quantized() => Self::Oq4eMtp,
            other => Self::parse(other)?,
        };
        if variant == Self::MiniCached {
            mini_cached::validate(config)?;
        } else if variant == Self::Oq4eStream {
            expert_store::validate_config(config)?;
        } else if config.model_type == "inkling2" {
            return Err(Error::Contract(
                "Inkling-2-Small requires explicit model variant 'oq4e-stream'",
            ));
        }
        Ok(variant)
    }

    fn name(self) -> &'static str {
        match self {
            Self::Nvfp4Mixed => "nvfp4-mixed",
            Self::Oq4eMtp => "oq4e-mtp",
            Self::MiniCached => "mini-cached",
            Self::Oq4eStream => "oq4e-stream",
        }
    }

    fn validate_quantization(
        self,
        dense: Option<i32>,
        head: Option<i32>,
        kv_q8: bool,
    ) -> Result<()> {
        if matches!(self, Self::MiniCached | Self::Oq4eStream)
            && (dense.is_some() || head.is_some() || kv_q8)
        {
            return Err(Error::Contract(
                "streaming requires the original dense weights, output head and BF16 KV cache",
            ));
        }
        Ok(())
    }

    pub fn parse(raw: Option<&str>) -> Result<Self> {
        match raw {
            None | Some("auto") | Some("nvfp4-mixed") => Ok(Self::Nvfp4Mixed),
            Some("oq4e-mtp") => Ok(Self::Oq4eMtp),
            Some("mini-cached") => Ok(Self::MiniCached),
            Some("oq4e-stream") => Ok(Self::Oq4eStream),
            Some(_) => Err(Error::Contract(
                "metal_inkling2 expects 'nvfp4-mixed', 'oq4e-mtp', 'mini-cached' or 'oq4e-stream'",
            )),
        }
    }
}

pub fn load(
    path: &Path,
    device: Device,
    backend: Arc<dyn Backend>,
    options: &LoadOptions,
) -> Result<LoadedModel> {
    if !matches!(device, Device::Metal(_)) {
        return Err(Error::UnsupportedDevice(device));
    }
    let native = backend
        .as_any()
        .downcast_ref::<MlxBackend>()
        .ok_or(Error::Contract("Inkling2 requires the native MLX backend"))?
        .clone();
    if native.device() != device {
        return Err(Error::DeviceMismatch {
            expected: device,
            got: native.device(),
        });
    }
    let directory = if path.is_dir() {
        path
    } else {
        path.parent()
            .ok_or(Error::Contract("checkpoint file has no parent"))?
    };
    let model = MetalInkling2::load(directory, device, native, options.model_variant.as_deref())?;
    Ok(LoadedModel::text(Box::new(model)))
}
