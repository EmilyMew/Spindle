//! Bounded, per-layer residency for streamed mixture-of-experts weights.
//!
//! The caller owns the slot buffers and the execution stream. This module only
//! maps already selected expert IDs to slots and loads their bytes on misses.

mod policy;
mod reuse;
pub use policy::{Candidate, Decayed, EvictionPolicy};
pub use reuse::ReusePredictor;

use crate::MappedFile;
use rayon::prelude::*;
use std::io::{Error, ErrorKind, Result};

/// A wide verification step is still decode, even when it touches many experts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Phase {
    Prefill,
    Decode,
}

/// One previously absent expert and its exclusive destination.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fill {
    pub expert: usize,
    pub slot: usize,
}

#[derive(Default)]
struct Usage {
    recent: f64,
    sustained: f64,
    last: u64,
    slot: Option<usize>,
}

impl Usage {
    // Keep both histories across eviction. A short burst should decay faster
    // than the evidence of repeated reuse over many verification steps.
    fn decayed(&self, step: u64) -> (f64, f64) {
        let age = (step - self.last) as f64;
        (
            self.recent * (-age / 8.0).exp2(),
            self.sustained * (-age / 64.0).exp2(),
        )
    }

    fn candidate(&self, expert: usize, step: u64) -> Candidate {
        let (recent, sustained) = self.decayed(step);
        Candidate {
            expert,
            visit: step,
            age: step - self.last,
            decayed: recent + sustained * 0.18,
        }
    }
}

/// Counts are distinct experts, not route positions. Hits exclude redeemed seeds.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisitStats {
    pub visit: u64,
    pub hits: usize,
    pub redeemed: usize,
    pub discarded_seeds: usize,
    pub misses: usize,
    pub evictions: usize,
    /// Eligible residents on visits requiring eviction.
    pub candidates: usize,
    pub queries: usize,
    pub predicted_reuse: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ReplayFrame {
    pub stats: VisitStats,
    pub slots: Vec<usize>,
    pub fills: Vec<Fill>,
}

/// An opt-in cache for one immutable set of expert weights in one layer.
/// Recreate it if the backing weights or slot buffers change.
pub struct ExpertSlots {
    policy: Box<dyn EvictionPolicy>,
    query: Option<reuse::Query>,
    usage: Vec<Usage>,
    // Oldest first, to break ties in the decayed scores.
    resident: Vec<usize>,
    // Ranked high to low. Pending rows own slots but have no usage history.
    pending: Vec<usize>,
    free: Vec<usize>,
    step: u64,
    batch_limit: usize,
}

impl ExpertSlots {
    /// Bound resident experts by capacity and each fill by the number of misses.
    pub fn new(experts: usize, capacity: usize, batch_limit: usize) -> Result<Self> {
        Self::with_policy(experts, capacity, batch_limit, Decayed)
    }

    pub fn with_policy(
        experts: usize,
        capacity: usize,
        batch_limit: usize,
        policy: impl EvictionPolicy + 'static,
    ) -> Result<Self> {
        if capacity == 0 || capacity > experts || batch_limit == 0 {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid expert cache geometry",
            ));
        }
        Ok(Self {
            policy: Box::new(policy),
            query: None,
            usage: (0..experts).map(|_| Usage::default()).collect(),
            resident: Vec::with_capacity(capacity),
            pending: Vec::new(),
            free: (0..capacity).collect(),
            step: 0,
            batch_limit,
        })
    }

    /// Create a fresh GH decode bank. Counts combine every prefill pass.
    /// Positions count tokens across passes, not individual top-k entries.
    pub fn with_gh(
        capacity: usize,
        batch_limit: usize,
        period: u8,
        counts: &[usize],
        positions: usize,
    ) -> Result<Self> {
        if !matches!(period, 1 | 3)
            || positions == 0
            || positions % period as usize != 0
            || counts.iter().any(|&n| n > positions)
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "invalid GH prompt statistics",
            ));
        }
        Self::with_policy(
            counts.len(),
            capacity,
            batch_limit,
            policy::Gh::new(period.into(), counts, positions),
        )
    }

    /// Enable decode-only queries. For n evictions, ask at most n + extra
    /// candidates. None removes this limit, but retains early stopping.
    /// No policy installs a predictor by default.
    pub fn with_reuse(
        mut self,
        horizon: std::num::NonZeroUsize,
        extra: Option<usize>,
        predictor: impl ReusePredictor + 'static,
    ) -> Self {
        self.query = Some(reuse::Query {
            horizon,
            extra,
            predictor: Box::new(predictor),
        });
        self
    }

    /// Publish a completed prefill copy into slots 0..ranked.len(), in rank order.
    /// Only valid on a fresh cache. Call after every plane has been materialized.
    /// An empty list selects ascending free-slot order without seeding.
    pub fn prime(&mut self, ranked: &[usize]) -> Result<()> {
        if self.step != 0
            || !self.pending.is_empty()
            || ranked.len() > self.free.len()
            || ranked
                .iter()
                .enumerate()
                .any(|(i, &id)| id >= self.usage.len() || ranked[..i].contains(&id))
        {
            return Err(Error::new(ErrorKind::InvalidInput, "invalid expert seeds"));
        }
        self.free = (ranked.len()..self.free.len()).rev().collect();
        self.pending.extend_from_slice(ranked);
        for (slot, &id) in ranked.iter().enumerate() {
            self.usage[id].slot = Some(slot);
        }
        Ok(())
    }

    /// Return one slot per input ID, preserving order and repeats. Slots are
    /// valid until the next call. The fill callback must drain previous device
    /// consumers before writing and finish all writes and checks before returning.
    /// A failed fill invalidates every destination of this request, even if an
    /// earlier chunk succeeded. Existing hits remain usable on retry.
    pub fn ensure(
        &mut self,
        ids: &[usize],
        phase: Phase,
        fill: impl FnMut(&[Fill]) -> Result<()>,
    ) -> Result<Vec<usize>> {
        self.ensure_report(ids, phase, fill).map(|pair| pair.0)
    }

    /// Replay one layer with simulated writes. Consume the map so those writes
    /// can never be mistaken for actual weight loads in a live bank.
    pub fn replay(mut self, routes: &[Vec<usize>]) -> Result<Vec<ReplayFrame>> {
        routes
            .iter()
            .map(|ids| {
                let mut fills = Vec::new();
                let (slots, stats) = self.ensure_report(ids, Phase::Decode, |batch| {
                    fills.extend_from_slice(batch);
                    Ok(())
                })?;
                Ok(ReplayFrame {
                    stats,
                    slots,
                    fills,
                })
            })
            .collect()
    }

    /// Same publication rules as ensure. Emit a report only on success.
    pub fn ensure_report(
        &mut self,
        ids: &[usize],
        phase: Phase,
        mut fill: impl FnMut(&[Fill]) -> Result<()>,
    ) -> Result<(Vec<usize>, VisitStats)> {
        let capacity = self.free.len() + self.resident.len() + self.pending.len();
        let mut needed = Vec::with_capacity(ids.len().min(capacity));
        for &id in ids {
            if id >= self.usage.len() {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    format!("unknown expert {id}"),
                ));
            }
            if !needed.contains(&id) {
                if needed.len() == capacity {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "expert working set exceeds slot capacity",
                    ));
                }
                needed.push(id);
            }
        }
        if needed.is_empty() {
            return Ok((
                Vec::new(),
                VisitStats {
                    visit: self.step,
                    ..Default::default()
                },
            ));
        }

        self.step += 1;
        let weight = if phase == Phase::Prefill && needed.len() > self.batch_limit {
            0.125
        } else {
            1.0
        };
        let mut hits = Vec::new();
        let mut misses = Vec::new();
        let mut admit = Vec::new();
        for id in needed {
            let usage = &mut self.usage[id];
            if usage.last != 0 {
                self.policy.observe_gap(id, self.step - usage.last);
            }
            let (recent, sustained) = usage.decayed(self.step);
            usage.recent = recent + weight;
            usage.sustained = sustained + weight;
            usage.last = self.step;
            if usage.slot.is_none() {
                admit.push(id);
                misses.push(id);
            } else if let Some(pos) = self.pending.iter().position(|&k| k == id) {
                self.pending.remove(pos);
                admit.push(id);
            } else {
                hits.push(id);
            }
        }

        // Remove hits from the victim pool before selecting even the first
        // victim. A hit at the end of the route must survive earlier misses.
        self.resident.retain(|&id| self.usage[id].last != self.step);
        // Preserve every demanded row. Reclaim the lowest unused seeds
        // before considering even the coldest confirmed resident.
        let pending_before_drop = self.pending.len();
        while misses.len() > self.free.len() {
            let Some(id) = self.pending.pop() else { break };
            self.free.push(self.usage[id].slot.take().unwrap());
        }
        let evict = misses.len().saturating_sub(self.free.len());
        let mut queries = 0;
        let mut predicted_reuse = 0;
        let mut eligible = 0;
        if evict > 0 {
            let mut candidates: Vec<_> = self
                .resident
                .iter()
                .map(|&id| {
                    (
                        id,
                        self.policy.score(self.usage[id].candidate(id, self.step)),
                    )
                })
                .collect();
            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
            eligible = candidates.len();
            if let (Phase::Decode, Some(q)) = (phase, &mut self.query) {
                (queries, predicted_reuse) = q.reorder(&mut candidates, evict, self.step);
            }
            let victims = candidates[..evict]
                .iter()
                .rev()
                .map(|&(id, _)| self.usage[id].slot.take().unwrap());
            self.free.splice(..0, victims);
            self.resident.retain(|&id| self.usage[id].slot.is_some());
        }
        let stats = VisitStats {
            visit: self.step,
            hits: hits.len(),
            redeemed: admit.len() - misses.len(),
            discarded_seeds: pending_before_drop - self.pending.len(),
            misses: misses.len(),
            evictions: evict,
            candidates: eligible,
            queries,
            predicted_reuse,
        };
        self.resident.extend(hits);

        // Leave destinations on the free list until the entire fill commits.
        let writes: Vec<_> = misses
            .into_iter()
            .zip(self.free.iter().rev())
            .map(|(expert, &slot)| Fill { expert, slot })
            .collect();
        for chunk in writes.chunks(self.batch_limit) {
            if let Err(err) = fill(chunk) {
                // Redeemed seeds are still valid even if an unrelated fill failed.
                self.resident.extend(
                    admit
                        .iter()
                        .copied()
                        .filter(|&k| self.usage[k].slot.is_some()),
                );
                return Err(err);
            }
        }
        self.free.truncate(self.free.len() - writes.len());
        for Fill { expert, slot } in writes {
            self.usage[expert].slot = Some(slot);
        }
        self.resident.extend(admit);
        Ok((
            ids.iter().map(|&id| self.usage[id].slot.unwrap()).collect(),
            stats,
        ))
    }
}

/// One weight or scale slice from the caller's checked checkpoint index.
/// The destination length is the exact size of the slice.
pub struct ExpertSlice<'a> {
    pub source: &'a MappedFile,
    pub offset: usize,
    pub crc32: u32,
    pub destination: &'a mut [u8],
}

/// Read disjoint slices into slot buffers in parallel. The caller must discard
/// all destinations on error. CRC checks cover each complete, unpadded slice.
pub fn read_checked(slices: &mut [ExpertSlice<'_>]) -> Result<()> {
    for slice in slices.iter() {
        let end = slice.offset.checked_add(slice.destination.len());
        if slice.destination.is_empty()
            || !matches!(end, Some(n) if n <= slice.source.as_ref().len())
        {
            return Err(Error::new(ErrorKind::InvalidInput, "invalid expert slice"));
        }
    }
    slices.par_iter_mut().try_for_each(|slice| {
        let end = slice.offset + slice.destination.len();
        let bytes = &slice.source.as_ref()[slice.offset..end];
        if crc32fast::hash(bytes) != slice.crc32 {
            return Err(Error::new(
                ErrorKind::InvalidData,
                format!("CRC mismatch at expert offset {}", slice.offset),
            ));
        }
        slice.destination.copy_from_slice(bytes);
        Ok(())
    })
}
