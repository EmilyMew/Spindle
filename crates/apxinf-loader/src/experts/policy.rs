//! Policies rank unprotected residents. They cannot alter slot ownership.
#[derive(Debug, Clone, Copy)]
pub struct Candidate {
    pub expert: usize,
    pub visit: u64,
    pub age: u64,
    pub decayed: f64,
}

/// One instance per layer and request. Lower scores are evicted first.
/// A closed gap is reported on repeated use, even after eviction.
pub trait EvictionPolicy: Send + Sync {
    fn observe_gap(&mut self, _expert: usize, _gap: u64) {}
    fn score(&self, candidate: Candidate) -> f64;
}

/// Original #304 ranking. Stable ties retain the most recent update.
pub struct Decayed;
impl EvictionPolicy for Decayed {
    fn score(&self, c: Candidate) -> f64 {
        c.decayed
    }
}

/// GH uses per-expert closed intervals and an immutable prefill prior.
/// Neither eviction nor the physical location of a row affects its history.
pub(super) struct Gh {
    period: u64,
    priors: Vec<f64>,
    gaps: Vec<[u64; 3]>,
}

impl Gh {
    pub(super) fn new(period: u64, counts: &[usize], positions: usize) -> Self {
        Self {
            period,
            priors: counts
                .iter()
                .map(|&n| 8.0 * n as f64 / positions as f64)
                .collect(),
            gaps: vec![[0; 3]; counts.len()],
        }
    }
}

impl EvictionPolicy for Gh {
    fn observe_gap(&mut self, expert: usize, gap: u64) {
        let history = &mut self.gaps[expert];
        history.rotate_right(1);
        history[0] = gap;
    }

    fn score(&self, c: Candidate) -> f64 {
        let mut n = 0;
        let mut units = 0;
        for &g in &self.gaps[c.expert] {
            if g == 0 {
                break;
            }
            n += 1;
            if g > c.age && g - c.age <= self.period {
                units += self.period + 1 - (g - c.age);
            }
        }
        let gap_bonus = 1.5 * units as f64 / (self.period * (1 + n)) as f64;
        let decay = (-(c.visit as f64) / (8 * self.period) as f64).exp2();
        c.decayed + gap_bonus + self.priors[c.expert] * decay
    }
}
