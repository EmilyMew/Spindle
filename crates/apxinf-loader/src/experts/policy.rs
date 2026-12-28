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
