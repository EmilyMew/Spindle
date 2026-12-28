//! Optional second stage after eviction ranking, scoped to one physical bank.
use std::num::NonZeroUsize;

/// Implementations predict from request-local information available at this
/// visit. The horizon counts subsequent visits to this bank, not tokens.
pub trait ReusePredictor: Send + Sync {
    fn will_reuse(&mut self, visit: u64, expert: usize, horizon: NonZeroUsize) -> bool;
}

pub(super) struct Query {
    pub horizon: NonZeroUsize,
    pub extra: Option<usize>,
    pub predictor: Box<dyn ReusePredictor>,
}

impl Query {
    /// Keep the base ordering within each class. Stop once all victims can
    /// come from negative answers. Unasked rows rank between no and yes.
    pub fn reorder(
        &mut self,
        ranked: &mut [(usize, f64)],
        count: usize,
        visit: u64,
    ) -> (usize, usize) {
        if count == 0 {
            return (0, 0);
        }
        let limit = self
            .extra
            .map_or(ranked.len(), |b| count.saturating_add(b).min(ranked.len()));
        let mut no = Vec::with_capacity(count);
        let mut yes = Vec::new();
        for &item in &ranked[..limit] {
            if self.predictor.will_reuse(visit, item.0, self.horizon) {
                yes.push(item);
            } else {
                no.push(item);
                if no.len() == count {
                    break;
                }
            }
        }
        let asked = no.len() + yes.len();
        ranked.copy_within(asked.., no.len());
        ranked[..no.len()].copy_from_slice(&no);
        let split = ranked.len() - yes.len();
        ranked[split..].copy_from_slice(&yes);
        (asked, yes.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Answers {
        bits: usize,
        asked: usize,
    }
    impl ReusePredictor for Answers {
        fn will_reuse(&mut self, visit: u64, id: usize, h: NonZeroUsize) -> bool {
            assert_eq!((visit, id, h.get()), (31, self.asked, 7));
            self.asked += 1;
            self.bits & (1 << id) != 0
        }
    }

    #[test]
    fn bounded_queries_match_independent_visible_prefix_sort() {
        let mut cases = 0;
        for len in 0..=8 {
            for bits in 0..1usize << len {
                let bit = |i: usize| (bits >> i) & 1;
                for n in 0..=len {
                    let stop = if n == 0 {
                        0
                    } else {
                        (0..len)
                            .filter(|&i| bit(i) == 0)
                            .nth(n - 1)
                            .map_or(len, |i| i + 1)
                    };
                    for extra in (0..=8).map(Some).chain([None]) {
                        let visible = stop.min(n + extra.unwrap_or(len));
                        let mut reference: Vec<_> = (0..len).collect();
                        reference.sort_by_key(|&i| if i >= visible { 1 } else { 2 * bit(i) });
                        let mut query = Query {
                            horizon: NonZeroUsize::new(7).unwrap(),
                            extra,
                            predictor: Box::new(Answers { bits, asked: 0 }),
                        };
                        let mut ranked: Vec<_> = (0..len).map(|i| (i, 0.)).collect();
                        let result = query.reorder(&mut ranked, n, 31);
                        assert_eq!(result, (visible, (0..visible).map(bit).sum()));
                        assert!(ranked.iter().map(|x| x.0).eq(reference));
                        cases += 1;
                    }
                }
            }
        }
        assert_eq!(cases, 40_970);
    }
}
