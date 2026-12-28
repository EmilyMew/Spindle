#![cfg(feature = "expert-cache")]

use apxinf_loader::{
    experts::{read_checked, ExpertSlice, ExpertSlots, Phase},
    MappedFile,
};
use std::io::{ErrorKind, Write};
use tempfile::NamedTempFile;

#[test]
fn verification_batches_count_only_distinct_misses() {
    for width in [30, 36] {
        for misses in [0, 1, 23, 24, 25, width] {
            let mut cache = ExpertSlots::new(384, 40, 24).unwrap();
            let ids: Vec<_> = (0..width).collect();
            let hits = cache
                .ensure(&ids[misses..], Phase::Decode, |_| Ok(()))
                .unwrap();
            let mut chunks = Vec::new();
            let slots = cache
                .ensure(&ids, Phase::Decode, |batch| {
                    chunks.push(batch.len());
                    Ok(())
                })
                .unwrap();
            assert_eq!(slots[misses..], hits);
            let expected = match misses {
                0 => vec![],
                1..=24 => vec![misses],
                _ => vec![24, misses - 24],
            };
            assert_eq!(chunks, expected);
            assert_eq!(
                cache
                    .ensure(&ids, Phase::Decode, |_| panic!("unexpected read"))
                    .unwrap(),
                slots
            );
        }
    }
}

#[test]
fn late_hits_survive_and_duplicates_keep_route_order() {
    let mut cache = ExpertSlots::new(6, 3, 2).unwrap();
    let first = cache.ensure(&[0, 1, 2], Phase::Decode, |_| Ok(())).unwrap();
    let slots = cache
        .ensure(&[4, 4, 0, 3, 0], Phase::Decode, |batch| {
            assert_eq!(batch.len(), 2);
            assert_eq!((batch[0].expert, batch[1].expert), (4, 3));
            Ok(())
        })
        .unwrap();
    // All initial scores tie. The two oldest unprotected slots are reused in order.
    assert_eq!(slots, [first[1], first[1], first[0], first[2], first[0]]);
}

#[test]
fn only_wide_prefill_is_discounted() {
    for phase in [Phase::Prefill, Phase::Decode] {
        let mut cache = ExpertSlots::new(4, 3, 1).unwrap();
        let older = cache.ensure(&[0], Phase::Decode, |_| Ok(())).unwrap()[0];
        let wide = cache.ensure(&[1, 2], phase, |_| Ok(())).unwrap();
        let victim = cache.ensure(&[3], Phase::Decode, |_| Ok(())).unwrap()[0];
        assert_eq!(
            victim,
            if phase == Phase::Prefill {
                wide[0]
            } else {
                older
            }
        );
    }
}

#[test]
fn failed_second_chunk_releases_every_destination_and_keeps_hits() {
    let mut cache = ExpertSlots::new(7, 4, 2).unwrap();
    let initial = cache.ensure(&[0, 1, 2], Phase::Decode, |_| Ok(())).unwrap();
    let ids = [3, 4, 5, 0];
    let mut attempted = Vec::new();
    let result = cache.ensure(&ids, Phase::Decode, |batch| {
        attempted.extend_from_slice(batch);
        if batch.len() == 1 {
            Err(ErrorKind::Interrupted.into())
        } else {
            Ok(())
        }
    });
    assert_eq!(result.unwrap_err().kind(), ErrorKind::Interrupted);
    assert_eq!(attempted.len(), 3);
    assert_eq!(
        cache.ensure(&[0], Phase::Decode, |_| panic!()).unwrap(),
        [initial[0]]
    );
    let mut retry = Vec::new();
    let result = cache
        .ensure(&ids, Phase::Decode, |batch| {
            retry.extend_from_slice(batch);
            Ok(())
        })
        .unwrap();
    assert_eq!(retry, attempted);
    assert_eq!(result[3], initial[0]);
    let mut reread = Vec::new();
    cache
        .ensure(&[1, 2], Phase::Decode, |batch| {
            reread.extend(batch.iter().map(|f| f.expert));
            Ok(())
        })
        .unwrap();
    assert_eq!(reread, [1, 2]);
}

#[test]
fn malformed_routes_do_not_displace_valid_entries() {
    for (experts, capacity, limit) in [(0, 1, 1), (4, 0, 1), (4, 5, 2), (4, 2, 0)] {
        assert!(ExpertSlots::new(experts, capacity, limit).is_err());
    }
    let mut cache = ExpertSlots::new(4, 2, 1).unwrap();
    let slots = cache.ensure(&[2, 3], Phase::Decode, |_| Ok(())).unwrap();
    for route in [&[0, 1, 2][..], &[1, 4]] {
        assert!(cache.ensure(route, Phase::Decode, |_| panic!()).is_err());
    }
    assert_eq!(
        cache.ensure(&[2, 3], Phase::Decode, |_| panic!()).unwrap(),
        slots
    );
}

#[test]
fn corrupt_expert_is_reloaded_before_publication() {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(b"headAAAABBBB").unwrap();
    let source = MappedFile::open(file.path()).unwrap();
    let mut cache = ExpertSlots::new(2, 2, 2).unwrap();
    let mut buffers = [[0; 4]; 2];
    for corrupt in [true, false] {
        let result = cache.ensure(&[1, 0], Phase::Decode, |batch| {
            assert_eq!(batch.len(), 2);
            let mut slices: Vec<_> = buffers
                .iter_mut()
                .enumerate()
                .map(|(slot, destination)| {
                    let id = batch.iter().find(|f| f.slot == slot).unwrap().expert;
                    let expected = if id == 0 { b"AAAA" } else { b"BBBB" };
                    ExpertSlice {
                        source: &source,
                        offset: 4 + 4 * id,
                        crc32: crc32fast::hash(expected) ^ u32::from(corrupt && id == 0),
                        destination,
                    }
                })
                .collect();
            read_checked(&mut slices)
        });
        if corrupt {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidData);
        } else {
            let slots = result.unwrap();
            assert_eq!(&buffers[slots[0]], b"BBBB");
            assert_eq!(&buffers[slots[1]], b"AAAA");
        }
    }
}

#[test]
fn invalid_extent_stops_the_batch_before_any_write() {
    let mut file = NamedTempFile::new().unwrap();
    file.write_all(b"ABC").unwrap();
    let source = MappedFile::open(file.path()).unwrap();
    for offset in [3, usize::MAX] {
        let mut first = [0];
        let mut second = [0];
        let result = read_checked(&mut [
            ExpertSlice {
                source: &source,
                offset: 0,
                crc32: crc32fast::hash(b"A"),
                destination: &mut first,
            },
            ExpertSlice {
                source: &source,
                offset,
                crc32: 0,
                destination: &mut second,
            },
        ]);
        assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidInput);
        assert_eq!(first, [0]);
    }
}

#[test]
fn one_fill_can_read_weights_and_scales_from_different_shards() {
    let mut weights = NamedTempFile::new().unwrap();
    let mut scales = NamedTempFile::new().unwrap();
    weights.write_all(b"headabcdefgh").unwrap();
    scales.write_all(b"headerXY").unwrap();
    let weights = MappedFile::open(weights.path()).unwrap();
    let scales = MappedFile::open(scales.path()).unwrap();

    let mut cache = ExpertSlots::new(2, 1, 1).unwrap();
    let mut weight = [0; 4];
    let mut scale = [0; 1];
    let mut reads = 0;
    for id in [1, 1, 0] {
        let expected_weight = [b"abcd", b"efgh"][id];
        let expected_scale = [b"X", b"Y"][id];
        let slots = cache
            .ensure(&[id, id], Phase::Decode, |batch| {
                reads += 1;
                assert_eq!(batch.len(), 1);
                let fill = batch[0];
                assert_eq!(fill.slot, 0);
                read_checked(&mut [
                    ExpertSlice {
                        source: &weights,
                        offset: 4 + fill.expert * 4,
                        crc32: crc32fast::hash(expected_weight),
                        destination: &mut weight,
                    },
                    ExpertSlice {
                        source: &scales,
                        offset: 6 + fill.expert,
                        crc32: crc32fast::hash(expected_scale),
                        destination: &mut scale,
                    },
                ])
            })
            .unwrap();
        assert_eq!(slots, [0, 0]);
        assert_eq!(&weight, expected_weight);
        assert_eq!(&scale, expected_scale);
    }
    assert_eq!(reads, 2);
}

#[test]
fn tentative_seeds_protect_late_hits_and_preserve_admission_order() {
    let mut map = ExpertSlots::new(128, 4, 2).unwrap();
    assert!(map.prime(&[1, 1]).is_err());
    assert!(map.prime(&[128]).is_err());
    assert!(map.prime(&[0, 1, 2, 3, 4]).is_err());
    map.prime(&[10, 11, 12, 13]).unwrap();
    assert!(map.prime(&[]).is_err());
    let mut filled = Vec::new();
    let row = map
        .ensure(&[7, 13, 7, 8], Phase::Decode, |batch| {
            filled.extend_from_slice(batch);
            Ok(())
        })
        .unwrap();
    assert_eq!(row, [1, 3, 1, 2]);
    assert_eq!(filled.iter().map(|f| f.expert).collect::<Vec<_>>(), [7, 8]);
    // First remove the best remaining tentative row, then the oldest admission.
    assert_eq!(map.ensure(&[9], Phase::Decode, |_| Ok(())).unwrap(), [0]);
    assert_eq!(map.ensure(&[1], Phase::Decode, |_| Ok(())).unwrap(), [1]);
    assert_eq!(
        map.ensure(&[13, 8], Phase::Decode, |_| unreachable!())
            .unwrap(),
        [3, 2]
    );
}

#[test]
fn failed_seeded_fill_does_not_publish_partial_rows() {
    let mut map = ExpertSlots::new(128, 3, 1).unwrap();
    map.prime(&[1, 2, 3]).unwrap();
    let mut n = 0;
    assert!(map
        .ensure(&[3, 5, 6], Phase::Decode, |_| {
            n += 1;
            if n == 2 {
                return Err(std::io::Error::other("failed second chunk"));
            }
            Ok(())
        })
        .is_err());
    let mut writes = 0;
    let result = map
        .ensure(&[5, 6, 3], Phase::Decode, |f| {
            writes += f.len();
            Ok(())
        })
        .unwrap();
    assert_eq!(result, [0, 1, 2]);
    assert_eq!(writes, 2);
}

/// Fingerprint the miss mask and eight physical destinations on each visit.
/// Fixtures from an independent Python owner-array simulation. Each trace
/// starts with ranked expert IDs 0..seeds and a fresh deterministic sampler.
#[test]
fn seeded_slot_replay() {
    for (capacity, seeds, expected) in [
        (8, 0, 17744450785584749150u64),
        (8, 8, 16546973001900548442u64),
        (12, 0, 16241439261275308986u64),
        (12, 8, 6023553988072316516u64),
        (12, 12, 6023553988072316516u64),
        (16, 0, 7239850096000555473u64),
        (16, 8, 7833208413062558045u64),
        (16, 16, 13137736323321712897u64),
        (32, 0, 3252612058267776883u64),
        (32, 8, 4612509303869437290u64),
        (32, 32, 5305140196256025695u64),
        (48, 0, 13448559204372386531u64),
        (48, 8, 11094506322538369937u64),
        (48, 48, 17461325383839629840u64),
    ] {
        let mut cache = ExpertSlots::new(128, capacity, 8).unwrap();
        cache.prime(&(0..seeds).collect::<Vec<_>>()).unwrap();
        let mut state = 1337u32;
        let mut result = 0u64;
        for _ in 0..128 {
            let mut ids = Vec::new();
            while ids.len() < 8 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let id = ((state >> 16) % 64) as usize;
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
            let mut mask = 0usize;
            let slots = cache
                .ensure(&ids, Phase::Decode, |fills| {
                    for f in fills {
                        mask |= 1 << ids.iter().position(|&id| id == f.expert).unwrap();
                    }
                    Ok(())
                })
                .unwrap();
            for value in std::iter::once(mask).chain(slots) {
                result = result.wrapping_mul(257).wrapping_add(value as u64);
            }
        }
        assert_eq!(result, expected, "capacity {capacity}, seeds {seeds}");
    }
}

#[test]
fn custom_ranking_cannot_evict_hits_or_change_fill_order() {
    use apxinf_loader::experts::{Candidate, EvictionPolicy};
    struct HighIdFirst;
    impl EvictionPolicy for HighIdFirst {
        fn score(&self, c: Candidate) -> f64 {
            -(c.expert as f64)
        }
    }
    let mut cache = ExpertSlots::with_policy(8, 4, 2, HighIdFirst).unwrap();
    let slots = cache
        .ensure(&[0, 1, 2, 3], Phase::Decode, |_| Ok(()))
        .unwrap();
    let next = cache.ensure(&[4, 5, 3], Phase::Decode, |_| Ok(())).unwrap();
    assert_eq!(next, [slots[2], slots[1], slots[3]]);
}

#[test]
fn gh_rejects_invalid_statistics() {
    for (period, n, count) in [(0, 4, 1), (2, 4, 1), (3, 4, 1), (1, 4, 5), (1, 0, 0)] {
        assert!(ExpertSlots::with_gh(8, 8, period, &[count; 16], n).is_err());
    }
}

// Independent active set. Recompute the score from complete visit timestamps
// instead of maintaining a ring or reusing the production scoring functions.
#[test]
fn gh_matches_prefix_replay() {
    for period in [1u8, 3] {
        let p = period as usize;
        let counts: Vec<_> = (0..32).map(|i| (i % 4) * p).collect();
        for cap in [8, 14, 23] {
            for seeded in [false, true] {
                let mut map = ExpertSlots::with_gh(cap, 8, period, &counts, 12 * p).unwrap();
                let mut pending: Vec<_> = (0..if seeded { cap } else { 0 }).collect();
                map.prime(&pending).unwrap();
                let mut active = Vec::<usize>::new();
                let mut times = vec![Vec::<usize>::new(); 32];
                let mut rng = 39u32;
                for t in 1..=144 {
                    let mut ids = vec![];
                    while ids.len() < 8 {
                        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
                        let id = ((rng >> 16) % 32) as usize;
                        if !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                    let expected: Vec<_> = ids
                        .iter()
                        .copied()
                        .filter(|id| !active.contains(id) && !pending.contains(id))
                        .collect();
                    let mut missing = vec![];
                    map.ensure(&ids, Phase::Decode, |batch| {
                        missing.extend(batch.iter().map(|f| f.expert));
                        Ok(())
                    })
                    .unwrap();
                    assert_eq!(
                        missing, expected,
                        "p={period},cap={cap},seed={seeded},visit={t}"
                    );
                    let (hits, new): (Vec<_>, Vec<_>) =
                        ids.iter().copied().partition(|id| active.contains(id));
                    active.retain(|id| !ids.contains(id));
                    pending.retain(|id| !ids.contains(id));
                    let score = |id: usize| {
                        let h = &times[id];
                        let mut fast = 0.0;
                        let mut slow = 0.0;
                        let mut prev = 0;
                        for &when in h {
                            fast = fast * (-((when - prev) as f64) / 8.).exp2() + 1.;
                            slow = slow * (-((when - prev) as f64) / 64.).exp2() + 1.;
                            prev = when;
                        }
                        let a = t - prev;
                        let gaps: Vec<_> =
                            h.windows(2).rev().take(3).map(|w| w[1] - w[0]).collect();
                        let u: usize = gaps
                            .iter()
                            .copied()
                            .filter(|&g| g > a && g <= a + p)
                            .map(|g| a + p + 1 - g)
                            .sum();
                        fast * (-(a as f64) / 8.).exp2()
                            + 0.18 * (slow * (-(a as f64) / 64.).exp2())
                            + 1.5 * u as f64 / (p * (1 + gaps.len())) as f64
                            + (8 * counts[id]) as f64 / (12 * p) as f64
                                * (-(t as f64) / (8 * p) as f64).exp2()
                    };
                    while active.len() + 8 > cap {
                        let victim = active
                            .iter()
                            .enumerate()
                            .min_by(|(_, a), (_, b)| score(**a).total_cmp(&score(**b)))
                            .unwrap()
                            .0;
                        active.remove(victim);
                    }
                    active.extend(hits);
                    active.extend(new);
                    pending.truncate(cap - active.len());
                    for id in ids {
                        times[id].push(t);
                    }
                }
            }
        }
    }
}

#[test]
fn cpu_replay_accounts_for_seeds_and_uses_no_backing_store() {
    let replay = || {
        let mut cache = ExpertSlots::new(8, 4, 2).unwrap();
        cache.prime(&[0, 1, 2, 3]).unwrap();
        cache
            .replay(&[vec![3, 4, 4], vec![4, 5, 6], vec![5, 7, 3]])
            .unwrap()
    };
    let a = replay();
    assert_eq!(a, replay());
    assert_eq!(a[0].stats.redeemed, 1);
    assert_eq!(a[0].stats.discarded_seeds, 1);
    assert_eq!(a[0].stats.misses, 1);
    assert_eq!(a[0].slots, [3, 2, 2]);
    assert_eq!(a[1].stats.discarded_seeds, 2);
    assert_eq!(a[1].stats.hits, 1);
    assert_eq!(a[2].stats.evictions, 1);
    assert_eq!(a[2].stats.visit, 3);
    for f in a {
        assert_eq!(f.fills.len(), f.stats.misses);
    }
}

// Future information is supplied only by this test fixture.
#[test]
fn offline_predictions_are_bounded_and_do_not_override_top_k() {
    use apxinf_loader::experts::ReusePredictor;
    use std::num::NonZeroUsize;
    struct Future(Vec<Vec<usize>>);
    impl ReusePredictor for Future {
        fn will_reuse(&mut self, t: u64, expert: usize, horizon: NonZeroUsize) -> bool {
            self.0
                .iter()
                .skip(t as usize)
                .take(horizon.get())
                .any(|ids| ids.contains(&expert))
        }
    }
    // At t=2 the lower-priority candidates are 0,1,2,3,4. Protect 5.
    // Their answers are yes,no,yes,no,no. With two queries, drop 1 and
    // unasked 2. With four queries, stop on the second no and keep 2.
    let routes = vec![vec![0, 1, 2, 3, 4, 5], vec![6, 7, 5], vec![0, 2]];
    let run = |extra| {
        let mut map = ExpertSlots::with_gh(6, 8, 3, &[0; 8], 3).unwrap();
        map.prime(&[]).unwrap();
        map.with_reuse(NonZeroUsize::new(7).unwrap(), extra, Future(routes.clone()))
            .replay(&routes)
            .unwrap()
    };
    let limited = run(Some(0));
    let full = run(None);
    assert_eq!(full, run(Some(usize::MAX)));
    assert_eq!(full[0].stats.queries, 0);
    assert_eq!(full[1].stats.candidates, 5);
    assert_eq!(full[1].stats.queries, 4);
    assert_eq!(full[1].stats.predicted_reuse, 2);
    assert_eq!(full[1].slots, [1, 3, 5]);
    assert_eq!(limited[1].stats.queries, 2);
    assert_eq!(limited[1].slots, [1, 2, 5]);
    assert_eq!(limited[2].stats.misses, 1);
    assert_eq!(full[2].stats.misses, 0);
}
