//! Portable metadata and routing tests. No MLX link or tensor data needed.
#![allow(dead_code)]
#[path = "../src/metal_inkling2/header.rs"]
mod header;
#[path = "../src/metal_inkling2/mini_layout.rs"]
mod mini_layout;
use mini_layout::{compact_hint, seeds, Layout, Options, Seed};

#[test]
fn sliding_kv_is_opt_in_and_decode_only() {
    use mini_layout::SlidingKv;
    use std::ffi::OsStr;

    assert_eq!(SlidingKv::parse(None).unwrap(), SlidingKv::Eager);
    for (name, mode) in [("eager", SlidingKv::Eager), ("split", SlidingKv::Split)] {
        assert_eq!(SlidingKv::parse(Some(OsStr::new(name))).unwrap(), mode);
    }
    for invalid in ["", "auto", "1", "Split", "joint", "window", "fused"] {
        assert!(SlidingKv::parse(Some(OsStr::new(invalid))).is_err());
    }
    assert!(!SlidingKv::Eager.fuses(false, 1, 1));
    let split = SlidingKv::Split;
    assert!(split.fuses(false, 1, 1));
    assert!(!split.fuses(true, 1, 1));
    assert!(!split.fuses(true, 1, 32));
    assert!(!split.fuses(false, 1, 2));
    assert!(!split.fuses(false, 2, 1));
}

#[test]
fn attention_start_is_opt_in_and_decode_only() {
    use mini_layout::AttentionStart;
    use std::ffi::OsStr;

    assert_eq!(AttentionStart::parse(None).unwrap(), AttentionStart::Eager);
    for (name, mode) in [
        ("eager", AttentionStart::Eager),
        ("window", AttentionStart::FusedWindow),
        ("next", AttentionStart::FusedNext),
    ] {
        assert_eq!(AttentionStart::parse(Some(OsStr::new(name))).unwrap(), mode);
        assert_eq!(mode.for_step(false, 1, 1), mode);
        for (prefill, batch, length) in [
            (true, 1, 1),
            (true, 1, 9),
            (true, 1, 128),
            (false, 2, 1),
            (false, 1, 2),
            (false, 1, 0),
        ] {
            assert_eq!(mode.for_step(prefill, batch, length), AttentionStart::Eager);
        }
    }
    for invalid in [
        "",
        "auto",
        "1",
        "Window",
        "Next",
        "next ",
        "window,next",
        "fused",
    ] {
        assert!(AttentionStart::parse(Some(OsStr::new(invalid))).is_err());
    }
}

#[test]
fn mlp_tail_is_opt_in_and_decode_only() {
    use mini_layout::MlpTail;
    use std::ffi::OsStr;

    assert_eq!(MlpTail::parse(None).unwrap(), MlpTail::Eager);
    for (name, mode) in [("eager", MlpTail::Eager), ("fused", MlpTail::Fused)] {
        assert_eq!(MlpTail::parse(Some(OsStr::new(name))).unwrap(), mode);
    }
    for invalid in ["", "auto", "1", "Fused"] {
        assert!(MlpTail::parse(Some(OsStr::new(invalid))).is_err());
    }
    assert!(!MlpTail::Eager.fuses(false, 1, 1));
    assert!(MlpTail::Fused.fuses(false, 1, 1));
    assert!(!MlpTail::Fused.fuses(true, 1, 1));
    assert!(!MlpTail::Fused.fuses(true, 1, 32));
    assert!(!MlpTail::Fused.fuses(false, 1, 2));
    assert!(!MlpTail::Fused.fuses(false, 2, 1));
}

#[test]
fn splice_plan_matches_direct_row_replacement() {
    use mini_layout::{splice_plan, Span};
    // Distinguish every resident and packed row, including the two edges.
    fn check(cap: usize, slots: &[usize]) {
        let spans = splice_plan(cap, slots).unwrap();
        let resident: Vec<_> = (0..cap).collect();
        let packed: Vec<_> = (cap..cap + slots.len()).collect();
        let mut direct = resident.clone();
        for (&slot, &value) in slots.iter().zip(&packed) {
            direct[slot] = value;
        }
        let mut actual = Vec::new();
        for (i, span) in spans.iter().enumerate() {
            let rows = match span {
                Span::Resident(r) => &resident[r.clone()],
                Span::Packed(r) => &packed[r.clone()],
            };
            assert!(!rows.is_empty());
            if i > 0 {
                assert_ne!(
                    std::mem::discriminant(span),
                    std::mem::discriminant(&spans[i - 1])
                );
            }
            actual.extend_from_slice(rows);
        }
        assert_eq!(actual, direct, "capacity {cap}, slots {slots:?}");
    }
    for cap in 8..=12 {
        for mask in 1u32..1 << cap {
            if mask.count_ones() <= 8 {
                let slots: Vec<_> = (0..cap).filter(|i| mask & (1 << i) != 0).collect();
                check(cap, &slots);
            }
        }
    }
    check(128, &[0, 1, 33, 64, 65, 93, 126, 127]);
    check(128, &[1, 3, 5, 7, 9, 11, 13, 15]);
}

#[test]
fn decode_fill_rejects_invalid_mode_and_destinations() {
    use mini_layout::{splice_plan, FillMode};
    assert_eq!(FillMode::parse("slice").unwrap(), FillMode::Slice);
    assert_eq!(FillMode::parse("splice").unwrap(), FillMode::Splice);
    assert!(FillMode::parse("auto").is_err());
    for bad in [&[][..], &[1, 1], &[4, 2], &[8], &[usize::MAX]] {
        assert!(splice_plan(8, bad).is_err());
    }
    assert!(splice_plan(16, &[0, 1, 2, 3, 4, 5, 6, 7, 8]).is_err());
}

#[test]
fn physical_capacity_follows_checkpoint_layers() {
    let o = Options::parse("32,12,8", "freq_cap").unwrap();
    assert_eq!(
        [0, 5, 6, 17, 18, 19, 20, 23].map(|i| o.capacity(i)),
        [12, 12, 32, 32, 12, 12, 8, 8]
    );
    for invalid in ["7,8,8", "48,16", "48,16,129", "8,8,8,8"] {
        assert!(Options::parse(invalid, "cold").is_err());
    }
    assert!(Options::parse("48,16,16", "hot").is_err());
}

#[test]
fn frequency_then_last_token_then_id() {
    let ids = [8, 7, 6, 5, 4, 3, 2, 1, 12, 11, 10, 9, 8, 7, 6, 5];
    assert_eq!(seeds(&ids, 12, Seed::Cold), Vec::<usize>::new());
    assert_eq!(seeds(&ids, 12, Seed::Freq8), [5, 6, 7, 8, 9, 10, 11, 12]);
    assert_eq!(
        seeds(&ids, 10, Seed::FreqCap),
        [5, 6, 7, 8, 9, 10, 11, 12, 1, 2]
    );
}

#[test]
fn compact_hint_only_changes_for_middle_dispatch_crossing() {
    assert!(!compact_hint(6, 256, 64));
    assert!(compact_hint(5, 256, 64));
    assert!(compact_hint(18, 256, 64));
    assert!(compact_hint(17, 256, 65));
    assert!(compact_hint(17, 512, 64));
}

#[test]
fn reject_ambiguous_and_truncated_headers() {
    let field = r#""model.llm.x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}"#;
    let opts = Options::parse("48,16,16", "cold").unwrap();
    let check = |s: String, size, expected: &str| {
        let plan = mini_layout::CapacityPlan::parse(opts, None, None).unwrap();
        let err = Layout::with_plan(s.as_bytes(), 8 + s.len() + size, opts, plan)
            .err()
            .unwrap();
        assert!(err.to_string().contains(expected), "{err}");
    };
    check(format!("{{{field},{field}}}"), 2, "duplicate");
    check(
        format!("{{{field},{}}}", field.replace(".x", ".y")),
        2,
        "overlapping",
    );
    check(format!("{{{field}}}"), 1, "extent");
}

#[test]
#[ignore = "requires INKLING2_BASE_DIR with original Mini Base shard"]
fn original_mini_metadata() {
    let path = std::path::PathBuf::from(std::env::var_os("INKLING2_BASE_DIR").unwrap());
    let layout = Layout::scan(&path, Options::from_env().unwrap()).unwrap();
    let i = layout.info;
    assert_eq!(i.skipped_vision_bytes, 636_512_256);
    assert_eq!(i.fixed_text_bytes, 3_218_914_464);
    assert_eq!(i.expert_bytes, 15_670_444_032);
    assert_eq!(i.slot_bytes, i.plan.slot_bytes());
    assert_eq!(i.logical_bytes, i.slot_bytes + mini_layout::FIXED_RESERVE);
    assert_eq!(layout.planes.len(), 24);
}

#[test]
fn explicit_layers_and_budget_edges() {
    use mini_layout::CapacityPlan;
    let base = Options::parse("48,16,16", "cold").unwrap();
    let plan = |s, b| CapacityPlan::parse(base, s, b);
    assert_eq!(plan(None, None).unwrap().slot_bytes(), 3_678_732_288);
    assert!(plan(None, Some("6442450944")).is_err());
    let open = plan(Some("open"), None).unwrap();
    assert_eq!(open.slot_bytes(), 2_544_058_368);
    assert_eq!(open.check_budget(0).unwrap(), 6_441_952_256);
    assert!(open.check_budget(3_897_893_888 + 498_689).is_err());
    assert!(open.check_budget(usize::MAX).is_err());
    assert!(plan(Some("open"), Some("6441952255")).is_err());
    assert!(plan(Some("open"), Some("6441952256")).is_ok());
    let csv = (0..24)
        .map(|i| open.capacity(i).to_string())
        .collect::<Vec<_>>()
        .join(",");
    assert_eq!(plan(Some(&csv), Some("6442450944")).unwrap(), open);
    for bad in [
        csv[3..].to_string(),
        format!("{csv},8"),
        format!("7,{}", &csv[3..]),
        format!("129,{}", &csv[3..]),
    ] {
        assert!(CapacityPlan::parse(base, Some(&bad), None).is_err());
    }
}

#[test]
fn ranking_is_explicit() {
    use mini_layout::Ranking;
    assert_eq!(Ranking::parse("304").unwrap(), Ranking::Decayed);
    assert_eq!(Ranking::parse("gh").unwrap(), Ranking::Gh);
    assert!(Ranking::parse("oracle").is_err());
}

#[test]
fn max_resident_matches_open_and_scales_in_physical_order() {
    use mini_layout::CapacityPlan;
    let parse = CapacityPlan::from_max_resident;
    let grouped = Options::parse("48,16,16", "cold").unwrap();
    let open = CapacityPlan::parse(grouped, Some("open"), Some("8589934592")).unwrap();
    assert_eq!(parse("6g").unwrap(), open);
    let eight = parse("8GiB").unwrap();
    for spec in ["8G", "8192m", "8388608k", "8589934592", "8589934592B"] {
        assert_eq!(parse(spec).unwrap(), eight);
    }
    assert_eq!(eight.budget_bytes, Some(8 << 30));
    assert_eq!(
        std::array::from_fn::<usize, 24, _>(|i| eight.capacity(i)),
        [
            33, 33, 34, 34, 30, 36, 47, 43, 40, 40, 42, 47, 47, 39, 42, 46, 51, 53, 34, 32,
            30, 37, 33, 33,
        ]
    );
    assert_eq!(eight.slot_bytes(), 4_688_741_376);
    assert_eq!(eight.check_budget(0).unwrap(), 8_586_635_264);
    assert!(eight.check_budget(3_897_893_888 + 3_299_329).is_err());
}

#[test]
fn max_resident_bounds_and_exact_slot_transitions() {
    use mini_layout::CapacityPlan;
    let parse = CapacityPlan::from_max_resident;
    for bad in ["", "0", "g", "+8g", "8GB", "8.0g", "8g ", "-1", "4877296639"] {
        assert!(parse(bad).is_err(), "{bad}");
    }
    assert!(parse(&format!("{}g", usize::MAX)).is_err());
    let base = parse("4877296640").unwrap();
    assert!((0..24).all(|i| base.capacity(i) == 8));
    let mut last = base;
    for (limit, count, charge) in [
        ("6g", 518, 6_441_952_256),
        ("8g", 936, 8_586_635_264),
        ("10g", 1_353, 10_734_304_256),
        ("12g", 1_772, 12_883_466_240),
        ("14g", 2_189, 15_031_135_232),
        ("20g", 3_072, 19_568_337_920),
    ] {
        let plan = parse(limit).unwrap();
        assert!((0..24).all(|i| (last.capacity(i)..=128).contains(&plan.capacity(i))));
        assert_eq!((0..24).map(|i| plan.capacity(i)).sum::<usize>(), count);
        assert_eq!(plan.check_budget(0).unwrap(), charge);
        assert_eq!(parse(&charge.to_string()).unwrap().check_budget(0).unwrap(), charge);
        let below = parse(&(charge - 1).to_string()).unwrap();
        assert_eq!((0..24).map(|i| below.capacity(i)).sum::<usize>(), count - 1);
        last = plan;
    }
}

#[test]
fn immutable_expert_offsets_and_cold_only() {
    use mini_layout::{expert_row_offset as offset, FillMode};
    let mode = FillMode::parse("rows").unwrap();
    assert_eq!(mode, FillMode::Rows);
    assert!(mode.validate_seed(Seed::Cold).is_ok());
    for seed in [Seed::Freq8, Seed::FreqCap] {
        assert!(mode.validate_seed(seed).is_err());
        assert!(FillMode::Slice.validate_seed(seed).is_ok());
    }
    for (word, width) in [(4, 288), (4, 576), (1, 144), (1, 36)] {
        for id in 0..128 {
            assert_eq!(
                offset(13, &[128, 2304, width], word, id).unwrap(),
                13 + id as usize * 2304 * width * word
            );
        }
    }
    assert!(offset(0, &[128, 1, 1], 1, 128).is_err());
    assert!(offset(0, &[128, 1], 1, 0).is_err());
    assert!(offset(usize::MAX, &[128, 1, 1], 1, 0).is_err());
    assert!(offset(0, &[128, usize::MAX, 2], 4, 1).is_err());
}

#[test]
fn immutable_expert_batch_rollback_and_reader_lifetime() {
    use mini_layout::publish_rows;
    use std::rc::Rc;
    let mut rows = vec![None; 12];
    let old: Vec<_> = (0..12).map(Rc::new).collect();
    publish_rows(&mut rows, &[0, 4, 11], &old).unwrap();
    let reader = rows.clone();
    let new: Vec<_> = (12..24).map(Rc::new).collect();
    for bad in [&[0, 1, 12][..], &[1, 1, 11], &[4, 0, 1], &[]] {
        assert!(publish_rows(&mut rows, bad, &new).is_err());
        assert_eq!(rows, reader);
    }
    for n in 0..12 {
        assert!(publish_rows(&mut rows, &[0, 4, 11], &new[..n]).is_err());
        assert_eq!(rows, reader);
    }
    publish_rows(&mut rows, &[0, 3, 11], &new).unwrap();
    for j in 0..4 {
        assert!(Rc::ptr_eq(&reader[0].as_ref().unwrap()[j], &old[j]));
        assert!(Rc::ptr_eq(&rows[4].as_ref().unwrap()[j], &old[4 + j]));
        assert!(Rc::ptr_eq(&rows[11].as_ref().unwrap()[j], &new[8 + j]));
    }
    rows.fill(None);
    assert!(rows.iter().all(Option::is_none));
}
