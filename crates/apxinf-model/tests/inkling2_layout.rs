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
