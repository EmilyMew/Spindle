//! Portable metadata and routing tests. No MLX link or tensor data needed.
#![allow(dead_code)]
#[path = "../src/metal_inkling2/header.rs"]
mod header;
#[path = "../src/metal_inkling2/mini_layout.rs"]
mod mini_layout;
use mini_layout::{compact_hint, seeds, Layout, Options, Seed};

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
        let err = Layout::plan(s.as_bytes(), 8 + s.len() + size, opts)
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
    let layout = Layout::scan(&path, Options::parse("48,16,16", "cold").unwrap()).unwrap();
    let i = layout.info;
    assert_eq!(i.skipped_vision_bytes, 636_512_256);
    assert_eq!(i.fixed_text_bytes, 3_218_914_464);
    assert_eq!(i.expert_bytes, 15_670_444_032);
    assert_eq!(i.slot_bytes, 3_678_732_288);
    assert_eq!(layout.planes.len(), 24);
}
