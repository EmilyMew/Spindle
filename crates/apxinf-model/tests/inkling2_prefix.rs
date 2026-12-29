//! Host-only HKVR checks. No checkpoint, tokenizer or Metal device needed.
#![cfg(unix)]
#[allow(dead_code)]
#[path = "../src/metal_inkling2/mini_archive.rs"]
mod mini_archive;
use mini_archive::{Store, HISTORY, KV, PAGE};
use std::{
    fs,
    io::{Seek, SeekFrom, Write},
    os::unix::fs::{symlink, PermissionsExt},
    path::{Path, PathBuf},
};

const SIZE: usize = 28_999_840;
const ROOT: &str = "4942bd05e6cc9bdd921fab88eed44fbf20854d8a15d7a7a396a381fb6a9480fa";
const FIRST: &str = "efedc80987fa00fc6dc47de872629142b2a0ac64dc6c44d8b46e086b38246e93";
const SECOND: &str = "5d0a5fd7e096d90279b1f2a59102c3912d228ee61907d4c8092ca9c020b84005";
fn setup(cap: usize) -> (tempfile::TempDir, Store) {
    let d = tempfile::tempdir().unwrap();
    let s = Store::new(d.path().join("archive"), [0; 32], cap * SIZE).unwrap();
    (d, s)
}
fn node(d: &Path, k: &str) -> PathBuf {
    d.join("archive/spindle-mini-v1/nodes")
        .join(&k[..2])
        .join(k)
        .join("node.hkvnode")
}
fn ids(n: u32) -> Vec<u32> {
    (0..n).collect()
}

#[test]
fn keep_real_suffix_and_bypass_long_or_short_prompts() {
    let (_d, s) = setup(8);
    for n in [0, 1, 127, 128, 1025, 2048] {
        assert!(s.begin(&ids(n)).is_err());
    }
    for (n, pages) in [(129, 1), (256, 1), (257, 2), (384, 2), (385, 3), (1024, 7)] {
        let session = s.begin(&ids(n)).unwrap();
        assert_eq!(session.hits(), 0);
        assert_eq!(session.missing(), pages);
    }
    assert!(Store::new("relative".into(), [0; 32], SIZE).is_err());
    assert!(Store::new(_d.path().to_owned(), [0; 32], SIZE - 1).is_err());
}

#[test]
fn no_concurrent_writer_and_no_world_readable_cache() {
    let (d, s) = setup(2);
    let handle = s.begin(&ids(257)).unwrap();
    assert!(s.begin(&ids(257)).is_err());
    drop(handle);
    assert!(s.begin(&ids(257)).is_ok());
    fs::set_permissions(d.path().join("archive"), fs::Permissions::from_mode(0o755)).unwrap();
    assert!(s.begin(&ids(257)).is_err());
}

#[test]
fn reject_symlinks_and_foreign_registries() {
    let (d, s) = setup(2);
    let a = d.path().join("archive");
    symlink(d.path(), &a).unwrap();
    assert!(s.begin(&ids(257)).is_err());
    fs::remove_file(&a).unwrap();
    drop(s.begin(&ids(257)).unwrap());
    let dir = a.join("spindle-mini-v1");
    let registry = dir.join("registry.json");
    fs::write(
        &registry,
        br#"{"format_version":1,"encryption":{},"nodes":{},"roots":{}}"#,
    )
    .unwrap();
    fs::set_permissions(&registry, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(s.begin(&ids(257)).is_err());
    fs::remove_file(&registry).unwrap();
    symlink(d.path(), &registry).unwrap();
    assert!(s.begin(&ids(257)).is_err());
}

#[test]
fn hkv_v1_vectors_branch_and_reopen() {
    // Reference HKV v1 root and page keys for identity [0; 32] and sequential u32 IDs.
    assert_eq!((PAGE, KV, HISTORY), (128, 25_165_824, 3_833_856));
    let (d, s) = setup(3);
    let a = ids(257);
    let mut b = ids(265);
    b[128] = 7;
    let mut data = vec![0; KV + HISTORY];
    data[KV] = 17;
    let mut write = s.begin(&a).unwrap();
    assert!(write.append(&data[..KV]).is_err());
    write.append(&data).unwrap();
    data[0] = 55;
    write.append(&data).unwrap();
    assert!(write.append(&data).is_err());
    drop(write);
    let first = fs::read(node(d.path(), FIRST)).unwrap();
    assert_eq!(first.len(), SIZE);
    assert_eq!(&first[..4], b"HKVR");
    assert_eq!(
        &first[4..24],
        &[1, 0, 0, 0, 128, 0, 0, 0, 128, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0]
    );
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    assert_eq!(hex(&first[64..96]), FIRST);
    assert_eq!(hex(&first[96..128]), ROOT);
    assert_eq!(first[160 + KV], 17);
    drop(first);
    assert!(node(d.path(), SECOND).is_file());
    let mut fork = s.begin(&b).unwrap();
    assert_eq!((fork.hits(), fork.missing()), (1, 1));
    assert_eq!(fork.read().unwrap()[0][0], 0);
    data[0] = 66;
    fork.append(&data).unwrap();
    drop(fork);
    let fresh = Store::new(d.path().join("archive"), [0; 32], 3 * SIZE).unwrap();
    for (tokens, v) in [(&a, 55), (&b, 66)] {
        let mut h = fresh.begin(tokens).unwrap();
        assert_eq!((h.hits(), h.missing()), (2, 0));
        let p = h.read().unwrap();
        assert_eq!((p[0][0], p[1][0], p[1][KV]), (0, v, 17));
    }
    let other = Store::new(d.path().join("archive"), [1; 32], 3 * SIZE).unwrap();
    assert_eq!(other.begin(&a).unwrap().hits(), 0);
    assert_eq!(fresh.begin(&ids(289)).unwrap().hits(), 0);
    // A broken leaf must not invalidate its parent or its sibling.
    fs::remove_file(node(d.path(), SECOND)).unwrap();
    assert!(fresh.begin(&a).unwrap().read().is_err());
    assert_eq!(fresh.begin(&a).unwrap().hits(), 1);
    assert_eq!(fresh.begin(&b).unwrap().hits(), 2);
}

#[test]
fn trim_leaf_and_detect_bad_or_interrupted_records() {
    let (d, s) = setup(2);
    let a = ids(257);
    let mut b = a.clone();
    b[240] = 77;
    let data = vec![9; KV + HISTORY];
    let mut write = s.begin(&a).unwrap();
    write.append(&data).unwrap();
    write.append(&data).unwrap();
    drop(write);
    let mut fork = s.begin(&b).unwrap();
    assert_eq!(fork.hits(), 1);
    fork.append(&data).unwrap();
    drop(fork);
    assert!(node(d.path(), FIRST).is_file());
    assert!(!node(d.path(), SECOND).exists());
    assert_eq!(s.begin(&a).unwrap().hits(), 1);
    assert_eq!(s.begin(&b).unwrap().hits(), 2);
    let path = node(d.path(), FIRST);
    // Parent key, record length and recurrent payload all matter.
    for pos in [96, 160 + KV, 0] {
        let mut file = fs::File::options().write(true).open(&path).unwrap();
        if pos > 0 {
            file.seek(SeekFrom::Start(pos as u64)).unwrap();
            file.write_all(&[0xff]).unwrap();
        } else {
            file.set_len(50).unwrap();
        }
        drop(file);
        assert!(s.begin(&b).unwrap().read().is_err());
        let mut fresh = s.begin(&b).unwrap();
        assert_eq!(fresh.hits(), 0);
        fresh.append(&data).unwrap();
    }
    fs::remove_file(path).unwrap();
    assert!(s.begin(&a).unwrap().read().is_err());
    assert_eq!(s.begin(&b).unwrap().hits(), 0);
}

#[test]
fn opt_in_budget_and_tail_plan() {
    use mini_archive::{settings, work_shape};
    use std::ffi::OsStr;
    let dir = Some(PathBuf::from("/private/cache"));
    assert!(settings(None, Some(OsStr::new("ignored")))
        .unwrap()
        .is_none());
    assert_eq!(settings(dir.clone(), None).unwrap().unwrap().1, 1 << 30);
    for bad in ["", "abcd", "128", "-1", "28999839"] {
        assert!(settings(dir.clone(), Some(OsStr::new(bad))).is_err());
    }
    assert_eq!(
        settings(dir, Some(OsStr::new("28999840")))
            .unwrap()
            .unwrap()
            .1,
        SIZE
    );
    for n in 129..=1024 {
        for r in (0..n).step_by(PAGE) {
            let (work, proj) = work_shape(n, r);
            assert!(proj >= work && work >= n - r);
            if r == 0 {
                assert_eq!((work, proj), (n, n));
            } else {
                assert!(work > n - r);
            }
        }
    }
    for n in [257, 265, 288] {
        assert_eq!(work_shape(n, 256), (128, 256));
    }
    assert_eq!(work_shape(289, 256), (289, 289));
}
