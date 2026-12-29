//! Local Mini Base adapter for HorizonKV's unencrypted HKVR v1 radix format.
//! No device types here. The caller supplies a stable, installation-local fingerprint.
//! Storage is disposable, exclusively managed by Spindle and private to one trust domain.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, DirBuilder, File, OpenOptions},
    io::{self, Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    time::SystemTime,
};

pub(super) const PAGE: usize = 128;
pub(super) const VISITS: usize = 48;
pub(super) const WIDTHS: [usize; 4] = [1024, 1024, 2304, 2304];
pub(super) const KV: usize = VISITS * 2 * 8 * PAGE * 128 * 2;
pub(super) const HISTORY: usize = VISITS * 3 * (WIDTHS[0] + WIDTHS[1] + WIDTHS[2] + WIDTHS[3]) * 4;
const HEADER: usize = 160;
const RECORD: usize = HEADER + KV + HISTORY;
const MAX_NODES: usize = 4096;
const MAX_PROMPT: usize = 1024; // First sliding window. No compacted positions at a cut.
const TILE: usize = 32;
const SCHEMA: &[u8] = br#"{"codec":"mini-SPG1-le","conv":"f32-3x(1024,1024,2304,2304)","cut_bytes":3833856,"kv":"bf16-KV-8x128x128","kv_bytes":25165824,"visits":48}"#;
const REGISTRY: &str = "registry.json";

// Keep shape-dependent states in distinct namespaces. The small suffix
// specialization uses a single partial query tile after two pages.
fn short_tile(total: usize) -> bool {
    total > 2 * PAGE && total <= 2 * PAGE + TILE
}

pub(super) fn work_shape(total: usize, reused: usize) -> (usize, usize) {
    if short_tile(total) && reused == 2 * PAGE {
        (PAGE, 2 * PAGE)
    } else {
        (total, total)
    }
}

pub(super) fn settings_from_env() -> io::Result<Option<(PathBuf, usize)>> {
    let path = std::env::var_os("APXINF_INKLING2_MINI_PREFIX_DIR");
    let budget = std::env::var_os("APXINF_INKLING2_MINI_PREFIX_BYTES");
    settings(path.map(PathBuf::from), budget.as_deref())
}

pub(super) fn settings(
    dir: Option<PathBuf>,
    budget: Option<&std::ffi::OsStr>,
) -> io::Result<Option<(PathBuf, usize)>> {
    let Some(dir) = dir else {
        return Ok(None);
    };
    let bytes = match budget {
        None => 1 << 30,
        Some(raw) => raw
            .to_str()
            .and_then(|v| v.parse::<usize>().ok())
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "invalid Mini prefix byte limit",
                )
            })?,
    };
    validate_settings(&dir, bytes)?;
    Ok(Some((dir, bytes)))
}

fn validate_settings(dir: &Path, bytes: usize) -> io::Result<()> {
    if !dir.is_absolute() || dir.parent().is_none() || bytes < RECORD {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected absolute Mini prefix directory and space for one HKVR page",
        ));
    }
    Ok(())
}

type Key = [u8; 32];

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid Mini prefix archive")
}

fn hex(key: &Key) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(64);
    for b in key {
        write!(s, "{b:02x}").unwrap();
    }
    s
}

fn root_key(model: Key) -> Key {
    Sha256::new()
        .chain_update(b"hkv-radix-v1\0")
        .chain_update(1u32.to_le_bytes())
        .chain_update((PAGE as u32).to_le_bytes())
        .chain_update(model)
        .chain_update(Sha256::digest(SCHEMA))
        .finalize()
        .into()
}

fn child_key(parent: Key, tokens: &[u32]) -> Key {
    let mut hash = Sha256::new()
        .chain_update(b"hkv-radix-node-v1\0")
        .chain_update(parent)
        .chain_update((PAGE as u32).to_le_bytes());
    for id in tokens {
        hash.update(id.to_le_bytes());
    }
    hash.finalize().into()
}

// Fixed-width fields also verify the absence of indexes, encryption and reserved data.
fn header(depth: usize, key: Key, parent: Key, payload: &[u8]) -> [u8; HEADER] {
    let mut h = [0; HEADER];
    h[..4].copy_from_slice(b"HKVR");
    for (dst, v) in h[4..24].chunks_exact_mut(4).zip([1, PAGE, PAGE, 2, depth]) {
        dst.copy_from_slice(&(v as u32).to_le_bytes());
    }
    for (dst, v) in h[24..64]
        .chunks_exact_mut(8)
        .zip([depth * PAGE, KV, 0, HISTORY, 0])
    {
        dst.copy_from_slice(&(v as u64).to_le_bytes());
    }
    h[64..96].copy_from_slice(&key);
    h[96..128].copy_from_slice(&parent);
    h[128..].copy_from_slice(&Sha256::digest(payload));
    h
}

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    format_version: u32,
    roots: BTreeMap<String, Root>,
    nodes: BTreeMap<String, Node>,
}

#[derive(Serialize, Deserialize)]
struct Root {
    page_tokens: usize,
    model_hash: String,
    layer_schema_hash: String,
    created_at: f64,
}

#[derive(Serialize, Deserialize)]
struct Node {
    root_key: String,
    parent_key: String,
    page_tokens: usize,
    n_tokens: usize,
    depth_pages: usize,
    prefix_tokens: usize,
    disk_bytes: usize,
    has_index: bool,
    has_recurrent_snapshot: bool,
    last_access: f64,
}

fn now() -> f64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

fn private_dir(path: &Path) -> io::Result<()> {
    match DirBuilder::new().mode(0o700).create(path) {
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => (),
        r => r?,
    }
    let md = path.symlink_metadata()?;
    if !md.is_dir() || md.mode() & 0o077 != 0 {
        return Err(invalid());
    }
    Ok(())
}

fn regular(path: &Path) -> io::Result<u64> {
    let md = path.symlink_metadata()?;
    if !md.is_file() || md.mode() & 0o077 != 0 || md.nlink() != 1 {
        return Err(invalid());
    }
    Ok(md.len())
}

// Call only under the store lock. Each rename publishes one complete file.
fn replace(path: &Path, parts: &[&[u8]]) -> io::Result<()> {
    let temp = path.with_extension("staging");
    remove_file(&temp)?;
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&temp)?;
    for part in parts {
        f.write_all(part)?;
    }
    f.sync_all()?;
    fs::rename(temp, path)
}

fn remove_file(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        r => r,
    }
}

pub(super) struct Store {
    dir: PathBuf,
    identity: Key,
    capacity: usize,
}

pub(super) struct Session {
    _lock: File,
    dir: PathBuf,
    model: Key,
    index: Index,
    // Includes the root at index 0. Do not store token IDs.
    chain: Vec<Key>,
    hits: usize,
    capacity: usize,
}

impl Store {
    pub(super) fn new(dir: PathBuf, identity: Key, bytes: usize) -> io::Result<Self> {
        validate_settings(&dir, bytes)?;
        Ok(Self {
            dir: dir.join("spindle-mini-v1"),
            identity,
            capacity: (bytes / RECORD).min(MAX_NODES),
        })
    }

    pub(super) fn begin(&self, ids: &[u32]) -> io::Result<Session> {
        // No cached last-token logits. Always retain at least one real suffix row.
        let pages = ids.len().saturating_sub(1) / PAGE;
        if pages == 0 || ids.len() > MAX_PROMPT {
            return Err(invalid());
        }
        let pages = pages.min(self.capacity);
        private_dir(self.dir.parent().ok_or_else(invalid)?)?;
        private_dir(&self.dir)?;
        let path = self.dir.join("registry.lock");
        let lock = match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
        {
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                regular(&path)?;
                OpenOptions::new().read(true).write(true).open(&path)?
            }
            other => other?,
        };
        lock.try_lock().map_err(io::Error::from)?;
        private_dir(&self.dir.join("nodes"))?;
        let path = self.dir.join(REGISTRY);
        let index: Index = match regular(&path) {
            Ok(size) if size <= 8 << 20 => {
                serde_json::from_reader(io::BufReader::new(File::open(path)?))?
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Index {
                format_version: 1,
                ..Index::default()
            },
            _ => return Err(invalid()),
        };
        if index.format_version != 1 || index.nodes.len() > MAX_NODES {
            return Err(invalid());
        }
        // Share across the first partial 32-row tile following two full pages.
        // Elsewhere keep distinct prefill sizes in distinct namespaces.
        let rows = if short_tile(ids.len()) {
            2 * PAGE + TILE
        } else {
            ids.len()
        };
        let model = Sha256::new()
            .chain_update(self.identity)
            .chain_update((rows as u32).to_le_bytes())
            .finalize()
            .into();
        let mut chain = vec![root_key(model)];
        for page in ids.chunks_exact(PAGE).take(pages) {
            chain.push(child_key(*chain.last().unwrap(), page));
        }
        let mut session = Session {
            _lock: lock,
            dir: self.dir.clone(),
            model,
            index,
            chain,
            hits: 0,
            capacity: self.capacity,
        };
        session.lookup()?;
        if session.index.nodes.len() > self.capacity {
            session.trim(self.capacity)?;
            session.save()?;
        }
        Ok(session)
    }
}

impl Session {
    pub(super) fn hits(&self) -> usize {
        self.hits
    }
    pub(super) fn missing(&self) -> usize {
        self.chain.len() - 1 - self.hits
    }

    fn node_path(&self, key: &str) -> io::Result<PathBuf> {
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(invalid());
        }
        let base = self.dir.join("nodes").join(&key[..2]);
        private_dir(&base)?;
        let dir = base.join(key);
        private_dir(&dir)?;
        Ok(dir.join("node.hkvnode"))
    }

    fn save(&mut self) -> io::Result<()> {
        let live: BTreeSet<_> = self.index.nodes.values().map(|n| &n.root_key).collect();
        self.index.roots.retain(|r, _| live.contains(r));
        replace(
            &self.dir.join(REGISTRY),
            &[&serde_json::to_vec(&self.index)?],
        )
    }

    fn lookup(&mut self) -> io::Result<()> {
        let root = hex(&self.chain[0]);
        if let Some(r) = self.index.roots.get(&root) {
            if r.model_hash != hex(&self.model)
                || r.page_tokens != PAGE
                || r.layer_schema_hash != hex(&Sha256::digest(SCHEMA).into())
            {
                return Err(invalid());
            }
        } else {
            return Ok(());
        }
        for depth in 1..self.chain.len() {
            let Some(n) = self.index.nodes.get_mut(&hex(&self.chain[depth])) else {
                break;
            };
            if n.root_key != root
                || n.parent_key != hex(&self.chain[depth - 1])
                || (n.depth_pages, n.prefix_tokens, n.page_tokens, n.n_tokens)
                    != (depth, depth * PAGE, PAGE, PAGE)
                || n.disk_bytes != RECORD
                || n.has_index
                || !n.has_recurrent_snapshot
            {
                return Err(invalid());
            }
            n.last_access = now();
            self.hits = depth;
        }
        Ok(())
    }

    // Least recently used leaf first. Never strand descendants or evict our matched prefix.
    fn trim(&mut self, target: usize) -> io::Result<()> {
        let pinned: BTreeSet<_> = self.chain.iter().skip(1).take(self.hits).map(hex).collect();
        while self.index.nodes.len() > target {
            let parents: BTreeSet<_> = self.index.nodes.values().map(|n| &n.parent_key).collect();
            let leaf = self
                .index
                .nodes
                .iter()
                .filter(|(k, _)| !parents.contains(*k) && !pinned.contains(*k))
                .min_by(|a, b| a.1.last_access.total_cmp(&b.1.last_access))
                .map(|(k, _)| k.clone())
                .ok_or_else(invalid)?;
            let path = self.node_path(&leaf)?;
            remove_file(&path)?;
            remove_file(&path.with_extension("staging"))?;
            let _ = fs::remove_dir(path.parent().unwrap());
            self.index.nodes.remove(&leaf);
        }
        Ok(())
    }

    // Read + verify the entire chain before mutating any device state.
    pub(super) fn read(&mut self) -> io::Result<Vec<Vec<u8>>> {
        let mut pages = Vec::with_capacity(self.hits);
        for depth in 1..=self.hits {
            let key = self.chain[depth];
            let path = self.node_path(&hex(&key))?;
            let load = || {
                if regular(&path)? != RECORD as u64 {
                    return Err(invalid());
                }
                let mut file = File::open(&path)?;
                let mut h = [0u8; HEADER];
                let mut data = vec![0; KV + HISTORY];
                file.read_exact(&mut h)?;
                file.read_exact(&mut data)?;
                if h != header(depth, key, self.chain[depth - 1], &data) {
                    return Err(invalid());
                }
                Ok(data)
            };
            match load() {
                Ok(bytes) => pages.push(bytes),
                Err(e)
                    if !matches!(
                        e.kind(),
                        io::ErrorKind::InvalidData
                            | io::ErrorKind::NotFound
                            | io::ErrorKind::UnexpectedEof
                    ) =>
                {
                    return Err(e)
                }
                Err(e) => {
                    // Invalidate the broken branch. This request must take the full path.
                    let mut bad = BTreeSet::from([hex(&key)]);
                    loop {
                        let before = bad.len();
                        for (k, n) in &self.index.nodes {
                            if bad.contains(&n.parent_key) {
                                bad.insert(k.clone());
                            }
                        }
                        if bad.len() == before {
                            break;
                        }
                    }
                    for k in bad {
                        let file = self.node_path(&k)?;
                        remove_file(&file)?;
                        remove_file(&file.with_extension("staging"))?;
                        let _ = fs::remove_dir(file.parent().unwrap());
                        self.index.nodes.remove(&k);
                    }
                    self.save()?;
                    return Err(e);
                }
            }
        }
        if self.hits > 0 {
            self.save()?;
        }
        Ok(pages)
    }

    pub(super) fn append(&mut self, data: &[u8]) -> io::Result<()> {
        if data.len() != KV + HISTORY || self.missing() == 0 {
            return Err(invalid());
        }
        let depth = self.hits + 1;
        self.trim(self.capacity - 1)?;
        let key = self.chain[depth];
        let parent = self.chain[depth - 1];
        let path = self.node_path(&hex(&key))?;
        let root = hex(&self.chain[0]);
        self.index
            .roots
            .entry(root.clone())
            .or_insert_with(|| Root {
                page_tokens: PAGE,
                model_hash: hex(&self.model),
                layer_schema_hash: hex(&Sha256::digest(SCHEMA).into()),
                created_at: now(),
            });
        self.index.nodes.insert(
            hex(&key),
            Node {
                root_key: root,
                parent_key: hex(&parent),
                page_tokens: PAGE,
                n_tokens: PAGE,
                depth_pages: depth,
                prefix_tokens: depth * PAGE,
                disk_bytes: RECORD,
                has_index: false,
                has_recurrent_snapshot: true,
                last_access: now(),
            },
        );
        // Reserve the file in the index under the exclusive lock. An interrupted
        // write leaves a detectable missing record, never an unaccounted large file.
        self.save()?;
        replace(&path, &[&header(depth, key, parent, data), data])?;
        self.hits = depth;
        Ok(())
    }
}
