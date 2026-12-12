//! Content-addressed, append-only store that is safe on shared cluster
//! filesystems (NFS, Lustre, GPFS) without relying on file locking.
//!
//! ```text
//! .rbom/
//!   RBOM_STORE                 marker + format version
//!   objects/ab/cdef...         loose component, raw-deflate canonical JSON
//!   runs/<run_id>.json         loose run record (start of job)
//!   runs/<run_id>.out.json     loose outcome (end of job, `rbom run` only)
//!   packs/pack-*.pack          everything above, merged into one deflate stream
//!   packs/pack-*.idx           object hashes inside the pack (cheap existence check)
//!   cache/                     probe cache (e.g. compiler info keyed by binary identity)
//!   tmp/                       staging for atomic renames
//! ```
//!
//! Concurrency model: every write goes to `tmp/` and is published with an
//! atomic `rename`. Objects are named by their hash, so two jobs writing the
//! same object race harmlessly. Runs have globally unique ids. `pack` merges
//! loose files into a single compressed pack to save space and inodes; it only
//! deletes loose files after the new pack is in place, and readers de-duplicate
//! by hash / run id, so a concurrent writer can never lose data.

use crate::model::{Component, Outcome, RunRecord};
use crate::util;
use anyhow::{bail, Context, Result};
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

const MARKER: &str = "RBOM_STORE";
const FORMAT: &str = "rbom-store 1\n";
const LOCK_STALE: Duration = Duration::from_secs(15 * 60);

pub struct Store {
    root: PathBuf,
    packed_ids: OnceLock<HashSet<String>>,
    packed: OnceLock<PackData>,
}

#[derive(Default)]
struct PackData {
    objects: HashMap<String, Component>,
    runs: Vec<RunRecord>,
    outcomes: Vec<Outcome>,
}

#[derive(Serialize, Deserialize, Default)]
struct PackLine {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rbom_pack: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    o: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    c: Option<Component>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    r: Option<RunRecord>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    x: Option<Outcome>,
}

pub struct Run {
    pub record: RunRecord,
    pub outcome: Option<Outcome>,
}

#[derive(Debug, Default)]
pub struct Stats {
    pub runs: usize,
    pub outcomes: usize,
    pub objects: usize,
    pub objects_by_kind: BTreeMap<String, usize>,
    pub loose_files: usize,
    pub packs: usize,
    pub disk_bytes: u64,
    /// Size the same history would take if every run stored its full environment.
    pub logical_bytes: u64,
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

impl Store {
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn init(root: &Path) -> Result<Store> {
        for d in ["objects", "runs", "packs", "cache", "tmp"] {
            fs::create_dir_all(root.join(d)).with_context(|| format!("creating {}", root.join(d).display()))?;
        }
        let marker = root.join(MARKER);
        if !marker.exists() {
            fs::write(&marker, FORMAT)?;
        }
        Store::open(root)
    }

    pub fn open(root: &Path) -> Result<Store> {
        let marker = root.join(MARKER);
        let fmt = fs::read_to_string(&marker)
            .with_context(|| format!("{} is not an rbom store (missing {MARKER})", root.display()))?;
        if !fmt.starts_with("rbom-store 1") {
            bail!("unsupported store format in {}: {}", root.display(), fmt.trim());
        }
        Ok(Store { root: root.to_path_buf(), packed_ids: OnceLock::new(), packed: OnceLock::new() })
    }

    /// Store resolution: explicit path > $RBOM_STORE > nearest `.rbom` above
    /// the cwd > nearest `.rbom` above $SLURM_SUBMIT_DIR > `./.rbom`.
    pub fn locate(explicit: Option<&Path>) -> PathBuf {
        if let Some(p) = explicit {
            return p.to_path_buf();
        }
        if let Some(p) = std::env::var_os("RBOM_STORE") {
            return PathBuf::from(p);
        }
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let submit = std::env::var_os("SLURM_SUBMIT_DIR").map(PathBuf::from);
        for start in std::iter::once(cwd.clone()).chain(submit) {
            for dir in start.ancestors() {
                let cand = dir.join(".rbom");
                if cand.join(MARKER).is_file() {
                    return cand;
                }
            }
        }
        cwd.join(".rbom")
    }

    // ------------------------------------------------------------ writing

    fn tmp_file(&self) -> PathBuf {
        let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).unwrap_or_default().as_nanos();
        self.root.join("tmp").join(format!("{}-{}-{nanos}-{n}", util::hostname(), std::process::id()))
    }

    /// Publish `bytes` at `dest` atomically. Returns false if it already existed.
    fn write_atomic(&self, dest: &Path, bytes: &[u8]) -> Result<bool> {
        if dest.exists() {
            return Ok(false);
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = self.tmp_file();
        fs::write(&tmp, bytes).with_context(|| format!("writing {}", tmp.display()))?;
        match fs::rename(&tmp, dest) {
            Ok(()) => Ok(true),
            Err(_) if dest.exists() => {
                let _ = fs::remove_file(&tmp);
                Ok(false)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(e).with_context(|| format!("publishing {}", dest.display()))
            }
        }
    }

    fn object_path(&self, hash: &str) -> PathBuf {
        self.root.join("objects").join(&hash[..2]).join(&hash[2..])
    }

    fn packed_ids(&self) -> &HashSet<String> {
        self.packed_ids.get_or_init(|| {
            let mut ids = HashSet::new();
            for idx in self.list("packs", ".idx") {
                if let Ok(s) = fs::read_to_string(&idx) {
                    ids.extend(s.lines().map(str::to_string));
                }
            }
            ids
        })
    }

    /// Store a component (no-op if an identical one exists). Returns its hash.
    pub fn put(&self, c: &Component) -> Result<String> {
        let bytes = c.canonical_bytes();
        let hash = util::sha256_hex(&bytes);
        let path = self.object_path(&hash);
        if path.exists() || self.packed_ids().contains(&hash) {
            return Ok(hash);
        }
        self.write_atomic(&path, &deflate(&bytes, Compression::default())?)?;
        Ok(hash)
    }

    pub fn write_run(&self, r: &RunRecord) -> Result<()> {
        let p = self.root.join("runs").join(format!("{}.json", r.run_id));
        if !self.write_atomic(&p, &serde_json::to_vec(r)?)? {
            bail!("run {} already exists", r.run_id);
        }
        Ok(())
    }

    pub fn write_outcome(&self, o: &Outcome) -> Result<()> {
        let p = self.root.join("runs").join(format!("{}.out.json", o.run_id));
        self.write_atomic(&p, &serde_json::to_vec(o)?)?;
        Ok(())
    }

    // ------------------------------------------------------------ reading

    fn list(&self, sub: &str, suffix: &str) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = fs::read_dir(self.root.join(sub))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.to_string_lossy().ends_with(suffix))
            .collect();
        v.sort();
        v
    }

    fn loose_objects(&self) -> Vec<PathBuf> {
        let mut v = Vec::new();
        for d in fs::read_dir(self.root.join("objects")).into_iter().flatten().flatten() {
            v.extend(fs::read_dir(d.path()).into_iter().flatten().flatten().map(|e| e.path()));
        }
        v
    }

    fn packed(&self) -> &PackData {
        self.packed.get_or_init(|| {
            let mut pd = PackData::default();
            for p in self.list("packs", ".pack") {
                match read_pack(&p) {
                    Ok((objs, runs, outs)) => {
                        pd.objects.extend(objs);
                        pd.runs.extend(runs);
                        pd.outcomes.extend(outs);
                    }
                    Err(e) => eprintln!("rbom: warning: skipping unreadable pack {}: {e:#}", p.display()),
                }
            }
            pd
        })
    }

    pub fn get(&self, hash: &str) -> Result<Component> {
        if hash.len() < 3 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("invalid object hash {hash:?}");
        }
        let path = self.object_path(hash);
        let c = if path.exists() {
            let raw = fs::read(&path)?;
            let mut s = Vec::new();
            DeflateDecoder::new(&raw[..]).read_to_end(&mut s)?;
            serde_json::from_slice::<Component>(&s)?
        } else if let Some(c) = self.packed().objects.get(hash) {
            c.clone()
        } else {
            bail!("object {hash} not found in store");
        };
        if c.hash() != hash {
            bail!("object {hash} is corrupt (content hash mismatch)");
        }
        Ok(c)
    }

    /// All runs (loose and packed), de-duplicated, oldest first.
    pub fn runs(&self) -> Result<Vec<Run>> {
        let mut records: BTreeMap<String, RunRecord> = BTreeMap::new();
        let mut outcomes: HashMap<String, Outcome> = HashMap::new();
        let pd = self.packed();
        for r in &pd.runs {
            records.insert(r.run_id.clone(), r.clone());
        }
        for o in &pd.outcomes {
            outcomes.insert(o.run_id.clone(), o.clone());
        }
        for p in self.list("runs", ".json") {
            let Ok(bytes) = fs::read(&p) else { continue }; // packed concurrently
            if p.to_string_lossy().ends_with(".out.json") {
                let o: Outcome = serde_json::from_slice(&bytes).with_context(|| p.display().to_string())?;
                outcomes.insert(o.run_id.clone(), o);
            } else {
                let r: RunRecord = serde_json::from_slice(&bytes).with_context(|| p.display().to_string())?;
                records.insert(r.run_id.clone(), r);
            }
        }
        let mut runs: Vec<Run> = records
            .into_values()
            .map(|record| {
                let outcome = outcomes.remove(&record.run_id);
                Run { record, outcome }
            })
            .collect();
        // Run ids only carry whole seconds; many jobs start within one second.
        runs.sort_by(|a, b| {
            a.record.started_at.cmp(&b.record.started_at).then_with(|| a.record.run_id.cmp(&b.record.run_id))
        });
        Ok(runs)
    }

    /// Resolve `latest`, `latest~N`, a full run id or a unique prefix of one.
    pub fn resolve(&self, spec: &str) -> Result<Run> {
        let mut runs = self.runs()?;
        if runs.is_empty() {
            bail!("store {} has no runs yet", self.root.display());
        }
        if let Some(rest) = spec.strip_prefix("latest") {
            let back: usize = rest.strip_prefix('~').map(str::parse).transpose()?.unwrap_or(0);
            let i = runs.len().checked_sub(back + 1).context("not that many runs")?;
            return Ok(runs.swap_remove(i));
        }
        let hits: Vec<usize> = (0..runs.len()).filter(|&i| runs[i].record.run_id.starts_with(spec)).collect();
        match hits.as_slice() {
            [i] => Ok(runs.swap_remove(*i)),
            [] => bail!("no run matches {spec:?}"),
            _ => bail!("{spec:?} is ambiguous ({} runs match)", hits.len()),
        }
    }

    pub fn loose_run_count(&self) -> usize {
        fs::read_dir(self.root.join("runs")).map(|d| d.count()).unwrap_or(0)
    }

    // ------------------------------------------------------------ cache

    fn cache_path(&self, key: &str) -> PathBuf {
        self.root.join("cache").join(&util::sha256_hex(key.as_bytes())[..40])
    }

    pub fn cache_get(&self, key: &str) -> Option<Vec<u8>> {
        fs::read(self.cache_path(key)).ok()
    }

    pub fn cache_put(&self, key: &str, bytes: &[u8]) {
        let _ = self.write_atomic(&self.cache_path(key), bytes);
    }

    // ------------------------------------------------------------ packing

    /// Merge all loose files and existing packs into a single new pack.
    /// Returns `Ok(None)` if another process holds the pack lock.
    pub fn pack(&self) -> Result<Option<(usize, usize, u64)>> {
        let lock = self.root.join("packs").join(".lock");
        if !take_lock(&lock)? {
            return Ok(None);
        }
        let result = self.pack_locked();
        let _ = fs::remove_file(&lock);
        result.map(Some)
    }

    fn pack_locked(&self) -> Result<(usize, usize, u64)> {
        let old_packs = self.list("packs", ".pack");
        let loose_objs = self.loose_objects();
        let loose_runs = self.list("runs", ".json");

        let mut objects: BTreeMap<String, Component> = BTreeMap::new();
        for p in &old_packs {
            let (objs, _, _) = read_pack(p)?;
            objects.extend(objs);
        }
        for p in &loose_objs {
            let name = format!(
                "{}{}",
                p.parent().and_then(|d| d.file_name()).unwrap_or_default().to_string_lossy(),
                p.file_name().unwrap_or_default().to_string_lossy()
            );
            objects.insert(name.clone(), self.get(&name)?);
        }
        let runs = self.runs()?;

        let mut body = Vec::new();
        let mut push = |line: &PackLine| -> Result<()> {
            serde_json::to_writer(&mut body, line)?;
            body.push(b'\n');
            Ok(())
        };
        push(&PackLine { rbom_pack: Some(1), ..Default::default() })?;
        for (h, c) in &objects {
            push(&PackLine { o: Some(h.clone()), c: Some(c.clone()), ..Default::default() })?;
        }
        for run in &runs {
            push(&PackLine { r: Some(run.record.clone()), ..Default::default() })?;
            if let Some(o) = &run.outcome {
                push(&PackLine { x: Some(o.clone()), ..Default::default() })?;
            }
        }
        let packed = deflate(&body, Compression::best())?;
        let name = format!("pack-{}", &util::sha256_hex(&packed)[..16]);
        let pack_path = self.root.join("packs").join(format!("{name}.pack"));
        let idx_path = self.root.join("packs").join(format!("{name}.idx"));
        // Order matters: the pack must exist before its index advertises objects.
        self.write_atomic(&pack_path, &packed)?;
        let idx: String = objects.keys().map(|h| format!("{h}\n")).collect();
        self.write_atomic(&idx_path, idx.as_bytes())?;

        for old in old_packs.iter().filter(|p| **p != pack_path) {
            let _ = fs::remove_file(old.with_extension("idx"));
            let _ = fs::remove_file(old);
        }
        for p in loose_objs.iter().chain(&loose_runs) {
            let _ = fs::remove_file(p);
        }
        for d in fs::read_dir(self.root.join("objects")).into_iter().flatten().flatten() {
            let _ = fs::remove_dir(d.path()); // only succeeds when empty
        }
        Ok((objects.len(), runs.len(), packed.len() as u64))
    }

    pub fn stats(&self) -> Result<Stats> {
        let mut s = Stats::default();
        let runs = self.runs()?;
        s.runs = runs.len();
        s.outcomes = runs.iter().filter(|r| r.outcome.is_some()).count();
        let mut sizes: HashMap<String, u64> = HashMap::new();
        for run in &runs {
            s.logical_bytes += serde_json::to_vec(&run.record)?.len() as u64;
            let outcome_refs = run.outcome.iter().flat_map(|o| o.components.values());
            for h in run.record.components.values().chain(outcome_refs) {
                if !sizes.contains_key(h) {
                    let c = self.get(h)?;
                    *s.objects_by_kind.entry(c.kind.clone()).or_default() += 1;
                    sizes.insert(h.clone(), c.canonical_bytes().len() as u64);
                }
                s.logical_bytes += sizes[h];
            }
        }
        s.objects = sizes.len();
        let loose = self.loose_objects().len() + self.list("runs", ".json").len();
        s.loose_files = loose;
        s.packs = self.list("packs", ".pack").len();
        s.disk_bytes = dir_size(&self.root);
        Ok(s)
    }
}

fn deflate(bytes: &[u8], level: Compression) -> Result<Vec<u8>> {
    let mut e = DeflateEncoder::new(Vec::with_capacity(bytes.len() / 3), level);
    e.write_all(bytes)?;
    Ok(e.finish()?)
}

type PackContents = (Vec<(String, Component)>, Vec<RunRecord>, Vec<Outcome>);

fn read_pack(path: &Path) -> Result<PackContents> {
    let f = fs::File::open(path)?;
    let reader = BufReader::new(DeflateDecoder::new(BufReader::new(f)));
    let (mut objs, mut runs, mut outs) = (Vec::new(), Vec::new(), Vec::new());
    for line in reader.lines() {
        let line = line?;
        if line.is_empty() {
            continue;
        }
        let pl: PackLine = serde_json::from_str(&line)?;
        if let (Some(h), Some(c)) = (pl.o, pl.c) {
            objs.push((h, c));
        } else if let Some(r) = pl.r {
            runs.push(r);
        } else if let Some(x) = pl.x {
            outs.push(x);
        }
    }
    Ok((objs, runs, outs))
}

/// O_EXCL lock file; a lock older than LOCK_STALE is assumed abandoned
/// (e.g. the packing job was killed) and is broken.
fn take_lock(lock: &Path) -> Result<bool> {
    for _ in 0..2 {
        match fs::OpenOptions::new().write(true).create_new(true).open(lock) {
            Ok(mut f) => {
                let _ = writeln!(f, "{} {}", util::hostname(), std::process::id());
                return Ok(true);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let age = fs::metadata(lock).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
                if age.is_some_and(|a| a > LOCK_STALE) {
                    let _ = fs::remove_file(lock);
                    continue;
                }
                return Ok(false);
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(false)
}

fn dir_size(p: &Path) -> u64 {
    let mut total = 0;
    for e in fs::read_dir(p).into_iter().flatten().flatten() {
        match e.metadata() {
            Ok(m) if m.is_dir() => total += dir_size(&e.path()),
            Ok(m) => total += m.len(),
            Err(_) => {}
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    pub(crate) fn temp_store(tag: &str) -> Store {
        let dir = std::env::temp_dir().join(format!("rbom-test-{tag}-{}", util::new_run_id("t")));
        Store::init(&dir).unwrap()
    }

    fn run(id: &str, comps: &[(&str, &str)]) -> RunRecord {
        RunRecord {
            schema: 1,
            run_id: id.into(),
            components: comps.iter().map(|(k, h)| (k.to_string(), h.to_string())).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn dedup_pack_and_read_back() {
        let s = temp_store("pack");
        let c1 = Component { kind: "os".into(), data: json!({"kernel": "6.1"}) };
        let c2 = Component { kind: "machine".into(), data: json!({"cpu": "x"}) };
        let h1 = s.put(&c1).unwrap();
        assert_eq!(s.put(&c1).unwrap(), h1, "same content, same hash");
        let h2 = s.put(&c2).unwrap();
        for i in 0..50 {
            s.write_run(&run(&format!("r{i:03}"), &[("os", &h1), ("machine", &h2)])).unwrap();
        }
        s.write_outcome(&Outcome { run_id: "r007".into(), exit_code: Some(0), ..Default::default() }).unwrap();
        assert_eq!(s.loose_objects().len(), 2, "50 runs share 2 objects");

        let (objs, runs, _) = s.pack().unwrap().unwrap();
        assert_eq!((objs, runs), (2, 50));
        let s = Store::open(s.root()).unwrap(); // fresh caches
        assert!(s.loose_objects().is_empty());
        assert_eq!(s.get(&h1).unwrap(), c1);
        let all = s.runs().unwrap();
        assert_eq!(all.len(), 50);
        assert_eq!(all[7].outcome.as_ref().unwrap().exit_code, Some(0));
        // writes after packing do not duplicate packed objects
        assert_eq!(s.put(&c1).unwrap(), h1);
        assert!(s.loose_objects().is_empty());
        // re-pack merges with the existing pack
        s.write_run(&run("r999", &[("os", &h1)])).unwrap();
        s.pack().unwrap().unwrap();
        let s = Store::open(s.root()).unwrap();
        assert_eq!(s.runs().unwrap().len(), 51);
        assert_eq!(s.list("packs", ".pack").len(), 1);
        assert_eq!(s.resolve("latest").unwrap().record.run_id, "r999");
        assert_eq!(s.resolve("latest~1").unwrap().record.run_id, "r049");
        let _ = fs::remove_dir_all(s.root());
    }

    #[test]
    fn corrupt_object_is_detected() {
        let s = temp_store("corrupt");
        let h = s.put(&Component { kind: "k".into(), data: json!(1) }).unwrap();
        let other = deflate(br#"{"kind":"k","data":2}"#, Compression::default()).unwrap();
        fs::write(s.object_path(&h), other).unwrap();
        assert!(s.get(&h).is_err());
        let _ = fs::remove_dir_all(s.root());
    }

    #[test]
    fn latest_follows_start_time_within_one_second() {
        // Same whole second in the id, random suffix sorts the "wrong" way.
        let s = temp_store("order");
        let mut first = run("20261211T101112Z-ffff", &[]);
        first.started_at = "2026-12-11T10:11:12.100000Z".into();
        let mut second = run("20261211T101112Z-0000", &[]);
        second.started_at = "2026-12-11T10:11:12.900000Z".into();
        s.write_run(&first).unwrap();
        s.write_run(&second).unwrap();
        assert_eq!(s.resolve("latest").unwrap().record.run_id, "20261211T101112Z-0000");
        assert_eq!(s.resolve("latest~1").unwrap().record.run_id, "20261211T101112Z-ffff");
        let _ = fs::remove_dir_all(s.root());
    }
}
