//! Binaries and shared libraries.
//!
//! `ldd` only sees link-time dependencies; BLAS, CUDA and most of the Python
//! scientific stack are loaded later with `dlopen`. `rbom run` therefore
//! samples `/proc/<pid>/maps` of the job's whole process tree a few times
//! (back-off schedule, so it costs ~nothing on long jobs) and records what was
//! *actually mapped*. Each library is identified by its ELF GNU build-id,
//! read from the note segment in a few KiB, instead of hashing large files.

use crate::store::Store;
use crate::util::{file_identity, hex, sha256_file, tilde, which};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

fn read_at(f: &mut File, off: u64, len: usize) -> Option<Vec<u8>> {
    f.seek(SeekFrom::Start(off)).ok()?;
    let mut b = vec![0u8; len];
    f.read_exact(&mut b).ok()?;
    Some(b)
}

fn le(b: &[u8], o: usize, n: usize) -> u64 {
    b[o..o + n].iter().rev().fold(0u64, |acc, &x| (acc << 8) | u64::from(x))
}

/// GNU build-id of an ELF file (little-endian, 32 or 64 bit), if present.
pub fn elf_build_id(path: &Path) -> Option<String> {
    let mut f = File::open(path).ok()?;
    let h = read_at(&mut f, 0, 64)?;
    if &h[..4] != b"\x7fELF" || h[5] != 1 {
        return None;
    }
    let is64 = match h[4] {
        2 => true,
        1 => false,
        _ => return None,
    };
    let (phoff, phentsize, phnum) = if is64 {
        (le(&h, 0x20, 8), le(&h, 0x36, 2), le(&h, 0x38, 2))
    } else {
        (le(&h, 0x1c, 4), le(&h, 0x2a, 2), le(&h, 0x2c, 2))
    };
    let (phentsize, phnum) = (phentsize as usize, phnum as usize);
    if phnum == 0 || phnum > 512 || phentsize < if is64 { 56 } else { 32 } {
        return None;
    }
    let ph = read_at(&mut f, phoff, phentsize * phnum)?;
    for i in 0..phnum {
        let p = &ph[i * phentsize..];
        if le(p, 0, 4) != 4 {
            continue; // PT_NOTE only
        }
        let (off, size, align) =
            if is64 { (le(p, 8, 8), le(p, 32, 8), le(p, 48, 8)) } else { (le(p, 4, 4), le(p, 16, 4), le(p, 28, 4)) };
        if size == 0 || size > 1 << 16 {
            continue;
        }
        let notes = read_at(&mut f, off, size as usize)?;
        let a = if align == 8 { 8 } else { 4 };
        let pad = |n: usize| n.div_ceil(a) * a;
        let mut o = 0;
        while o + 12 <= notes.len() {
            let (namesz, descsz, ntype) =
                (le(&notes, o, 4) as usize, le(&notes, o + 4, 4) as usize, le(&notes, o + 8, 4));
            let name_at = o + 12;
            let desc_at = name_at + pad(namesz);
            if desc_at + descsz > notes.len() {
                break;
            }
            if ntype == 3 && &notes[name_at..name_at + namesz] == b"GNU\0" {
                return Some(hex(&notes[desc_at..desc_at + descsz]));
            }
            o = desc_at + pad(descsz);
        }
    }
    None
}

/// Cheap, stable identity: build-id when available, else file size.
fn identity(path: &Path) -> String {
    match elf_build_id(path) {
        Some(id) => format!("build-id:{id}"),
        None => format!("size:{}", std::fs::metadata(path).map(|m| m.len()).unwrap_or(0)),
    }
}

/// The executable being run (`rbom run -- <prog> ...`): full SHA-256, cached
/// per (path, size, mtime) so a 20 MB interpreter is hashed once, not per job.
pub fn program(cmd0: &str, store: Option<&Store>) -> Option<Value> {
    let path = which(cmd0)?;
    let key = file_identity(&path).map(|id| format!("program/v1/{id}"));
    let cached =
        key.as_ref().zip(store).and_then(|(k, s)| s.cache_get(k)).and_then(|b| serde_json::from_slice(&b).ok());
    let mut v: Value = cached.unwrap_or_else(|| {
        let mut m = Map::new();
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        m.insert("size".into(), size.into());
        if size < (1 << 30) {
            if let Ok(h) = sha256_file(&path) {
                m.insert("sha256".into(), h.into());
            }
        }
        if let Some(b) = elf_build_id(&path) {
            m.insert("build_id".into(), b.into());
        }
        let v = Value::Object(m);
        if let (Some(k), Some(s)) = (&key, store) {
            s.cache_put(k, &serde_json::to_vec(&v).unwrap_or_default());
        }
        v
    });
    if let Value::Object(m) = &mut v {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        m.insert("name".into(), name.into());
        m.insert("path".into(), tilde(&path.display().to_string()).into());
    }
    Some(v)
}

/// Accumulates executables and shared libraries mapped by a process tree.
#[derive(Default)]
pub struct Sampler {
    libs: std::collections::BTreeSet<String>,
    exes: std::collections::BTreeSet<String>,
}

impl Sampler {
    #[cfg(target_os = "linux")]
    pub fn sample(&mut self, root: u32) {
        let mut stack = vec![root];
        let mut visited = 0;
        while let Some(pid) = stack.pop() {
            visited += 1;
            if visited > 512 {
                break;
            }
            if let Ok(exe) = std::fs::read_link(format!("/proc/{pid}/exe")) {
                self.exes.insert(exe.to_string_lossy().trim_end_matches(" (deleted)").to_string());
            }
            if let Ok(maps) = std::fs::read_to_string(format!("/proc/{pid}/maps")) {
                for line in maps.lines() {
                    if let Some(i) = line.find(" /") {
                        let p = line[i + 1..].trim_end_matches(" (deleted)");
                        if p.rsplit('/').next().is_some_and(|n| n.contains(".so")) {
                            self.libs.insert(p.to_string());
                        }
                    }
                }
            }
            for t in std::fs::read_dir(format!("/proc/{pid}/task")).into_iter().flatten().flatten() {
                if let Ok(c) = std::fs::read_to_string(t.path().join("children")) {
                    stack.extend(c.split_whitespace().filter_map(|s| s.parse::<u32>().ok()));
                }
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn sample(&mut self, _root: u32) {}

    pub fn is_empty(&self) -> bool {
        self.libs.is_empty() && self.exes.is_empty()
    }

    /// Keyed by file name so that the same library at different install
    /// paths compares equal; locations are kept separately (informational).
    pub fn component(&self) -> Value {
        let mut libraries: BTreeMap<String, String> = BTreeMap::new();
        let mut locations: BTreeMap<String, String> = BTreeMap::new();
        for p in &self.libs {
            let name = p.rsplit('/').next().unwrap_or(p).to_string();
            let mut key = name.clone();
            let mut n = 2;
            while libraries.contains_key(&key) {
                key = format!("{name}#{n}");
                n += 1;
            }
            libraries.insert(key.clone(), identity(Path::new(p)));
            locations.insert(key, tilde(p));
        }
        let executables: BTreeMap<String, String> =
            self.exes.iter().map(|p| (p.rsplit('/').next().unwrap_or(p).to_string(), identity(Path::new(p)))).collect();
        json!({ "libraries": libraries, "locations": locations, "executables": executables })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal ELF64 with one PT_NOTE holding a GNU build-id.
    fn fake_elf(build_id: &[u8]) -> Vec<u8> {
        let mut f = vec![0u8; 64 + 56];
        f[..4].copy_from_slice(b"\x7fELF");
        f[4] = 2; // 64-bit
        f[5] = 1; // little endian
        f[0x20..0x28].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        f[0x36..0x38].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        f[0x38..0x3a].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
        let mut note = Vec::new();
        note.extend_from_slice(&4u32.to_le_bytes());
        note.extend_from_slice(&(build_id.len() as u32).to_le_bytes());
        note.extend_from_slice(&3u32.to_le_bytes());
        note.extend_from_slice(b"GNU\0");
        note.extend_from_slice(build_id);
        let ph = 64;
        f[ph..ph + 4].copy_from_slice(&4u32.to_le_bytes()); // PT_NOTE
        f[ph + 8..ph + 16].copy_from_slice(&120u64.to_le_bytes()); // p_offset
        f[ph + 32..ph + 40].copy_from_slice(&(note.len() as u64).to_le_bytes()); // p_filesz
        f[ph + 48..ph + 56].copy_from_slice(&4u64.to_le_bytes()); // p_align
        f.extend_from_slice(&note);
        f
    }

    #[test]
    fn reads_gnu_build_id() {
        let p = std::env::temp_dir().join(format!("rbom-elf-{}", crate::util::new_run_id("t")));
        std::fs::write(&p, fake_elf(&[0xde, 0xad, 0xbe, 0xef, 0x01])).unwrap();
        assert_eq!(elf_build_id(&p).as_deref(), Some("deadbeef01"));
        std::fs::write(&p, b"not an elf file at all, just text padding padding padding padding").unwrap();
        assert_eq!(elf_build_id(&p), None);
        let _ = std::fs::remove_file(p);
    }
}
