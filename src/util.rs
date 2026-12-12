//! Small dependency-free helpers: hashing, time formatting, subprocesses with
//! timeouts, PATH lookup and path redaction.

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub fn hex(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(H[(b >> 4) as usize] as char);
        s.push(H[(b & 15) as usize] as char);
    }
    s
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

/// Streaming SHA-256 of a file (64 KiB buffer, constant memory).
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    let mut f = File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex(&h.finalize()))
}

/// Read a small text file, trimmed. `None` if missing, unreadable or empty.
pub fn read_trim(path: impl AsRef<Path>) -> Option<String> {
    let s = std::fs::read_to_string(path).ok()?;
    let t = s.trim();
    (!t.is_empty()).then(|| t.to_string())
}

// ---------------------------------------------------------------- time

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    // Howard Hinnant's algorithm: days since 1970-01-01 -> (y, m, d)
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe as i64 + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

fn split_time(t: SystemTime) -> (i64, u32, u32, u64, u64, u64, u32) {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs();
    let (y, mo, da) = civil_from_days((secs / 86_400) as i64);
    let sod = secs % 86_400;
    (y, mo, da, sod / 3600, (sod / 60) % 60, sod % 60, d.subsec_micros())
}

/// RFC 3339 UTC timestamp with microsecond precision (fixed width, so it sorts lexically).
pub fn rfc3339(t: SystemTime) -> String {
    let (y, mo, d, h, mi, s, us) = split_time(t);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{mi:02}:{s:02}.{us:06}Z")
}

/// Compact sortable timestamp used in run ids, e.g. `20261211T101112Z`.
pub fn compact_ts(t: SystemTime) -> String {
    let (y, mo, d, h, mi, s, _) = split_time(t);
    format!("{y:04}{mo:02}{d:02}T{h:02}{mi:02}{s:02}Z")
}

/// Globally unique, time-sortable run id. Unique across concurrent array
/// tasks on many nodes: mixes host, pid, nanoseconds and SLURM ids.
pub fn new_run_id(host: &str) -> String {
    let now = SystemTime::now();
    let nanos = now.duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let seed = format!(
        "{host}|{}|{nanos}|{}|{}|{}",
        std::process::id(),
        std::env::var("SLURM_JOB_ID").unwrap_or_default(),
        std::env::var("SLURM_ARRAY_TASK_ID").unwrap_or_default(),
        std::env::var("SLURM_PROCID").unwrap_or_default(),
    );
    format!("{}-{}", compact_ts(now), &sha256_hex(seed.as_bytes())[..10])
}

// ---------------------------------------------------------------- processes

pub struct CmdOutput {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// Run a command with stdin closed and a hard timeout. Output is drained on
/// background threads so a chatty child can never deadlock on a full pipe.
/// Returns `None` if it could not be started or timed out.
pub fn run_cmd(prog: impl AsRef<std::ffi::OsStr>, args: &[&str], timeout: Duration) -> Option<CmdOutput> {
    let mut child = Command::new(prog)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    let mut out = child.stdout.take()?;
    let mut err = child.stderr.take()?;
    let t_out = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = out.read_to_end(&mut v);
        v
    });
    let t_err = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = err.read_to_end(&mut v);
        v
    });
    let start = Instant::now();
    let mut nap = Duration::from_millis(1);
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if start.elapsed() < timeout => {
                std::thread::sleep(nap);
                nap = (nap * 2).min(Duration::from_millis(50));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                // Reader threads may be held open by grandchildren: detach them.
                return None;
            }
        }
    };
    let stdout = String::from_utf8_lossy(&t_out.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&t_err.join().unwrap_or_default()).into_owned();
    Some(CmdOutput { code: status.code(), stdout, stderr })
}

/// Locate an executable on PATH (like `which`).
pub fn which(name: &str) -> Option<PathBuf> {
    if name.contains('/') || name.contains('\\') {
        let p = PathBuf::from(name);
        return p.is_file().then_some(p);
    }
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let cand = dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Identity of a file for cache keys: canonical path + size + mtime.
/// Cheap (one stat) and changes whenever the file is replaced or rebuilt.
pub fn file_identity(path: &Path) -> Option<String> {
    let canon = std::fs::canonicalize(path).ok()?;
    let md = std::fs::metadata(&canon).ok()?;
    let mtime = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    Some(format!("{}|{}|{}", canon.display(), md.len(), mtime))
}

pub fn hostname() -> String {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        // SAFETY: buffer is valid for its full length; gethostname NUL-terminates on success.
        let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
        if rc == 0 {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            return String::from_utf8_lossy(&buf[..end]).into_owned();
        }
    }
    std::env::var("COMPUTERNAME").or_else(|_| std::env::var("HOSTNAME")).unwrap_or_else(|_| "unknown".into())
}

/// Replace the user's home directory with `~` so records are comparable
/// across users and do not leak usernames when bundles are shared.
pub fn tilde(s: &str) -> String {
    match home() {
        Some(h) if h.len() > 1 && s.contains(h.as_str()) => s.replace(h.as_str(), "~"),
        _ => s.to_string(),
    }
}

fn home() -> Option<String> {
    std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).ok()
}

pub fn tilde_path(p: &Path) -> String {
    tilde(&p.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3339_known_dates() {
        let t = UNIX_EPOCH + Duration::from_millis(1_765_447_872_123);
        assert_eq!(rfc3339(t), "2025-12-11T10:11:12.123000Z");
        assert_eq!(compact_ts(UNIX_EPOCH), "19700101T000000Z");
        // leap day
        let t = UNIX_EPOCH + Duration::from_secs(951_782_400);
        assert_eq!(rfc3339(t), "2000-02-29T00:00:00.000000Z");
    }

    #[test]
    fn run_ids_are_unique_and_sortable() {
        let a = new_run_id("h");
        let b = new_run_id("h");
        assert_ne!(a, b);
        assert_eq!(a.len(), 16 + 1 + 10);
    }
}
