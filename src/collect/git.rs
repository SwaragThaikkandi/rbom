//! Source revision of the code being run. HEAD and refs are read straight
//! from `.git` (no subprocess); only the dirty check runs `git`, bounded by
//! a timeout because `git status` can be slow on network filesystems.

use crate::util::{run_cmd, sha256_hex, tilde_path, which};
use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub fn collect(start: &Path, check_dirty: bool) -> Option<Value> {
    let (root, gitdir) = find_repo(start)?;
    let common = std::fs::read_to_string(gitdir.join("commondir"))
        .map(|c| gitdir.join(c.trim()))
        .unwrap_or_else(|_| gitdir.clone());
    let head = std::fs::read_to_string(gitdir.join("HEAD")).ok()?;
    let head = head.trim();
    let mut m = Map::new();
    let commit = if let Some(r) = head.strip_prefix("ref: ") {
        m.insert("branch".into(), r.trim_start_matches("refs/heads/").into());
        resolve_ref(&gitdir, &common, r)
    } else {
        Some(head.to_string())
    };
    m.insert("commit".into(), commit.unwrap_or_else(|| "unborn".into()).into());
    m.insert("root".into(), tilde_path(&root).into());
    if let Some(url) = origin_url(&common) {
        m.insert("remote".into(), url.into());
    }
    if check_dirty {
        if let Some(git) = which("git") {
            let root_s = root.to_string_lossy().into_owned();
            let args = ["-C", root_s.as_str(), "diff", "HEAD", "--no-ext-diff", "--no-color"];
            if let Some(o) = run_cmd(&git, &args, Duration::from_secs(5)) {
                if o.code == Some(0) {
                    let dirty = !o.stdout.is_empty();
                    m.insert("dirty".into(), dirty.into());
                    if dirty {
                        // Identifies *which* uncommitted state was run.
                        m.insert("diff_sha256".into(), sha256_hex(o.stdout.as_bytes()).into());
                    }
                }
            }
        }
    }
    Some(Value::Object(m))
}

fn find_repo(start: &Path) -> Option<(PathBuf, PathBuf)> {
    for dir in start.ancestors() {
        let dotgit = dir.join(".git");
        if dotgit.is_dir() {
            return Some((dir.to_path_buf(), dotgit));
        }
        if dotgit.is_file() {
            // worktree or submodule: "gitdir: <path>"
            let s = std::fs::read_to_string(&dotgit).ok()?;
            let p = PathBuf::from(s.trim().strip_prefix("gitdir:")?.trim());
            return Some((dir.to_path_buf(), if p.is_absolute() { p } else { dir.join(p) }));
        }
    }
    None
}

fn resolve_ref(gitdir: &Path, common: &Path, r: &str) -> Option<String> {
    for base in [gitdir, common] {
        if let Ok(s) = std::fs::read_to_string(base.join(r)) {
            return Some(s.trim().to_string());
        }
    }
    let packed = std::fs::read_to_string(common.join("packed-refs")).ok()?;
    packed.lines().find_map(|l| {
        let (hash, name) = l.split_once(' ')?;
        (name == r).then(|| hash.to_string())
    })
}

fn origin_url(common: &Path) -> Option<String> {
    let cfg = std::fs::read_to_string(common.join("config")).ok()?;
    let mut in_origin = false;
    for line in cfg.lines().map(str::trim) {
        if line.starts_with('[') {
            in_origin = line == "[remote \"origin\"]";
        } else if in_origin {
            if let Some(url) = line.strip_prefix("url").map(|r| r.trim_start().trim_start_matches('=').trim()) {
                return Some(strip_credentials(url));
            }
        }
    }
    None
}

/// `https://user:token@host/repo` -> `https://host/repo`
pub fn strip_credentials(url: &str) -> String {
    if let Some((scheme, rest)) = url.split_once("://") {
        if let Some((auth, host)) = rest.split_once('@') {
            if !auth.contains('/') {
                return format!("{scheme}://{host}");
            }
        }
    }
    url.to_string()
}

#[cfg(test)]
mod tests {
    #[test]
    fn credentials_are_removed() {
        assert_eq!(super::strip_credentials("https://u:ghp_x@github.com/a/b.git"), "https://github.com/a/b.git");
        assert_eq!(super::strip_credentials("git@github.com:a/b.git"), "git@github.com:a/b.git");
    }
}
