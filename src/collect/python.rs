//! Python and conda packages, read from directory listings only.
//!
//! `pip freeze` costs 0.3-3 s of interpreter start-up per job; listing
//! `*.dist-info` directories gives the same name/version pairs in a few
//! milliseconds. Conda's `conda-meta/*.json` file names also carry the build
//! string, which matters: `numpy` built against MKL vs OpenBLAS differs there.

use crate::util::{tilde_path, which};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub fn collect() -> Option<Value> {
    let mut sites: Vec<(&str, PathBuf)> = Vec::new();
    let mut python_version = None;

    let prefixes: Vec<(&str, PathBuf)> = [("venv", "VIRTUAL_ENV"), ("conda", "CONDA_PREFIX")]
        .iter()
        .filter_map(|(label, var)| std::env::var_os(var).map(|p| (*label, PathBuf::from(p))))
        .chain(
            which("python3")
                .or_else(|| which("python"))
                .and_then(|p| p.parent()?.parent().map(Path::to_path_buf))
                .map(|p| ("path", p)),
        )
        .collect();

    for (label, prefix) in &prefixes {
        for (ver, site) in site_packages(prefix) {
            python_version.get_or_insert(ver);
            if !sites.iter().any(|(_, s)| s == &site) {
                sites.push((label, site));
            }
        }
    }
    // User site-packages precede the base environment unless disabled (venvs disable it).
    if let (Some(ver), None, None) =
        (&python_version, std::env::var_os("PYTHONNOUSERSITE"), std::env::var_os("VIRTUAL_ENV"))
    {
        if let Some(home) = std::env::var_os("HOME") {
            let user = PathBuf::from(home).join(".local/lib").join(format!("python{ver}")).join("site-packages");
            if user.is_dir() {
                let pos = sites.iter().position(|(l, _)| *l == "path").unwrap_or(sites.len());
                sites.insert(pos, ("user", user));
            }
        }
    }

    // Effective view: first site that provides a package wins (import order).
    let mut packages: BTreeMap<String, String> = BTreeMap::new();
    for (_, site) in &sites {
        for (name, ver) in dist_infos(site) {
            packages.entry(name).or_insert(ver);
        }
    }
    let conda = std::env::var_os("CONDA_PREFIX").map(|p| conda_packages(Path::new(&p))).unwrap_or_default();

    if packages.is_empty() && conda.is_empty() && python_version.is_none() {
        return None;
    }
    let mut m = Map::new();
    if let Some(v) = python_version {
        m.insert("python_version".into(), v.into());
    }
    m.insert("packages".into(), json!(packages));
    if !conda.is_empty() {
        m.insert("conda".into(), json!(conda));
    }
    let site_list: Vec<String> = sites.iter().map(|(l, p)| format!("{l}:{}", tilde_path(p))).collect();
    m.insert("sites".into(), json!(site_list));
    Some(Value::Object(m))
}

/// `<prefix>/lib/pythonX.Y/site-packages` (Unix) or `<prefix>/Lib/site-packages` (Windows).
fn site_packages(prefix: &Path) -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(prefix.join("lib")).into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if let Some(ver) = name.strip_prefix("python") {
            let site = e.path().join("site-packages");
            if site.is_dir() && ver.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                out.push((ver.to_string(), site));
            }
        }
    }
    let win = prefix.join("Lib").join("site-packages");
    if out.is_empty() && win.is_dir() {
        out.push(("unknown".into(), win));
    }
    out.sort();
    out
}

/// PEP 503 normalization so `Scikit_Learn` and `scikit-learn` compare equal.
fn normalize(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut sep = false;
    for c in name.chars() {
        if matches!(c, '-' | '_' | '.') {
            sep = true;
        } else {
            if sep && !out.is_empty() {
                out.push('-');
            }
            sep = false;
            out.push(c.to_ascii_lowercase());
        }
    }
    out
}

fn dist_infos(site: &Path) -> Vec<(String, String)> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(site).into_iter().flatten().flatten() {
        let f = e.file_name().to_string_lossy().into_owned();
        let parsed = if let Some(stem) = f.strip_suffix(".dist-info") {
            stem.rsplit_once('-')
        } else if let Some(stem) = f.strip_suffix(".egg-info") {
            let mut it = stem.splitn(3, '-');
            it.next().zip(it.next())
        } else {
            None
        };
        if let Some((name, ver)) = parsed {
            v.push((normalize(name), ver.to_string()));
        }
    }
    v
}

/// `conda-meta/<name>-<version>-<build>.json` -> name => "version build".
fn conda_packages(prefix: &Path) -> BTreeMap<String, String> {
    let mut m = BTreeMap::new();
    for e in std::fs::read_dir(prefix.join("conda-meta")).into_iter().flatten().flatten() {
        let f = e.file_name().to_string_lossy().into_owned();
        let Some(stem) = f.strip_suffix(".json") else { continue };
        let mut it = stem.rsplitn(3, '-');
        if let (Some(build), Some(ver), Some(name)) = (it.next(), it.next(), it.next()) {
            m.insert(name.to_string(), format!("{ver} {build}"));
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_metadata_dir_names() {
        let dir = std::env::temp_dir().join(format!("rbom-py-{}", crate::util::new_run_id("t")));
        for d in ["numpy-1.26.4.dist-info", "scikit_learn-1.4.0.dist-info", "six-1.16.0-py3.11.egg-info", "numpy"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        let mut got = dist_infos(&dir);
        got.sort();
        assert_eq!(
            got,
            vec![
                ("numpy".into(), "1.26.4".into()),
                ("scikit-learn".into(), "1.4.0".into()),
                ("six".into(), "1.16.0".into())
            ]
        );
        let meta = dir.join("conda-meta");
        std::fs::create_dir_all(&meta).unwrap();
        std::fs::write(meta.join("libblas-3.9.0-20_linux64_mkl.json"), "{}").unwrap();
        assert_eq!(conda_packages(&dir)["libblas"], "3.9.0 20_linux64_mkl");
        let _ = std::fs::remove_dir_all(dir);
    }
}
