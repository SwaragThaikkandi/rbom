//! GPUs. Reads the NVIDIA kernel driver's /proc files and AMD's sysfs entries
//! directly: starting `nvidia-smi` costs 0.5-2 s per job, so it only runs
//! with `--deep` (to add compute capability and VBIOS).
#![cfg_attr(not(target_os = "linux"), allow(dead_code, unused_imports, unused_mut))]

use serde_json::{json, Map, Value};
use std::collections::BTreeMap;

pub fn collect(deep: bool) -> Option<Value> {
    let mut m = Map::new();
    #[cfg(target_os = "linux")]
    {
        if let Some(nv) = nvidia(deep) {
            m.insert("nvidia".into(), nv);
        }
        if let Some(amd) = amd() {
            m.insert("amd".into(), amd);
        }
    }
    let _ = deep;
    (!m.is_empty()).then_some(Value::Object(m))
}

/// First whitespace token that looks like a dotted version number.
fn version_token(s: &str) -> Option<String> {
    s.split_whitespace()
        .find(|t| t.contains('.') && t.chars().all(|c| c.is_ascii_digit() || c == '.'))
        .map(str::to_string)
}

#[cfg(target_os = "linux")]
fn nvidia(deep: bool) -> Option<Value> {
    use crate::util::{run_cmd, which};
    use std::time::Duration;

    let ver = std::fs::read_to_string("/proc/driver/nvidia/version").ok()?;
    let mut m = Map::new();
    if let Some(v) = ver.lines().next().and_then(version_token) {
        m.insert("driver".into(), v.into());
    }
    // Model -> count. UUIDs/bus ids are deliberately excluded: they make every
    // node unique and defeat de-duplication without affecting results.
    let mut models: BTreeMap<String, u32> = BTreeMap::new();
    for e in std::fs::read_dir("/proc/driver/nvidia/gpus").into_iter().flatten().flatten() {
        if let Ok(info) = std::fs::read_to_string(e.path().join("information")) {
            if let Some(model) = info.lines().find_map(|l| l.strip_prefix("Model:")) {
                *models.entry(model.trim().to_string()).or_default() += 1;
            }
        }
    }
    if !models.is_empty() {
        m.insert("models".into(), json!(models));
    }
    if deep {
        if let Some(smi) = which("nvidia-smi") {
            let q = ["--query-gpu=name,compute_cap,vbios_version", "--format=csv,noheader"];
            if let Some(o) = run_cmd(&smi, &q, Duration::from_secs(15)) {
                let mut rows: Vec<&str> = o.stdout.lines().map(str::trim).filter(|l| !l.is_empty()).collect();
                rows.sort_unstable();
                rows.dedup();
                m.insert("smi".into(), json!(rows));
            }
        }
    }
    Some(Value::Object(m))
}

#[cfg(target_os = "linux")]
fn amd() -> Option<Value> {
    use crate::util::read_trim;
    let mut models: BTreeMap<String, u32> = BTreeMap::new();
    for e in std::fs::read_dir("/sys/class/drm").into_iter().flatten().flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !(name.starts_with("card") && name[4..].chars().all(|c| c.is_ascii_digit()) && name.len() > 4) {
            continue;
        }
        let dev = e.path().join("device");
        if read_trim(dev.join("vendor")).as_deref() != Some("0x1002") {
            continue;
        }
        let model = read_trim(dev.join("product_name"))
            .or_else(|| read_trim(dev.join("device")).map(|d| format!("AMD device {d}")))
            .unwrap_or_else(|| "AMD GPU".into());
        *models.entry(model).or_default() += 1;
    }
    if models.is_empty() {
        return None;
    }
    let mut m = Map::new();
    m.insert("models".into(), json!(models));
    if let Some(v) = read_trim("/opt/rocm/.info/version") {
        m.insert("rocm".into(), v.into());
    }
    if let Some(v) = read_trim("/sys/module/amdgpu/version") {
        m.insert("driver".into(), v.into());
    }
    Some(Value::Object(m))
}

#[cfg(test)]
mod tests {
    #[test]
    fn parses_driver_versions() {
        let closed = "NVRM version: NVIDIA UNIX x86_64 Kernel Module  535.104.05  Sat Aug 19 01:15:15 UTC 2023";
        let open = "NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  550.54.14  Release Build";
        assert_eq!(super::version_token(closed).as_deref(), Some("535.104.05"));
        assert_eq!(super::version_token(open).as_deref(), Some("550.54.14"));
    }
}
