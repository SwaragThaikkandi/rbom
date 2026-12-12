//! Operating system, C library and container runtime.

#[allow(unused_imports)]
use crate::util::{read_trim, run_cmd};
use serde_json::{json, Map, Value};
#[allow(unused_imports)]
use std::time::Duration;

pub fn collect() -> Value {
    let mut m = Map::new();
    m.insert("os".into(), std::env::consts::OS.into());
    m.insert("libc_flavor".into(), libc_flavor().into());

    #[cfg(target_os = "linux")]
    {
        if let Ok(rel) = std::fs::read_to_string("/etc/os-release") {
            for line in rel.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    let key = match k {
                        "ID" => "distro",
                        "VERSION_ID" => "distro_version",
                        "PRETTY_NAME" => "pretty_name",
                        _ => continue,
                    };
                    m.insert(key.into(), v.trim_matches('"').into());
                }
            }
        }
        if let Some(r) = read_trim("/proc/sys/kernel/osrelease") {
            m.insert("kernel".into(), r.into());
        }
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn gnu_get_libc_version() -> *const std::os::raw::c_char;
        }
        // SAFETY: glibc returns a pointer to a static NUL-terminated string.
        let v = unsafe { std::ffi::CStr::from_ptr(gnu_get_libc_version()) };
        m.insert("glibc".into(), v.to_string_lossy().into_owned().into());
    }
    #[cfg(target_os = "macos")]
    if let Some(o) = run_cmd("sw_vers", &["-productVersion"], Duration::from_secs(3)) {
        m.insert("macos_version".into(), o.stdout.trim().into());
    }
    #[cfg(windows)]
    if let Some(o) = run_cmd("cmd", &["/C", "ver"], Duration::from_secs(3)) {
        m.insert("windows_version".into(), o.stdout.trim().into());
    }

    if let Some(c) = container() {
        m.insert("container".into(), c);
    }
    Value::Object(m)
}

fn libc_flavor() -> &'static str {
    if cfg!(target_env = "gnu") {
        "gnu"
    } else if cfg!(target_env = "musl") {
        "musl"
    } else if cfg!(target_env = "msvc") {
        "msvc"
    } else {
        "system"
    }
}

/// Apptainer/Singularity, Docker, Podman. Image *name* only: paths differ per
/// system while the name usually carries the tag/version.
fn container() -> Option<Value> {
    for (rt, var) in [("apptainer", "APPTAINER_CONTAINER"), ("singularity", "SINGULARITY_CONTAINER")] {
        if let Ok(img) = std::env::var(var) {
            let name = std::path::Path::new(&img).file_name().map(|n| n.to_string_lossy().into_owned());
            return Some(json!({"runtime": rt, "image": name.unwrap_or(img)}));
        }
    }
    if std::path::Path::new("/.dockerenv").exists() {
        return Some(json!({"runtime": "docker"}));
    }
    if std::path::Path::new("/run/.containerenv").exists() {
        return Some(json!({"runtime": "podman"}));
    }
    None
}
