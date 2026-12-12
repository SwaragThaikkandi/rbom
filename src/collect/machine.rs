//! CPU, memory and NUMA. On Linux everything comes from /proc and /sys (no
//! subprocesses). Elsewhere, CPUID and runtime feature detection are used so a
//! laptop and a cluster node produce directly comparable records.

use serde_json::{json, Map, Value};

/// ISA features that change numerical results, either because compilers emit
/// them (FMA contraction, vector width) or because BLAS/FFT libraries dispatch
/// different kernels on them. Normalized names, identical on every platform.
#[cfg(any(target_os = "linux", test))]
const ISA_X86: &[(&str, &str)] = &[
    // (normalized name, Linux /proc/cpuinfo flag)
    ("sse2", "sse2"),
    ("sse3", "pni"),
    ("ssse3", "ssse3"),
    ("sse4_1", "sse4_1"),
    ("sse4_2", "sse4_2"),
    ("avx", "avx"),
    ("avx2", "avx2"),
    ("fma", "fma"),
    ("fma4", "fma4"),
    ("f16c", "f16c"),
    ("avx512f", "avx512f"),
    ("avx512dq", "avx512dq"),
    ("avx512cd", "avx512cd"),
    ("avx512bw", "avx512bw"),
    ("avx512vl", "avx512vl"),
    ("avx512_vnni", "avx512_vnni"),
    ("avx512_bf16", "avx512_bf16"),
    ("avx512_fp16", "avx512_fp16"),
    ("amx_tile", "amx_tile"),
];

pub fn collect() -> Value {
    let mut cpu = Map::new();
    let mut m = Map::new();
    m.insert("arch".into(), std::env::consts::ARCH.into());

    #[cfg(target_os = "linux")]
    linux(&mut cpu, &mut m);

    #[cfg(target_arch = "x86_64")]
    x86::fill(&mut cpu);

    if !cpu.contains_key("isa") {
        cpu.insert("isa".into(), json!(detected_isa()));
    }
    if !cpu.contains_key("logical_cpus") {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0);
        cpu.insert("logical_cpus".into(), json!(n));
    }
    m.insert("cpu".into(), Value::Object(cpu));
    Value::Object(m)
}

/// ISA list from runtime detection (non-Linux, or when /proc is unavailable).
fn detected_isa() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut v: Vec<&'static str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! probe {
            ($($name:literal => $feat:tt),* $(,)?) => {
                $( if std::arch::is_x86_feature_detected!($feat) { v.push($name); } )*
            };
        }
        probe!(
            "sse2" => "sse2", "sse3" => "sse3", "ssse3" => "ssse3", "sse4_1" => "sse4.1",
            "sse4_2" => "sse4.2", "avx" => "avx", "avx2" => "avx2", "fma" => "fma",
            "f16c" => "f16c", "avx512f" => "avx512f", "avx512dq" => "avx512dq",
            "avx512cd" => "avx512cd", "avx512bw" => "avx512bw", "avx512vl" => "avx512vl",
        );
    }
    #[cfg(target_arch = "aarch64")]
    {
        // FMA and NEON are architectural on AArch64: compilers contract a*b+c by default.
        v.extend(["fma", "neon"]);
        if std::arch::is_aarch64_feature_detected!("sve") {
            v.push("sve");
        }
        if std::arch::is_aarch64_feature_detected!("sve2") {
            v.push("sve2");
        }
    }
    v
}

#[cfg(target_os = "linux")]
fn linux(cpu: &mut Map<String, Value>, m: &mut Map<String, Value>) {
    use crate::util::read_trim;
    use std::collections::BTreeSet;

    if let Ok(info) = std::fs::read_to_string("/proc/cpuinfo") {
        let mut logical = 0usize;
        let mut sockets = BTreeSet::new();
        let mut cores_per_socket = None;
        let mut first_block = true;
        for line in info.lines() {
            if line.trim().is_empty() {
                if logical > 0 {
                    first_block = false;
                }
                continue;
            }
            let Some((k, v)) = line.split_once(':') else { continue };
            let (k, v) = (k.trim(), v.trim());
            match k {
                "processor" => logical += 1,
                "physical id" => {
                    sockets.insert(v.to_string());
                }
                "cpu cores" => cores_per_socket = v.parse::<usize>().ok(),
                _ => {}
            }
            if !first_block {
                continue;
            }
            let key = match k {
                "vendor_id" | "CPU implementer" => "vendor",
                "model name" | "cpu" | "uarch" => "model_name",
                "cpu family" => "family",
                "model" => "model",
                "stepping" => "stepping",
                "microcode" => "microcode",
                "CPU part" => "part",
                "CPU variant" => "variant",
                "isa" => "isa_string",
                "flags" | "Features" => {
                    let mut flags: Vec<&str> = v.split_whitespace().collect();
                    flags.sort_unstable();
                    flags.dedup();
                    cpu.insert("isa".into(), json!(isa_from_flags(&flags)));
                    cpu.insert("flags".into(), json!(flags));
                    continue;
                }
                _ => continue,
            };
            cpu.entry(key).or_insert_with(|| v.into());
        }
        if logical > 0 {
            cpu.insert("logical_cpus".into(), json!(logical));
        }
        if !sockets.is_empty() {
            cpu.insert("sockets".into(), json!(sockets.len()));
            if let Some(c) = cores_per_socket {
                cpu.insert("physical_cores".into(), json!(c * sockets.len()));
            }
        }
    }

    let mut caches = Map::new();
    for i in 0..10 {
        let base = format!("/sys/devices/system/cpu/cpu0/cache/index{i}");
        let (Some(level), Some(size)) = (read_trim(format!("{base}/level")), read_trim(format!("{base}/size"))) else {
            continue;
        };
        let suffix = match read_trim(format!("{base}/type")).as_deref() {
            Some("Data") => "d",
            Some("Instruction") => "i",
            _ => "",
        };
        caches.insert(format!("L{level}{suffix}"), size.into());
    }
    if !caches.is_empty() {
        cpu.insert("cache".into(), Value::Object(caches));
    }
    if let Some(smt) = read_trim("/sys/devices/system/cpu/smt/active") {
        cpu.insert("smt_active".into(), json!(smt == "1"));
    }

    let numa = std::fs::read_dir("/sys/devices/system/node")
        .map(|d| {
            d.flatten()
                .filter(|e| {
                    let n = e.file_name();
                    let n = n.to_string_lossy();
                    n.starts_with("node") && n[4..].chars().all(|c| c.is_ascii_digit()) && n.len() > 4
                })
                .count()
        })
        .unwrap_or(0);
    if numa > 0 {
        m.insert("numa_nodes".into(), json!(numa));
    }
    if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
        if let Some(kb) = mi
            .lines()
            .find(|l| l.starts_with("MemTotal:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
        {
            // Rounded to GiB: identical nodes differ by a few MiB of kernel reservations.
            m.insert("memory_gib".into(), json!((kb + 512 * 1024) / (1024 * 1024)));
        }
    }
}

#[cfg(any(target_os = "linux", test))]
fn isa_from_flags(flags: &[&str]) -> Vec<&'static str> {
    if std::env::consts::ARCH == "aarch64" {
        let mut v = vec!["fma", "neon"];
        for f in ["sve", "sve2", "bf16", "i8mm"] {
            if flags.contains(&f) {
                v.push(match f {
                    "sve" => "sve",
                    "sve2" => "sve2",
                    "bf16" => "bf16",
                    _ => "i8mm",
                });
            }
        }
        return v;
    }
    ISA_X86.iter().filter(|(_, linux)| flags.contains(linux)).map(|(n, _)| *n).collect()
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use serde_json::{Map, Value};
    use std::arch::x86_64::{__cpuid, CpuidResult};

    #[allow(unused_unsafe)]
    fn cpuid(leaf: u32) -> CpuidResult {
        // SAFETY: CPUID is available on every x86_64 CPU.
        unsafe { __cpuid(leaf) }
    }

    /// Fill vendor / model / family / stepping from CPUID when /proc did not.
    /// Numbers use the same decimal encoding as Linux /proc/cpuinfo.
    pub fn fill(cpu: &mut Map<String, Value>) {
        let l0 = cpuid(0);
        let mut vendor = Vec::with_capacity(12);
        for r in [l0.ebx, l0.edx, l0.ecx] {
            vendor.extend_from_slice(&r.to_le_bytes());
        }
        cpu.entry("vendor").or_insert_with(|| String::from_utf8_lossy(&vendor).into_owned().into());

        if cpuid(0x8000_0000).eax >= 0x8000_0004 {
            let mut brand = Vec::with_capacity(48);
            for leaf in 0x8000_0002u32..=0x8000_0004 {
                let r = cpuid(leaf);
                for v in [r.eax, r.ebx, r.ecx, r.edx] {
                    brand.extend_from_slice(&v.to_le_bytes());
                }
            }
            let b = String::from_utf8_lossy(&brand).trim_matches(char::from(0)).trim().to_string();
            if !b.is_empty() {
                cpu.entry("model_name").or_insert_with(|| b.into());
            }
        }
        let eax = cpuid(1).eax;
        let base_family = (eax >> 8) & 0xf;
        let family = if base_family == 0xf { base_family + ((eax >> 20) & 0xff) } else { base_family };
        let mut model = (eax >> 4) & 0xf;
        if base_family == 0x6 || base_family == 0xf {
            model |= ((eax >> 16) & 0xf) << 4;
        }
        cpu.entry("family").or_insert_with(|| family.to_string().into());
        cpu.entry("model").or_insert_with(|| model.to_string().into());
        cpu.entry("stepping").or_insert_with(|| (eax & 0xf).to_string().into());
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn collects_something_everywhere() {
        let v = super::collect();
        assert!(v["cpu"]["logical_cpus"].as_u64().unwrap_or(0) > 0);
        assert!(v["cpu"]["isa"].is_array());
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn isa_mapping_uses_normalized_names() {
        let isa = super::isa_from_flags(&["pni", "fma", "avx2", "constant_tsc"]);
        assert_eq!(isa, vec!["sse3", "avx2", "fma"]);
    }
}
