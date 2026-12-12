//! Compilers on PATH (plus $CC/$CXX/$FC) and the CUDA toolkit.
//!
//! For each compiler: its version line and the predefined macros that decide
//! floating-point code generation (`__FMA__`, `__FLT_EVAL_METHOD__`,
//! `__FAST_MATH__`, vector ISA ...). These are exactly what differ between a
//! laptop (e.g. AArch64, where FMA is baseline and GCC contracts `a*b+c`) and
//! an x86 cluster node. Spawning compilers is the slowest part of collection,
//! so results are cached in the store keyed by the compiler binary's identity.

use crate::store::Store;
use crate::util::{file_identity, read_trim, run_cmd, tilde_path, which};
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

const NAMES: &[&str] = &[
    "cc",
    "c++",
    "gcc",
    "g++",
    "gfortran",
    "clang",
    "clang++",
    "flang",
    "icx",
    "icpx",
    "ifx",
    "icc",
    "icpc",
    "ifort",
    "nvcc",
    "nvc",
    "nvc++",
    "nvfortran",
    "mpicc",
    "mpicxx",
    "mpifort",
];

/// Predefined macros worth recording (prefix match).
const MACROS: &[&str] = &[
    "__FLT_EVAL_METHOD",
    "__FP_FAST_FMA",
    "__FMA__",
    "__FMA4__",
    "__AVX",
    "__SSE",
    "__ARM_FEATURE_FMA",
    "__ARM_FEATURE_SVE",
    "__ARM_NEON",
    "__FAST_MATH__",
    "__NO_MATH_ERRNO__",
    "__FINITE_MATH_ONLY__",
    "__GCC_IEC_559",
    "__SUPPORT_SNAN__",
    "__x86_64__",
    "__aarch64__",
    "__powerpc64__",
    "__riscv",
    "__LDBL_MANT_DIG__",
    "__STDC_VERSION__",
    "__VERSION__",
    "__clang_version__",
    "__INTEL_LLVM_COMPILER",
    "__NVCOMPILER",
    "__GNUC__",
    "__GNUC_MINOR__",
    "__GNUC_PATCHLEVEL__",
];

pub fn collect(store: Option<&Store>) -> Value {
    let mut names: Vec<String> = Vec::new();
    for var in ["CC", "CXX", "FC"] {
        if let Some(first) = std::env::var(var).ok().and_then(|v| v.split_whitespace().next().map(str::to_string)) {
            names.push(first);
        }
    }
    names.extend(NAMES.iter().map(|s| s.to_string()));

    let mut probed: HashMap<PathBuf, Value> = HashMap::new();
    let mut compilers = Map::new();
    for name in names {
        if compilers.contains_key(&name) {
            continue;
        }
        let Some(path) = which(&name) else { continue };
        let canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        let info = probed.entry(canon).or_insert_with(|| probe(&name, &path, store)).clone();
        let mut info = info;
        if let Value::Object(m) = &mut info {
            m.insert("path".into(), tilde_path(&path).into());
        }
        compilers.insert(name, info);
    }

    let mut m = Map::new();
    m.insert("compilers".into(), Value::Object(compilers));
    if let Some(cuda) = cuda_toolkit() {
        m.insert("cuda_toolkit".into(), cuda.into());
    }
    Value::Object(m)
}

fn probe(name: &str, path: &Path, store: Option<&Store>) -> Value {
    let key = file_identity(path).map(|id| format!("compiler/v1/{id}"));
    if let (Some(k), Some(s)) = (&key, store) {
        if let Some(v) = s.cache_get(k).and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
            return v;
        }
    }
    let mut m = Map::new();
    let is_nvidia = name.starts_with("nvc") || name.starts_with("nvf");
    if let Some(o) = run_cmd(path, &["--version"], Duration::from_secs(10)) {
        let text = if o.stdout.trim().is_empty() { o.stderr } else { o.stdout };
        let line = if name == "nvcc" {
            text.lines().find(|l| l.contains("release")).or_else(|| text.lines().last())
        } else {
            text.lines().find(|l| !l.trim().is_empty())
        };
        if let Some(l) = line {
            m.insert("version".into(), l.trim().into());
        }
    }
    if !is_nvidia {
        let null = if cfg!(windows) { "NUL" } else { "/dev/null" };
        if let Some(o) = run_cmd(path, &["-dM", "-E", "-x", "c", null], Duration::from_secs(10)) {
            let macros = parse_macros(&o.stdout);
            if !macros.is_empty() {
                m.insert("macros".into(), Value::Object(macros));
            }
        }
    }
    let v = Value::Object(m);
    if let (Some(k), Some(s)) = (&key, store) {
        if v.get("version").is_some() {
            s.cache_put(k, &serde_json::to_vec(&v).unwrap_or_default());
        }
    }
    v
}

fn parse_macros(out: &str) -> Map<String, Value> {
    let mut m = Map::new();
    for line in out.lines() {
        let Some(rest) = line.strip_prefix("#define ") else { continue };
        let (name, val) = rest.split_once(' ').unwrap_or((rest, ""));
        if MACROS.iter().any(|p| name.starts_with(p)) {
            m.insert(name.into(), val.trim().trim_matches('"').into());
        }
    }
    m
}

/// CUDA toolkit version from $CUDA_HOME / $CUDA_PATH / nvcc location, read
/// from version.json (11+) or version.txt; never spawns nvcc.
fn cuda_toolkit() -> Option<String> {
    let mut roots: Vec<PathBuf> =
        ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"].iter().filter_map(std::env::var_os).map(PathBuf::from).collect();
    if let Some(nvcc) = which("nvcc") {
        if let Some(root) = std::fs::canonicalize(nvcc).ok().and_then(|p| p.parent()?.parent().map(Path::to_path_buf)) {
            roots.push(root);
        }
    }
    for root in roots {
        if let Some(v) = std::fs::read(root.join("version.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .and_then(|j| j["cuda"]["version"].as_str().map(str::to_string))
        {
            return Some(v);
        }
        if let Some(t) = read_trim(root.join("version.txt")) {
            return Some(t.trim_start_matches("CUDA Version").trim().to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    #[test]
    fn keeps_only_numerics_macros() {
        let out =
            "#define __FMA__ 1\n#define __linux__ 1\n#define __VERSION__ \"13.2.0\"\n#define __FLT_EVAL_METHOD__ 0\n";
        let m = super::parse_macros(out);
        assert_eq!(m.len(), 3);
        assert_eq!(m["__VERSION__"], "13.2.0");
        assert!(!m.contains_key("__linux__"));
    }
}
