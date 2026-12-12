//! Compare two environments and rank every difference by how likely it is to
//! change numerical results.
//!
//! Components are flattened into `kind.path.to.value` keys. Arrays of scalars
//! become sets (`machine.cpu.isa[avx512f]`), so a missing ISA feature shows up
//! as one line. Each key is classified by the first matching rule below.

use crate::model::Snapshot;
use serde::Serialize;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Info,
    Low,
    Medium,
    High,
    Critical,
}

impl Severity {
    pub fn parse(s: &str) -> Option<Severity> {
        Some(match s.to_ascii_lowercase().as_str() {
            "info" => Severity::Info,
            "low" => Severity::Low,
            "medium" => Severity::Medium,
            "high" => Severity::High,
            "critical" => Severity::Critical,
            _ => return None,
        })
    }
    pub fn label(self) -> &'static str {
        ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"][self as usize]
    }
}

use Severity::*;

/// (glob pattern, severity, why). First match wins; `*` matches anything.
const RULES: &[(&str, Severity, &str)] = &[
    ("numeric.linkage", Info, "rbom build flavour"),
    ("numeric.inputs", Info, "rbom build flavour"),
    ("numeric.libm.*", Critical, "The system math library returns different bits for this function on identical inputs; every result that calls it can differ in the last digits and diverge in iterative or chaotic computations."),
    ("cc_probe.*.fp_contract", Critical, "The compiler fuses a*b+c into a single FMA instruction (one rounding instead of two). Classic cause of laptop-vs-cluster differences; pin with -ffp-contract=off or =fast explicitly."),
    ("cc_probe.*.flush_denormals", Critical, "Subnormal numbers are flushed to zero (FTZ/DAZ, e.g. -ffast-math links crtfastmath.o). Underflowing quantities silently become 0."),
    ("cc_probe.*.naive_sum_deviates", Critical, "A left-to-right sum gives a different answer: the compiler reassociates reductions (-ffast-math/-fassociative-math) or uses excess precision."),
    ("cc_probe.*.finite_math_assumed", Critical, "The compiler assumes no NaN/Inf (-ffinite-math-only); NaN checks may be optimized away."),
    ("cc_probe.*.flt_eval_method", Critical, "Intermediate floating-point precision differs (FLT_EVAL_METHOD), e.g. x87 80-bit vs SSE 64-bit."),
    ("cc_probe.*.libm_hash", Critical, "libm results observed from C differ."),
    ("cc_probe.*.error", Medium, "The compiler probe could not run on one side."),
    ("cc_probe.*", High, "Compiler code-generation settings differ."),
    ("machine.cpu.isa[fma]", Critical, "FMA availability differs. With -march=native (or any FMA-capable target) compilers contract a*b+c into fused operations, and BLAS/libm pick FMA kernels: results differ in rounding."),
    ("machine.cpu.isa[fma4]", Critical, "FMA availability differs (AMD FMA4)."),
    ("machine.cpu.isa[avx512*]", High, "AVX-512 availability differs: MKL/OpenBLAS/FFTW dispatch different kernels with different summation order."),
    ("machine.cpu.isa[avx2]", High, "AVX2 availability differs: vectorized library kernels and -march=native code change."),
    ("machine.cpu.isa[amx*]", High, "AMX availability differs (bf16/int8 matrix kernels)."),
    ("machine.cpu.isa[*]", Medium, "Instruction-set extension differs; matters for -march=native builds and runtime-dispatching libraries."),
    ("machine.cpu.flags[*]", Info, "Raw CPU flag (see the isa entries for the ones that matter)."),
    ("machine.cpu.model_name", Medium, "Different CPU model. Check the ISA lines; same ISA usually means same results."),
    ("machine.cpu.vendor", Medium, "Different CPU vendor: MKL historically takes slower, different code paths on non-Intel CPUs."),
    ("machine.cpu.microcode", Low, "Different microcode revision."),
    ("machine.cpu.logical_cpus", Low, "Different core count: default OpenMP/BLAS thread counts follow it."),
    ("machine.arch", Critical, "Different CPU architecture."),
    ("machine.*", Info, "Hardware detail."),
    ("gpu.*.models*", High, "Different GPU model: different kernels, tensor-core precision (TF32) and atomic ordering."),
    ("gpu.*.driver", High, "Different GPU driver version."),
    ("gpu.*.rocm", High, "Different ROCm version."),
    ("gpu.*", Medium, "GPU detail differs."),
    ("os.glibc", High, "Different glibc: its libm implements sin/exp/pow and may round differently."),
    ("os.libc_flavor", High, "Different C library (glibc vs musl vs MSVC)."),
    ("os.kernel", Low, "Different kernel version."),
    ("os.container*", Medium, "Different container image."),
    ("os.*", Medium, "Different operating system."),
    ("toolchain.compilers.*.macros.__FMA__", Critical, "Compiler's default target has FMA, so a*b+c may be contracted."),
    ("toolchain.compilers.*.macros.__FP_FAST_FMA*", Critical, "Compiler's default target has fast FMA, so a*b+c may be contracted."),
    ("toolchain.compilers.*.macros.__ARM_FEATURE_FMA", Critical, "Compiler's default target has FMA, so a*b+c may be contracted."),
    ("toolchain.compilers.*.macros.__FAST_MATH__", Critical, "Compiler defaults to fast-math."),
    ("toolchain.compilers.*.macros.__FLT_EVAL_METHOD*", Critical, "Compiler's default intermediate precision differs."),
    ("toolchain.compilers.*.macros.__FINITE_MATH_ONLY__", Critical, "Compiler's default NaN/Inf handling differs."),
    ("toolchain.compilers.*.macros.__GCC_IEC_559*", High, "Compiler's IEEE-754 conformance differs."),
    ("toolchain.compilers.*.macros.__AVX*", High, "Compiler's default vector ISA differs."),
    ("toolchain.compilers.*.macros.*", Medium, "Compiler predefined macro differs."),
    ("toolchain.compilers.*.version", High, "Different compiler version: optimizations, defaults and vectorization change between releases."),
    ("toolchain.compilers.*.path", Info, "Compiler installed at a different path."),
    ("toolchain.compilers.*", High, "Compiler presence differs."),
    ("toolchain.cuda_toolkit", High, "Different CUDA toolkit version."),
    ("toolchain.*", Medium, "Toolchain differs."),
    ("env.vars.MKL_CBWR", Critical, "MKL Conditional Numerical Reproducibility mode differs."),
    ("env.vars.MKL_ENABLE_INSTRUCTIONS", Critical, "Forces a different MKL code path."),
    ("env.vars.MKL_DEBUG_CPU_TYPE", Critical, "Forces a different MKL code path."),
    ("env.vars.OPENBLAS_CORETYPE", Critical, "Forces a different OpenBLAS kernel."),
    ("env.vars.NVIDIA_TF32_OVERRIDE", Critical, "TF32 tensor-core math (10-bit mantissa) toggled for matmuls/convolutions."),
    ("env.vars.TORCH_ALLOW_TF32*", Critical, "TF32 tensor-core math toggled."),
    ("env.vars.CUBLAS_WORKSPACE_CONFIG", High, "Controls cuBLAS determinism."),
    ("env.vars.*_NUM_THREADS", High, "Thread count changes parallel reduction order, hence rounding."),
    ("env.vars.OMP_*", High, "OpenMP runtime setting differs (scheduling/threads change reduction order)."),
    ("env.vars.KMP_*", High, "Intel OpenMP setting differs."),
    ("env.vars.PYTHONHASHSEED", High, "Hash seed changes set/dict iteration order."),
    ("env.vars.*FLAGS", High, "Compiler/linker flags differ."),
    ("env.vars.CC", High, "Different default C compiler."),
    ("env.vars.CXX", High, "Different default C++ compiler."),
    ("env.vars.FC", High, "Different default Fortran compiler."),
    ("env.vars.LD_PRELOAD", High, "Different preloaded libraries."),
    ("env.vars.LD_LIBRARY_PATH", Medium, "Library search path differs; may load different shared libraries."),
    ("env.vars.PYTHONPATH", Medium, "Python import path differs."),
    ("env.vars.LC_*", Low, "Locale can change number parsing/formatting in C code."),
    ("env.vars.LANG", Low, "Locale can change number parsing/formatting in C code."),
    ("env.vars.PATH", Low, "Executable search path differs."),
    ("env.vars.MODULEPATH", Info, "Module search path differs."),
    ("env.modules[*]", High, "Different environment modules loaded."),
    ("env.*", Medium, "Environment variable differs."),
    ("python.python_version", High, "Different Python version."),
    ("python.conda.*blas*", Critical, "Different BLAS/LAPACK build (e.g. MKL vs OpenBLAS)."),
    ("python.conda.mkl*", Critical, "Different MKL build."),
    ("python.conda.*openblas*", Critical, "Different OpenBLAS build."),
    ("python.conda.*lapack*", Critical, "Different LAPACK build."),
    ("python.packages.numpy", High, "Core numerical package version differs."),
    ("python.packages.scipy", High, "Core numerical package version differs."),
    ("python.packages.torch", High, "Core numerical package version differs."),
    ("python.packages.jax*", High, "Core numerical package version differs."),
    ("python.packages.tensorflow*", High, "Core numerical package version differs."),
    ("python.packages.cupy*", High, "Core numerical package version differs."),
    ("python.packages.numba", High, "Core numerical package version differs."),
    ("python.packages.scikit-learn", High, "Core numerical package version differs."),
    ("python.packages.pandas", High, "Core numerical package version differs."),
    ("python.packages.*", Medium, "Python package version differs."),
    ("python.sites[*]", Info, "Python site-packages location."),
    ("python.*", Medium, "Python environment differs."),
    ("loaded_libs.libraries.*blas*", Critical, "A different BLAS/LAPACK library was loaded at run time."),
    ("loaded_libs.libraries.*mkl*", Critical, "A different MKL library was loaded at run time."),
    ("loaded_libs.libraries.*lapack*", Critical, "A different LAPACK library was loaded at run time."),
    ("loaded_libs.libraries.libm.so*", Critical, "A different libm was loaded at run time."),
    ("loaded_libs.libraries.libm-*", Critical, "A different libm was loaded at run time."),
    ("loaded_libs.libraries.*libimf*", Critical, "A different Intel math library was loaded."),
    ("loaded_libs.libraries.*svml*", Critical, "A different vector math library was loaded."),
    ("loaded_libs.libraries.*cudnn*", Critical, "A different cuDNN was loaded."),
    ("loaded_libs.libraries.*cublas*", Critical, "A different cuBLAS was loaded."),
    ("loaded_libs.libraries.*fftw*", High, "A different FFTW was loaded."),
    ("loaded_libs.libraries.*", Medium, "A different shared library was loaded at run time."),
    ("loaded_libs.locations.*", Info, "Library loaded from a different path."),
    ("loaded_libs.executables.*", High, "A different executable ran in the job."),
    ("loaded_libs.*", Medium, "Run-time libraries differ."),
    ("program.sha256", High, "The executable differs."),
    ("program.build_id", High, "The executable differs."),
    ("program.size", High, "The executable differs."),
    ("program.*", Info, "Program location differs."),
    ("git.commit", Critical, "Different source code revision."),
    ("git.dirty", High, "Uncommitted changes on one side."),
    ("git.diff_sha256", High, "Different uncommitted changes."),
    ("git.*", Info, "Repository detail differs."),
    ("job_script.setup[*]", High, "Different module loads / exports in the batch script."),
    ("job_script.directives[*]", Low, "Different #SBATCH directive."),
    ("job_script.*", Low, "Batch script differs."),
    ("*", Medium, "Differs."),
];

pub fn glob(pat: &str, s: &str) -> bool {
    let (p, s) = (pat.as_bytes(), s.as_bytes());
    let (mut pi, mut si, mut star, mut mark) = (0, 0, usize::MAX, 0);
    while si < s.len() {
        if pi < p.len() && p[pi] == b'*' {
            star = pi;
            mark = si;
            pi += 1;
        } else if pi < p.len() && p[pi] == s[si] {
            pi += 1;
            si += 1;
        } else if star != usize::MAX {
            pi = star + 1;
            mark += 1;
            si = mark;
        } else {
            return false;
        }
    }
    p[pi..].iter().all(|&c| c == b'*')
}

pub fn classify(path: &str) -> (Severity, &'static str) {
    RULES.iter().find(|(p, ..)| glob(p, path)).map(|(_, s, w)| (*s, *w)).unwrap_or((Medium, "Differs."))
}

fn scalar(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

pub fn flatten(prefix: &str, v: &Value, out: &mut BTreeMap<String, String>) {
    match v {
        Value::Object(m) => {
            for (k, v) in m {
                if k != "text" {
                    flatten(&format!("{prefix}.{k}"), v, out);
                }
            }
        }
        Value::Array(a) if a.iter().all(|x| !x.is_object() && !x.is_array()) => {
            for x in a {
                out.insert(format!("{prefix}[{}]", scalar(x)), "present".into());
            }
        }
        Value::Array(a) => {
            for (i, x) in a.iter().enumerate() {
                let key = x.get("name").and_then(Value::as_str).map(str::to_string).unwrap_or_else(|| i.to_string());
                flatten(&format!("{prefix}[{key}]"), x, out);
            }
        }
        Value::Null => {}
        other => {
            out.insert(prefix.to_string(), scalar(other));
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Change {
    pub severity: Severity,
    pub path: String,
    pub a: Option<String>,
    pub b: Option<String>,
    pub why: &'static str,
}

#[derive(Debug, Default, Serialize)]
pub struct Report {
    pub a: String,
    pub b: String,
    pub changes: Vec<Change>,
    pub identical: Vec<String>,
    pub only_in_a: Vec<String>,
    pub only_in_b: Vec<String>,
    pub notes: Vec<String>,
}

impl Report {
    pub fn max_severity(&self) -> Option<Severity> {
        self.changes.iter().map(|c| c.severity).max()
    }
    pub fn count(&self, s: Severity) -> usize {
        self.changes.iter().filter(|c| c.severity == s).count()
    }
}

pub fn diff(a: &Snapshot, b: &Snapshot) -> Report {
    let mut r =
        Report { a: format!("{} ({})", a.name, a.host), b: format!("{} ({})", b.name, b.host), ..Default::default() };
    let kinds: BTreeSet<&String> = a.components.keys().chain(b.components.keys()).collect();
    let linkage_differs =
        a.components.get("numeric").map(|n| &n["linkage"]) != b.components.get("numeric").map(|n| &n["linkage"]);
    for kind in kinds {
        let (Some(va), Some(vb)) = (a.components.get(kind), b.components.get(kind)) else {
            if a.components.contains_key(kind) {
                r.only_in_a.push(kind.clone())
            } else {
                r.only_in_b.push(kind.clone())
            }
            continue;
        };
        if va == vb {
            r.identical.push(kind.clone());
            continue;
        }
        let (mut fa, mut fb) = (BTreeMap::new(), BTreeMap::new());
        flatten(kind, va, &mut fa);
        flatten(kind, vb, &mut fb);
        let keys: BTreeSet<&String> = fa.keys().chain(fb.keys()).collect();
        for k in keys {
            let (x, y) = (fa.get(k), fb.get(k));
            if x == y {
                continue;
            }
            let (mut severity, mut why) = classify(k);
            if linkage_differs && k.starts_with("numeric.libm.") {
                (severity, why) = (
                    Info,
                    "Not comparable: the two records were made by rbom builds linked against different math libraries.",
                );
            }
            r.changes.push(Change { severity, path: k.clone(), a: x.cloned(), b: y.cloned(), why });
        }
    }
    if linkage_differs {
        r.notes.push("libm fingerprints were made by differently linked rbom builds (e.g. glibc vs static musl) and are not compared.".into());
    }
    r.changes.sort_by(|x, y| y.severity.cmp(&x.severity).then(x.why.cmp(y.why)).then(x.path.cmp(&y.path)));
    r
}

fn short(v: &Option<String>) -> String {
    match v {
        None => "(absent)".into(),
        Some(s) if s.chars().count() > 48 => format!("{}…", s.chars().take(47).collect::<String>()),
        Some(s) => s.clone(),
    }
}

/// Human-readable report. Explanations are printed once per group.
pub fn render(r: &Report, min: Severity, limit: usize) -> String {
    let mut out = format!("A: {}\nB: {}\n", r.a, r.b);
    let shown: Vec<&Change> = r.changes.iter().filter(|c| c.severity >= min).collect();
    let mut i = 0;
    while i < shown.len() {
        let (sev, why) = (shown[i].severity, shown[i].why);
        let group: Vec<&&Change> = shown[i..].iter().take_while(|c| c.severity == sev && c.why == why).collect();
        out.push_str(&format!("\n{:<8}  {why}\n", sev.label()));
        for c in group.iter().take(limit) {
            out.push_str(&format!("          {:<44} {}  ->  {}\n", c.path, short(&c.a), short(&c.b)));
        }
        if group.len() > limit {
            out.push_str(&format!("          ... and {} more (use --all)\n", group.len() - limit));
        }
        i += group.len();
    }
    for n in &r.notes {
        out.push_str(&format!("\nnote: {n}\n"));
    }
    if !r.only_in_a.is_empty() || !r.only_in_b.is_empty() {
        out.push_str(&format!(
            "\nnot compared (recorded on one side only): A: [{}]  B: [{}]\n",
            r.only_in_a.join(", "),
            r.only_in_b.join(", ")
        ));
    }
    let hidden = r.changes.len() - shown.len();
    out.push_str(&format!(
        "\nsummary: {} critical, {} high, {} medium, {} low, {} info{}; identical: [{}]\n",
        r.count(Critical),
        r.count(High),
        r.count(Medium),
        r.count(Low),
        r.count(Info),
        if hidden > 0 { format!(" ({hidden} below --min-severity hidden)") } else { String::new() },
        r.identical.join(", ")
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn glob_matching() {
        assert!(glob("a.*.c", "a.b.x.c"));
        assert!(glob("machine.cpu.isa[avx512*]", "machine.cpu.isa[avx512f]"));
        assert!(!glob("machine.cpu.isa[avx2]", "machine.cpu.isa[avx]"));
        assert!(glob("*", ""));
    }

    #[test]
    fn rules_rank_numerics_first() {
        assert_eq!(classify("numeric.libm.sin").0, Critical);
        assert_eq!(classify("machine.cpu.isa[fma]").0, Critical);
        assert_eq!(classify("env.vars.OMP_NUM_THREADS").0, High);
        assert_eq!(classify("toolchain.compilers.gcc.path").0, Info);
        assert_eq!(classify("python.packages.numpy").0, High);
        assert_eq!(classify("python.packages.tqdm").0, Medium);
        assert_eq!(classify("loaded_libs.libraries.libopenblasp-r0.3.21.so").0, Critical);
    }

    #[test]
    fn laptop_vs_cluster() {
        let laptop = Snapshot {
            name: "laptop".into(),
            host: "l".into(),
            components: [
                ("machine".to_string(), json!({"arch": "aarch64", "cpu": {"isa": ["fma", "neon"]}})),
                ("os".to_string(), json!({"glibc": "2.39"})),
            ]
            .into(),
        };
        let mut node = laptop.clone();
        node.name = "node".into();
        node.components.insert("machine".into(), json!({"arch": "x86_64", "cpu": {"isa": ["avx2", "sse2"]}}));
        let r = diff(&laptop, &node);
        assert_eq!(r.identical, vec!["os"]);
        assert_eq!(r.max_severity(), Some(Critical));
        assert!(r.changes.iter().any(|c| c.path == "machine.cpu.isa[fma]" && c.b.is_none()));
        let text = render(&r, Info, 10);
        assert!(text.contains("CRITICAL"), "{text}");
    }
}
