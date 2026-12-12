//! Compile-and-run probe of a C compiler *with your exact flags*.
//!
//! Versions alone do not tell you how `gcc -O3 -march=native` treats your
//! arithmetic. This compiles a tiny C program and observes the behaviour
//! directly: FMA contraction of `a*b+c`, excess precision, flush-to-zero of
//! subnormals (crtfastmath.o from -ffast-math), reassociated reductions, NaN
//! folding under -ffinite-math-only, and a hash of libm results seen from C.
//! Results are cached per (compiler binary, flags, CPU model).

use crate::store::Store;
use crate::util::{file_identity, run_cmd, which};
use serde_json::{json, Map, Value};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PROBE_C: &str = r#"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static volatile double va = 0.1, vb = 10.0, vc = -1.0, vmin = DBL_MIN, vone = 1.0, vtiny = 1e-16, vzero = 0.0;
static unsigned long long bits(double x) { unsigned long long u; memcpy(&u, &x, sizeof u); return u; }
static double arr[4096];

int main(void) {
    double a = va, b = vb, c = vc;
    double r = a * b + c;              /* exactly 0 unless contracted into fma(a,b,c) */
    printf("fp_contract=%d\n", r != 0.0);
    printf("flt_eval_method=%d\n", (int)FLT_EVAL_METHOD);
    double half = vmin / 2.0;          /* subnormal, unless FTZ/DAZ are enabled */
    printf("flush_denormals=%d\n", half == 0.0);
    arr[0] = vone;
    for (int i = 1; i < 4096; i++) arr[i] = vtiny;
    double s = 0.0;
    for (int i = 0; i < 4096; i++) s += arr[i];   /* exactly 1.0 in strict left-to-right double */
    printf("naive_sum_deviates=%d\n", s != 1.0);
    double z = vzero, n = z / z;
    printf("finite_math_assumed=%d\n", n == n);  /* NaN==NaN folded to true */
    printf("ldbl_mant_dig=%d\n", LDBL_MANT_DIG);
    unsigned long long h = 1469598103934665603ULL;
    static const double xs[] = {0.5, 3.0, 100.25, -7.125, 1e22, 1e-300, 709.0, 0.7853981633974483};
    for (unsigned i = 0; i < sizeof xs / sizeof xs[0]; i++) {
        double x = xs[i] * vone;
        double v[8] = {sin(x), cos(x), exp(x / 64.0), log(fabs(x)), pow(fabs(x), 0.37), tanh(x), atan(x), cbrt(x)};
        for (int j = 0; j < 8; j++) { h ^= bits(v[j]); h *= 1099511628211ULL; }
    }
    printf("libm_hash=%016llx\n", h);
#if defined(__FAST_MATH__)
    printf("macro_fast_math=1\n");
#else
    printf("macro_fast_math=0\n");
#endif
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA)
    printf("macro_fma=1\n");
#else
    printf("macro_fma=0\n");
#endif
#if defined(__AVX512F__)
    printf("vector_isa=avx512f\n");
#elif defined(__AVX2__)
    printf("vector_isa=avx2\n");
#elif defined(__AVX__)
    printf("vector_isa=avx\n");
#elif defined(__ARM_FEATURE_SVE)
    printf("vector_isa=sve\n");
#elif defined(__ARM_NEON)
    printf("vector_isa=neon\n");
#else
    printf("vector_isa=baseline\n");
#endif
#if defined(__VERSION__)
    printf("compiler_version=%s\n", __VERSION__);
#endif
    return 0;
}
"#;

/// Probe every spec, e.g. `["gcc -O3 -march=native", "clang -O2"]`.
pub fn collect(specs: &[String], store: Option<&Store>, cpu_model: &str) -> Option<Value> {
    if specs.is_empty() {
        return None;
    }
    let mut m = Map::new();
    for spec in specs {
        m.insert(spec.trim().to_string(), probe(spec, store, cpu_model));
    }
    Some(Value::Object(m))
}

pub fn probe(spec: &str, store: Option<&Store>, cpu_model: &str) -> Value {
    let parts: Vec<&str> = spec.split_whitespace().collect();
    let Some(cc) = parts.first() else { return json!({"error": "empty compiler spec"}) };
    let Some(path) = which(cc) else { return json!({"error": format!("compiler {cc:?} not found on PATH")}) };
    // -march=native depends on the CPU, so the CPU model is part of the key.
    let key = format!("ccprobe/v1/{}/{}/{cpu_model}", file_identity(&path).unwrap_or_default(), parts.join(" "));
    if let Some(v) = store.and_then(|s| s.cache_get(&key)).and_then(|b| serde_json::from_slice(&b).ok()) {
        return v;
    }

    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let dir = std::env::temp_dir().join(format!("rbom-ccprobe-{}-{nanos}", std::process::id()));
    let result = (|| -> Result<Value, String> {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let src = dir.join("probe.c");
        let exe = dir.join(format!("probe{}", std::env::consts::EXE_SUFFIX));
        std::fs::write(&src, PROBE_C).map_err(|e| e.to_string())?;
        let (src_s, exe_s) = (src.to_string_lossy().into_owned(), exe.to_string_lossy().into_owned());
        let mut args: Vec<&str> = parts[1..].to_vec();
        args.extend([src_s.as_str(), "-o", exe_s.as_str(), "-lm"]);
        let out = run_cmd(&path, &args, Duration::from_secs(120)).ok_or("compiler timed out")?;
        if out.code != Some(0) {
            let first = out.stderr.lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim();
            return Err(format!("compile failed: {first}"));
        }
        let run = run_cmd(&exe, &[], Duration::from_secs(20)).ok_or("probe timed out")?;
        let mut m = Map::new();
        for line in run.stdout.lines() {
            if let Some((k, v)) = line.split_once('=') {
                m.insert(k.trim().into(), v.trim().into());
            }
        }
        Ok(Value::Object(m))
    })();
    let _ = std::fs::remove_dir_all(&dir);
    match result {
        Ok(v) => {
            if let Some(s) = store {
                s.cache_put(&key, &serde_json::to_vec(&v).unwrap_or_default());
            }
            v
        }
        Err(e) => json!({ "error": e }),
    }
}
