//! Environment variables that change numerical results or which binaries and
//! libraries get loaded. Allow-list only (never the whole environment), and
//! anything that looks like a secret is dropped even if allow-listed.

use crate::util::tilde;
use serde_json::{json, Map, Value};

const EXACT: &[&str] = &[
    "PATH",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "LIBRARY_PATH",
    "CPATH",
    "DYLD_LIBRARY_PATH",
    "PYTHONPATH",
    "PYTHONHASHSEED",
    "PYTHONNOUSERSITE",
    "CC",
    "CXX",
    "FC",
    "F77",
    "F90",
    "CFLAGS",
    "CXXFLAGS",
    "FFLAGS",
    "FCFLAGS",
    "CPPFLAGS",
    "LDFLAGS",
    "LANG",
    "LC_ALL",
    "LC_NUMERIC",
    "TZ",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
    "SPACK_ENV",
    "MODULEPATH",
    "NVIDIA_TF32_OVERRIDE",
    "XLA_FLAGS",
    "R_LIBS",
    "R_LIBS_USER",
    "JULIA_PROJECT",
    "JULIA_NUM_THREADS",
    "JULIA_DEPOT_PATH",
];

const PREFIXES: &[&str] = &[
    "OMP_",
    "KMP_",
    "GOMP_",
    "MKL_",
    "OPENBLAS_",
    "GOTO_",
    "BLIS_",
    "FLEXIBLAS",
    "ARMPL_",
    "CUDA_",
    "CUDNN_",
    "CUBLAS_",
    "NCCL_",
    "TORCH_",
    "PYTORCH_",
    "TF_",
    "JAX_",
    "CUPY_",
    "NUMBA_",
    "OMPI_MCA_",
    "I_MPI_",
    "MPICH_",
    "UCX_",
    "HIP_",
    "ROCM_",
    "HSA_",
];

/// Per-job device indices: they vary between identical jobs and would defeat
/// de-duplication. Recorded under the run's `resources` instead.
const PER_JOB: &[&str] = &["CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"];

const SECRET_MARKERS: &[&str] = &["TOKEN", "SECRET", "PASSWORD", "PASSWD", "CREDENTIAL", "APIKEY", "API_KEY", "AUTH"];

pub fn looks_secret(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    SECRET_MARKERS.iter().any(|m| up.contains(m)) || up.ends_with("_KEY")
}

pub fn collect(extra: &[String]) -> Value {
    let mut vars = Map::new();
    for (k, v) in std::env::vars() {
        let wanted = EXACT.contains(&k.as_str()) || PREFIXES.iter().any(|p| k.starts_with(p));
        let explicit = extra.iter().any(|e| e == &k);
        if explicit || (wanted && !PER_JOB.contains(&k.as_str()) && !looks_secret(&k)) {
            vars.insert(k, tilde(&v).into());
        }
    }
    let mut m = Map::new();
    m.insert("vars".into(), Value::Object(vars));
    // Lmod / Environment Modules
    if let Ok(mods) = std::env::var("LOADEDMODULES") {
        let list: Vec<&str> = mods.split(':').filter(|s| !s.is_empty()).collect();
        m.insert("modules".into(), json!(list));
    }
    Value::Object(m)
}

#[cfg(test)]
mod tests {
    #[test]
    fn secrets_are_never_captured() {
        assert!(super::looks_secret("CUDA_AUTH_TOKEN"));
        assert!(super::looks_secret("WANDB_API_KEY"));
        assert!(super::looks_secret("TF_SECRET_X"));
        assert!(!super::looks_secret("OMP_NUM_THREADS"));
        assert!(!super::looks_secret("MKL_CBWR"));
    }
}
