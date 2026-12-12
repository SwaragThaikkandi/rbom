//! Environment collectors. Each returns plain JSON for one component kind.
//! Collection never fails a job: a collector that errors or panics is skipped
//! with a warning. Slow collectors (compiler spawns, git) run on threads.

pub mod ccprobe;
pub mod envvars;
pub mod git;
pub mod gpu;
pub mod libs;
pub mod machine;
pub mod numeric;
pub mod os;
pub mod python;
pub mod slurm;
pub mod toolchain;

use crate::store::Store;
use serde_json::Value;
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[derive(Default, Clone)]
pub struct Options {
    /// Slower probes (nvidia-smi).
    pub deep: bool,
    /// Compiler specs for the C probe, e.g. "gcc -O3 -march=native".
    pub probe_cc: Vec<String>,
    pub git_dirty: bool,
    /// Extra environment variable names to record verbatim.
    pub extra_env: Vec<String>,
    /// Component kinds to skip.
    pub skip: Vec<String>,
}

pub struct Collected {
    pub components: BTreeMap<String, Value>,
    pub slurm: BTreeMap<String, String>,
    pub resources: BTreeMap<String, String>,
}

fn guarded<T>(name: &str, f: impl FnOnce() -> Option<T>) -> Option<T> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            eprintln!("rbom: warning: collector '{name}' failed and was skipped");
            None
        }
    }
}

pub fn collect(opts: &Options, store: Option<&Store>) -> Collected {
    let want = |k: &str| !opts.skip.iter().any(|s| s == k);
    let cwd = std::env::current_dir().unwrap_or_default();
    let mut out: BTreeMap<String, Value> = BTreeMap::new();

    std::thread::scope(|s| {
        let toolchain = want("toolchain").then(|| s.spawn(|| toolchain::collect(store)));
        let git = want("git").then(|| s.spawn(|| git::collect(&cwd, opts.git_dirty)));

        let machine = guarded("machine", || Some(machine::collect()));
        let cpu_model =
            machine.as_ref().and_then(|m| m["cpu"]["model_name"].as_str()).unwrap_or("unknown-cpu").to_string();
        let probe = (want("cc_probe") && !opts.probe_cc.is_empty())
            .then(|| s.spawn(move || ccprobe::collect(&opts.probe_cc, store, &cpu_model)));

        if want("machine") {
            if let Some(m) = machine {
                out.insert("machine".into(), m);
            }
        }
        let simple: [(&str, &dyn Fn() -> Option<Value>); 6] = [
            ("gpu", &|| gpu::collect(opts.deep)),
            ("os", &|| Some(os::collect())),
            ("numeric", &|| Some(numeric::collect())),
            ("python", &python::collect),
            ("env", &|| Some(envvars::collect(&opts.extra_env))),
            ("job_script", &slurm::job_script),
        ];
        for (kind, f) in simple {
            if want(kind) {
                if let Some(v) = guarded(kind, f) {
                    out.insert(kind.into(), v);
                }
            }
        }
        for (kind, handle) in [("toolchain", toolchain.map(|h| h.join().map(Some))), ("git", git.map(|h| h.join()))] {
            match handle {
                Some(Ok(Some(v))) => {
                    out.insert(kind.into(), v);
                }
                Some(Err(_)) => eprintln!("rbom: warning: collector '{kind}' failed and was skipped"),
                _ => {}
            }
        }
        if let Some(h) = probe {
            match h.join() {
                Ok(Some(v)) => {
                    out.insert("cc_probe".into(), v);
                }
                Ok(None) => {}
                Err(_) => eprintln!("rbom: warning: collector 'cc_probe' failed and was skipped"),
            }
        }
    });

    Collected { components: out, slurm: slurm::meta(), resources: slurm::resources() }
}
