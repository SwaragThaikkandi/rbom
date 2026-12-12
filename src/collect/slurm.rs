//! SLURM integration without talking to slurmctld: everything comes from the
//! job environment and /proc, so thousands of array tasks cost the scheduler
//! nothing.

use crate::util::sha256_hex;
#[cfg(target_os = "linux")]
use crate::util::tilde;
use serde_json::{json, Value};
use std::collections::BTreeMap;

const VARS: &[&str] = &[
    "SLURM_CLUSTER_NAME",
    "SLURM_JOB_ID",
    "SLURM_ARRAY_JOB_ID",
    "SLURM_ARRAY_TASK_ID",
    "SLURM_HET_JOB_ID",
    "SLURM_JOB_NAME",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_ACCOUNT",
    "SLURM_JOB_QOS",
    "SLURM_JOB_RESERVATION",
    "SLURM_JOB_NUM_NODES",
    "SLURM_JOB_NODELIST",
    "SLURM_NTASKS",
    "SLURM_NTASKS_PER_NODE",
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_JOB_CPUS_PER_NODE",
    "SLURM_MEM_PER_NODE",
    "SLURM_MEM_PER_CPU",
    "SLURM_GPUS",
    "SLURM_GPUS_ON_NODE",
    "SLURM_GPUS_PER_TASK",
    "SLURM_JOB_GPUS",
    "SLURM_STEP_ID",
    "SLURM_PROCID",
    "SLURM_LOCALID",
    "SLURM_NODEID",
    "SLURMD_NODENAME",
    "SLURM_CPU_BIND",
    "SLURM_DISTRIBUTION",
    "SLURM_RESTART_COUNT",
];

pub fn meta() -> BTreeMap<String, String> {
    VARS.iter().filter_map(|k| std::env::var(k).ok().map(|v| ((*k).to_string(), v))).collect()
}

/// What this process was actually allowed to use. Thread pools (OpenMP, BLAS)
/// size themselves from this, and thread count changes reduction order.
pub fn resources() -> BTreeMap<String, String> {
    let mut r = BTreeMap::new();
    for k in ["CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"] {
        if let Ok(v) = std::env::var(k) {
            r.insert(k.to_ascii_lowercase(), v);
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            if let Some(list) = status.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")) {
                let list = list.trim();
                r.insert("cpus_allowed".into(), list.into());
                r.insert("cpus_allowed_count".into(), count_cpu_list(list).to_string());
            }
        }
        if let Some(mem) = cgroup_memory_max() {
            r.insert("cgroup_memory_max".into(), mem);
        }
    }
    r
}

#[cfg(any(target_os = "linux", test))]
fn count_cpu_list(list: &str) -> usize {
    list.split(',')
        .filter(|s| !s.is_empty())
        .map(|part| match part.split_once('-') {
            Some((a, b)) => b.trim().parse::<usize>().unwrap_or(0).saturating_sub(a.trim().parse().unwrap_or(0)) + 1,
            None => 1,
        })
        .sum()
}

#[cfg(target_os = "linux")]
fn cgroup_memory_max() -> Option<String> {
    let cg = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    for line in cg.lines() {
        let mut it = line.splitn(3, ':');
        let (_, ctrl, path) = (it.next()?, it.next()?, it.next()?);
        let file = if ctrl.is_empty() {
            format!("/sys/fs/cgroup{path}/memory.max") // cgroup v2
        } else if ctrl.split(',').any(|c| c == "memory") {
            format!("/sys/fs/cgroup/memory{path}/memory.limit_in_bytes") // v1
        } else {
            continue;
        };
        if let Some(v) = crate::util::read_trim(&file) {
            return Some(v);
        }
    }
    None
}

/// The batch script itself. slurmd copies it to its spool directory and runs
/// it as `bash .../slurm_script`, so it is found by walking our ancestors.
/// Stored as a component, so the 1000 tasks of an array share one copy.
pub fn job_script() -> Option<Value> {
    #[cfg(target_os = "linux")]
    {
        let mut pid = std::process::id();
        for _ in 0..12 {
            let ppid = parent_of(pid)?;
            if ppid <= 1 {
                break;
            }
            let cmdline = std::fs::read(format!("/proc/{ppid}/cmdline")).unwrap_or_default();
            for arg in cmdline.split(|&b| b == 0).filter(|a| !a.is_empty()) {
                let arg = String::from_utf8_lossy(arg).into_owned();
                let looks_like_script = arg.ends_with("slurm_script")
                    || (arg.ends_with(".sh") || arg.ends_with(".sbatch") || arg.ends_with(".slurm"));
                if !looks_like_script {
                    continue;
                }
                let Ok(md) = std::fs::metadata(&arg) else { continue };
                if md.is_file() && md.len() < (1 << 20) {
                    if let Ok(text) = std::fs::read_to_string(&arg) {
                        if arg.ends_with("slurm_script") || text.contains("#SBATCH") {
                            return Some(describe_script(&tilde(&arg), &text));
                        }
                    }
                }
            }
            pid = ppid;
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn parent_of(pid: u32) -> Option<u32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // comm may contain spaces and parens: fields resume after the last ')'.
    let rest = &stat[stat.rfind(')')? + 1..];
    rest.split_whitespace().nth(1)?.parse().ok()
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn describe_script(name: &str, text: &str) -> Value {
    let norm = |l: &str| l.split_whitespace().collect::<Vec<_>>().join(" ");
    let directives: Vec<String> = text.lines().filter(|l| l.trim_start().starts_with("#SBATCH")).map(norm).collect();
    let setup: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|l| {
            !l.starts_with('#')
                && (l.starts_with("module ")
                    || l.starts_with("ml ")
                    || l.starts_with("source ")
                    || l.starts_with("conda activate")
                    || l.starts_with("spack ")
                    || l.starts_with("export "))
        })
        .map(norm)
        .collect();
    let file = std::path::Path::new(name).file_name().map(|f| f.to_string_lossy().into_owned());
    json!({
        "name": file.unwrap_or_else(|| name.to_string()),
        "sha256": sha256_hex(text.as_bytes()),
        "directives": directives,
        "setup": setup,
        "text": text,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn cpu_lists() {
        assert_eq!(super::count_cpu_list("0-3,8,10-11"), 7);
        assert_eq!(super::count_cpu_list("5"), 1);
    }

    #[test]
    fn script_directives_and_setup() {
        let s = "#!/bin/bash\n#SBATCH  --ntasks=4\n#SBATCH -p gpu\nmodule load gcc/12.2\nexport OMP_NUM_THREADS=4\nsrun ./a.out\n";
        let v = super::describe_script("/var/spool/slurmd/job1/slurm_script", s);
        assert_eq!(v["directives"][0], "#SBATCH --ntasks=4");
        assert_eq!(v["setup"].as_array().unwrap().len(), 2);
        assert_eq!(v["name"], "slurm_script");
    }
}
