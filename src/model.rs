//! On-disk data model.
//!
//! A run is split into *components* (machine, os, toolchain, python, ...).
//! Each component is serialized canonically and stored once under its
//! SHA-256, so a run record is only a small set of pointers: the
//! "combination" of components that was in effect for that job.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

pub const SCHEMA: u32 = 1;

/// One content-addressed piece of the environment.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Component {
    pub kind: String,
    pub data: Value,
}

impl Component {
    /// Canonical bytes: compact JSON with sorted object keys (serde_json's
    /// default map is a BTreeMap), so equal content always hashes equally.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("component serializes")
    }

    pub fn hash(&self) -> String {
        crate::util::sha256_hex(&self.canonical_bytes())
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct FileDigest {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// Written when a job starts. Small: ~0.5-1 KiB, mostly SLURM metadata.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct RunRecord {
    pub schema: u32,
    pub run_id: String,
    pub started_at: String,
    pub host: String,
    pub cwd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub command: Vec<String>,
    /// SLURM job metadata (job id, array task, partition, node list ...).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub slurm: BTreeMap<String, String>,
    /// Per-job allocation details (allowed CPUs, cgroup memory, visible GPUs).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub resources: BTreeMap<String, String>,
    /// kind -> component hash. This map *is* the environment combination.
    pub components: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub inputs: Vec<FileDigest>,
    pub rbom_version: String,
    /// Time rbom spent collecting, to keep its own overhead visible.
    pub collect_ms: u64,
}

/// Written when a wrapped command (`rbom run`) finishes. If the job is killed
/// hard, the start record is still there; only the outcome is missing.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Outcome {
    pub run_id: String,
    pub finished_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signal: Option<i32>,
    pub wall_seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_rss_kib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_cpu_seconds: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sys_cpu_seconds: Option<f64>,
    /// Components only known after the run, e.g. `loaded_libs`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub components: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<FileDigest>,
}

/// Self-contained export of one run: everything needed to compare against
/// it on another machine, with no store required. Attach it to a paper.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Bundle {
    pub rbom_bundle: u32,
    pub run: RunRecord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outcome: Option<Outcome>,
    /// hash -> component
    pub components: BTreeMap<String, Component>,
}

/// A fully resolved environment, the unit that `diff` and `check` compare.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub name: String,
    pub host: String,
    /// kind -> data
    pub components: BTreeMap<String, Value>,
}

impl Bundle {
    pub fn snapshot(&self) -> Snapshot {
        let mut components = BTreeMap::new();
        let outcome_refs = self.outcome.iter().flat_map(|o| o.components.iter());
        for (kind, hash) in self.run.components.iter().chain(outcome_refs) {
            if let Some(c) = self.components.get(hash) {
                components.insert(kind.clone(), c.data.clone());
            }
        }
        Snapshot { name: self.run.run_id.clone(), host: self.run.host.clone(), components }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn hash_ignores_key_order() {
        let a = Component { kind: "k".into(), data: json!({"b": 1, "a": [1, 2]}) };
        let b: Component = serde_json::from_str(r#"{"data":{"a":[1,2],"b":1},"kind":"k"}"#).unwrap();
        assert_eq!(a.hash(), b.hash());
    }
}
