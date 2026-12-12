//! Exports: the native self-contained bundle, and CycloneDX 1.5 JSON so the
//! record can flow into existing SBOM tooling (Dependency-Track, etc.).

use crate::diff::flatten;
use crate::model::Bundle;
use crate::store::{Run, Store};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

pub fn bundle(store: &Store, run: &Run) -> Result<Bundle> {
    let mut components = BTreeMap::new();
    let outcome_refs = run.outcome.iter().flat_map(|o| o.components.values());
    for h in run.record.components.values().chain(outcome_refs) {
        components.insert(h.clone(), store.get(h).with_context(|| format!("loading component {h}"))?);
    }
    Ok(Bundle { rbom_bundle: 1, run: run.record.clone(), outcome: run.outcome.clone(), components })
}

pub fn load_bundle(path: &Path) -> Result<Bundle> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let b: Bundle =
        serde_json::from_slice(&bytes).with_context(|| format!("{} is not an rbom bundle", path.display()))?;
    for (h, c) in &b.components {
        if &c.hash() != h {
            anyhow::bail!("bundle {} is corrupt: component {h} does not match its hash", path.display());
        }
    }
    Ok(b)
}

fn uuid_from(seed: &str) -> String {
    let h = crate::util::sha256_hex(seed.as_bytes());
    format!("{}-{}-5{}-a{}-{}", &h[0..8], &h[8..12], &h[13..16], &h[17..20], &h[20..32])
}

fn prop(name: impl Into<String>, value: impl Into<String>) -> Value {
    json!({"name": name.into(), "value": value.into()})
}

pub fn cyclonedx(b: &Bundle) -> Value {
    let snap = b.snapshot();
    let c = &snap.components;
    let mut comps: Vec<Value> = Vec::new();

    if let Some(os) = c.get("os") {
        let name = os["distro"].as_str().or(os["os"].as_str()).unwrap_or("unknown");
        let mut props = vec![];
        for k in ["kernel", "glibc", "libc_flavor"] {
            if let Some(v) = os[k].as_str() {
                props.push(prop(format!("rbom:os:{k}"), v));
            }
        }
        comps.push(json!({"type": "operating-system", "bom-ref": "os", "name": name,
            "version": os["distro_version"].as_str().unwrap_or(""), "properties": props}));
    }
    if let Some(m) = c.get("machine") {
        let cpu = &m["cpu"];
        let isa: Vec<&str> =
            cpu["isa"].as_array().map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
        comps.push(json!({"type": "device", "bom-ref": "cpu", "name": cpu["model_name"].as_str().unwrap_or("cpu"),
            "properties": [prop("rbom:cpu:arch", m["arch"].as_str().unwrap_or("")), prop("rbom:cpu:isa", isa.join(" "))]}));
    }
    if let Some(g) = c.get("gpu") {
        for (vendor, v) in g.as_object().into_iter().flatten() {
            for (model, n) in v["models"].as_object().into_iter().flatten() {
                comps.push(json!({"type": "device", "bom-ref": format!("gpu:{model}"), "name": model,
                    "properties": [prop("rbom:gpu:count", n.to_string()), prop("rbom:gpu:driver", v["driver"].as_str().unwrap_or("")), prop("rbom:gpu:vendor", vendor.as_str())]}));
            }
        }
    }
    if let Some(t) = c.get("toolchain") {
        for (name, info) in t["compilers"].as_object().into_iter().flatten() {
            comps.push(json!({"type": "application", "bom-ref": format!("compiler:{name}"), "name": name,
                "version": info["version"].as_str().unwrap_or(""), "group": "compiler"}));
        }
    }
    if let Some(p) = c.get("python") {
        for (n, v) in p["packages"].as_object().into_iter().flatten() {
            let v = v.as_str().unwrap_or("");
            comps.push(json!({"type": "library", "bom-ref": format!("pypi:{n}"), "name": n, "version": v, "purl": format!("pkg:pypi/{n}@{v}")}));
        }
        for (n, vb) in p["conda"].as_object().into_iter().flatten() {
            let (v, build) = vb.as_str().unwrap_or("").split_once(' ').unwrap_or(("", ""));
            comps.push(json!({"type": "library", "bom-ref": format!("conda:{n}"), "name": n, "version": v, "purl": format!("pkg:conda/{n}@{v}?build={build}")}));
        }
    }
    if let Some(l) = c.get("loaded_libs") {
        for (n, id) in l["libraries"].as_object().into_iter().flatten() {
            comps.push(json!({"type": "library", "bom-ref": format!("so:{n}"), "name": n,
                "properties": [prop("rbom:identity", id.as_str().unwrap_or("")), prop("rbom:path", l["locations"][n].as_str().unwrap_or(""))]}));
        }
    }
    if let Some(p) = c.get("program") {
        let mut v =
            json!({"type": "application", "bom-ref": "program", "name": p["name"].as_str().unwrap_or("program")});
        if let Some(h) = p["sha256"].as_str() {
            v["hashes"] = json!([{"alg": "SHA-256", "content": h}]);
        }
        comps.push(v);
    }

    // Everything else, losslessly, as namespaced properties.
    let mut flat = BTreeMap::new();
    for (kind, v) in c {
        if !matches!(kind.as_str(), "loaded_libs") {
            flatten(kind, v, &mut flat);
        }
    }
    let props: Vec<Value> = flat
        .into_iter()
        .filter(|(k, _)| {
            !k.starts_with("machine.cpu.flags[")
                && !k.starts_with("python.packages.")
                && !k.starts_with("python.conda.")
        })
        .map(|(k, v)| prop(format!("rbom:{k}"), v))
        .collect();

    let r = &b.run;
    let mut run_props: Vec<Value> = r.slurm.iter().map(|(k, v)| prop(format!("rbom:slurm:{k}"), v.as_str())).collect();
    run_props.extend(r.resources.iter().map(|(k, v)| prop(format!("rbom:resources:{k}"), v.as_str())));
    run_props.push(prop("rbom:host", r.host.as_str()));
    run_props.push(prop("rbom:run_id", r.run_id.as_str()));
    if !r.command.is_empty() {
        run_props.push(prop("rbom:command", r.command.join(" ")));
    }
    if let Some(o) = &b.outcome {
        run_props.push(prop("rbom:exit_code", o.exit_code.map(|c| c.to_string()).unwrap_or_default()));
        run_props.push(prop("rbom:wall_seconds", format!("{:.3}", o.wall_seconds)));
    }
    let name =
        r.label.clone().unwrap_or_else(|| if r.command.is_empty() { r.run_id.clone() } else { r.command.join(" ") });
    json!({
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": format!("urn:uuid:{}", uuid_from(&r.run_id)),
        "version": 1,
        "metadata": {
            "timestamp": r.started_at,
            "tools": {"components": [{"type": "application", "name": "rbom", "version": r.rbom_version}]},
            "component": {"type": "application", "bom-ref": "run", "name": name, "properties": run_props}
        },
        "components": comps,
        "properties": props,
    })
}

/// A bundle built from in-memory components (tests).
#[cfg(test)]
pub fn bundle_from_components(run: crate::model::RunRecord, comps: Vec<crate::model::Component>) -> Bundle {
    let components = comps.into_iter().map(|c| (c.hash(), c)).collect();
    Bundle { rbom_bundle: 1, run, outcome: None, components }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Component, RunRecord};

    #[test]
    fn cyclonedx_has_required_fields() {
        let comps = vec![
            Component {
                kind: "os".into(),
                data: json!({"os": "linux", "distro": "rocky", "distro_version": "9.3", "glibc": "2.34"}),
            },
            Component { kind: "python".into(), data: json!({"packages": {"numpy": "1.26.4"}}) },
        ];
        let mut run = RunRecord { run_id: "r1".into(), ..Default::default() };
        for c in &comps {
            run.components.insert(c.kind.clone(), c.hash());
        }
        let doc = cyclonedx(&bundle_from_components(run, comps));
        assert_eq!(doc["bomFormat"], "CycloneDX");
        assert_eq!(doc["serialNumber"].as_str().unwrap().len(), "urn:uuid:".len() + 36);
        let purls: Vec<&str> =
            doc["components"].as_array().unwrap().iter().filter_map(|c| c["purl"].as_str()).collect();
        assert_eq!(purls, vec!["pkg:pypi/numpy@1.26.4"]);
    }
}
