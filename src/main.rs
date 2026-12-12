//! rbom — Research Bill of Materials.

mod collect;
mod diff;
mod export;
mod model;
mod run;
mod store;
mod util;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use collect::libs;
use diff::Severity;
use model::{Bundle, Component, FileDigest, Outcome, RunRecord, SCHEMA};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};
use store::Store;

#[derive(Parser)]
#[command(
    name = "rbom",
    version,
    about = "Research Bill of Materials: record the computing environment of every job, and find what differs."
)]
struct Cli {
    /// Store directory [default: $RBOM_STORE, else nearest .rbom above the cwd or $SLURM_SUBMIT_DIR, else ./.rbom]
    #[arg(long, global = true)]
    store: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Args, Clone)]
struct CaptureOpts {
    /// Free-text label for this run (experiment name, config ...)
    #[arg(long)]
    label: Option<String>,
    /// Hash these input files/directories into the record (repeatable)
    #[arg(long = "input", value_name = "PATH")]
    inputs: Vec<PathBuf>,
    /// Compile and run the floating-point probe with this compiler command, e.g. "gcc -O3 -march=native" (repeatable)
    #[arg(long = "probe-cc", value_name = "SPEC")]
    probe_cc: Vec<String>,
    /// Also run slower probes (nvidia-smi)
    #[arg(long)]
    deep: bool,
    /// Skip `git diff HEAD` (dirty-tree detection)
    #[arg(long)]
    no_git_dirty: bool,
    /// Record this extra environment variable verbatim (repeatable)
    #[arg(long = "env", value_name = "NAME")]
    extra_env: Vec<String>,
    /// Component kinds to skip, comma separated (machine,gpu,os,numeric,toolchain,python,env,git,job_script,cc_probe)
    #[arg(long, value_delimiter = ',')]
    skip: Vec<String>,
    /// Fail (non-zero exit) if recording fails. Default: warn and never break the job.
    #[arg(long)]
    strict: bool,
}

impl CaptureOpts {
    fn collect_opts(&self) -> collect::Options {
        collect::Options {
            deep: self.deep,
            probe_cc: self.probe_cc.clone(),
            git_dirty: !self.no_git_dirty,
            extra_env: self.extra_env.clone(),
            skip: self.skip.clone(),
        }
    }
}

#[derive(Args)]
struct DiffOpts {
    /// Hide differences below this severity (info, low, medium, high, critical)
    #[arg(long, default_value = "low", value_parser = parse_sev)]
    min_severity: Severity,
    /// Exit with status 3 if any difference is at or above this severity
    #[arg(long, value_parser = parse_sev)]
    fail_on: Option<Severity>,
    /// Show every difference instead of the first 12 per group
    #[arg(long)]
    all: bool,
    /// Machine-readable output
    #[arg(long)]
    json: bool,
}

fn parse_sev(s: &str) -> Result<Severity, String> {
    Severity::parse(s).ok_or_else(|| format!("unknown severity {s:?}"))
}

#[derive(Subcommand)]
enum Cmd {
    /// Create an empty store
    Init,
    /// Record the current environment (put one line in your sbatch script)
    Record {
        #[command(flatten)]
        capture: CaptureOpts,
        /// Print `export RBOM_RUN_ID=...` for use as a SLURM TaskProlog
        #[arg(long)]
        taskprolog: bool,
        #[arg(long, short)]
        quiet: bool,
    },
    /// Record the environment, run a command, then record its outcome and the libraries it loaded
    Run {
        #[command(flatten)]
        capture: CaptureOpts,
        /// Hash these output files/directories after the command finishes (repeatable)
        #[arg(long = "output", value_name = "PATH")]
        outputs: Vec<PathBuf>,
        /// Do not sample loaded shared libraries
        #[arg(long)]
        no_libs: bool,
        #[arg(required = true, last = true)]
        command: Vec<String>,
    },
    /// List recorded runs
    Log {
        /// Only runs of this SLURM job (or array job) id
        #[arg(long)]
        job: Option<String>,
        /// Show at most N most recent runs
        #[arg(short = 'n', default_value_t = 30)]
        n: usize,
        #[arg(long)]
        json: bool,
    },
    /// Summarize one run (id, unique prefix, `latest`, `latest~N`, or bundle file)
    Show { run: String },
    /// Export a run as a self-contained bundle or CycloneDX SBOM
    Export {
        run: String,
        #[arg(long, default_value = "bundle", value_parser = ["bundle", "cyclonedx"])]
        format: String,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Compare two runs or bundle files, ranked by replication risk
    Diff {
        a: String,
        b: String,
        #[command(flatten)]
        opts: DiffOpts,
    },
    /// Compare THIS machine against a recorded run or a bundle (e.g. from a paper)
    Check {
        /// Reference run or bundle file [default: latest]
        #[arg(long, default_value = "latest")]
        against: String,
        /// Also probe these compilers on this machine (use the same specs as the reference)
        #[arg(long = "probe-cc", value_name = "SPEC")]
        probe_cc: Vec<String>,
        #[command(flatten)]
        opts: DiffOpts,
    },
    /// Merge loose files into one compressed pack (saves space and inodes)
    Pack,
    /// Store size and de-duplication statistics
    Stats,
    /// Run the floating-point compiler probe and print what it finds
    ProbeCc {
        /// Compiler commands, e.g. "gcc -O2" "gcc -O3 -march=native -ffast-math"
        #[arg(required = true)]
        specs: Vec<String>,
    },
}

fn main() {
    let cli = Cli::parse();
    match dispatch(cli) {
        Ok(code) => std::process::exit(code),
        Err(e) => {
            eprintln!("rbom: error: {e:#}");
            std::process::exit(1);
        }
    }
}

fn open_store(explicit: &Option<PathBuf>) -> Result<Store> {
    let root = Store::locate(explicit.as_deref());
    Store::open(&root).with_context(|| "no rbom store here; run `rbom init` or `rbom record` first")
}

fn dispatch(cli: Cli) -> Result<i32> {
    match cli.cmd {
        Cmd::Init => {
            let root = Store::locate(cli.store.as_deref());
            Store::init(&root)?;
            println!("initialized rbom store in {}", root.display());
            Ok(0)
        }
        Cmd::Record { capture, taskprolog, quiet } => {
            match Store::init(&Store::locate(cli.store.as_deref())).and_then(|s| record(&s, &capture, vec![])) {
                Ok(rec) => {
                    if taskprolog {
                        println!("export RBOM_RUN_ID={}", rec.run_id);
                    } else {
                        println!("{}", rec.run_id);
                    }
                    if !quiet && !taskprolog {
                        eprintln!("rbom: recorded {} components in {} ms", rec.components.len(), rec.collect_ms);
                    }
                    Ok(0)
                }
                Err(e) if !capture.strict => {
                    eprintln!("rbom: warning: environment not recorded: {e:#}");
                    Ok(0)
                }
                Err(e) => Err(e),
            }
        }
        Cmd::Run { capture, outputs, no_libs, command } => cmd_run(&cli.store, &capture, &outputs, no_libs, command),
        Cmd::Log { job, n, json } => cmd_log(&open_store(&cli.store)?, job, n, json),
        Cmd::Show { run } => {
            let b = load_ref(&cli.store, &run)?;
            print!("{}", summarize(&b));
            Ok(0)
        }
        Cmd::Export { run, format, output } => {
            let b = load_ref(&cli.store, &run)?;
            let doc = if format == "cyclonedx" { export::cyclonedx(&b) } else { serde_json::to_value(&b)? };
            let text = serde_json::to_string_pretty(&doc)? + "\n";
            match output {
                Some(p) => std::fs::write(&p, text).with_context(|| format!("writing {}", p.display()))?,
                None => print!("{text}"),
            }
            Ok(0)
        }
        Cmd::Diff { a, b, opts } => {
            let (a, b) = (load_ref(&cli.store, &a)?, load_ref(&cli.store, &b)?);
            report(&diff::diff(&a.snapshot(), &b.snapshot()), &opts)
        }
        Cmd::Check { against, probe_cc, opts } => {
            let reference = load_ref(&cli.store, &against)?;
            let store = open_store(&cli.store).ok();
            let mut copts = collect::Options { git_dirty: true, probe_cc, ..Default::default() };
            if copts.probe_cc.is_empty() {
                // Re-run the same compiler probes the reference recorded, if any.
                if let Some(Component { data, .. }) = reference.components.values().find(|c| c.kind == "cc_probe") {
                    copts.probe_cc = data.as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default();
                }
            }
            let col = collect::collect(&copts, store.as_ref());
            let mut here =
                model::Snapshot { name: "this machine".into(), host: util::hostname(), components: col.components };
            if !reference.snapshot().components.contains_key("job_script") {
                here.components.remove("job_script");
            }
            let opts = DiffOpts { fail_on: opts.fail_on.or(Some(Severity::High)), ..opts };
            report(&diff::diff(&reference.snapshot(), &here), &opts)
        }
        Cmd::Pack => {
            let s = open_store(&cli.store)?;
            match s.pack()? {
                Some((objs, runs, bytes)) => {
                    println!("packed {runs} runs and {objs} unique components into {bytes} bytes")
                }
                None => println!("another process is packing this store; skipped"),
            }
            Ok(0)
        }
        Cmd::Stats => {
            let store = open_store(&cli.store)?;
            let s = store.stats()?;
            println!("store:               {}", store.root().display());
            println!("runs:                {} ({} with outcome)", s.runs, s.outcomes);
            println!("unique components:   {}", s.objects);
            for (k, n) in &s.objects_by_kind {
                println!("  {k:<18} {n}");
            }
            println!("loose files / packs: {} / {}", s.loose_files, s.packs);
            println!("on disk:             {}", human(s.disk_bytes));
            println!(
                "without dedup:       {} (uncompressed, every run storing its full environment)",
                human(s.logical_bytes)
            );
            if s.disk_bytes > 0 {
                println!("savings:             {:.1}x", s.logical_bytes as f64 / s.disk_bytes as f64);
            }
            Ok(0)
        }
        Cmd::ProbeCc { specs } => {
            let store = Store::open(&Store::locate(cli.store.as_deref())).ok();
            let cpu = collect::machine::collect()["cpu"]["model_name"].as_str().unwrap_or("unknown-cpu").to_string();
            let v = collect::ccprobe::collect(&specs, store.as_ref(), &cpu);
            println!("{}", serde_json::to_string_pretty(&v)?);
            Ok(0)
        }
    }
}

/// Collect, store components, write the start record.
fn record(store: &Store, capture: &CaptureOpts, command: Vec<String>) -> Result<RunRecord> {
    let t0 = Instant::now();
    let col = collect::collect(&capture.collect_opts(), Some(store));
    let mut components = BTreeMap::new();
    for (kind, data) in col.components {
        let h = store.put(&Component { kind: kind.clone(), data })?;
        components.insert(kind, h);
    }
    if let Some(p) = command.first().and_then(|c| libs::program(c, Some(store))) {
        components.insert("program".into(), store.put(&Component { kind: "program".into(), data: p })?);
    }
    let mut inputs = Vec::new();
    for p in &capture.inputs {
        inputs.extend(digest(p)?);
    }
    // Script arguments (`python train.py`, `Rscript fit.R`): hash small regular files automatically.
    for a in command.iter().skip(1).take(16) {
        let p = Path::new(a);
        if std::fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() < (16 << 20)) {
            inputs.extend(digest(p)?);
        }
    }
    let host = util::hostname();
    let cwd = std::env::current_dir().map(|p| util::tilde_path(&p)).unwrap_or_default();
    let rec = RunRecord {
        schema: SCHEMA,
        run_id: util::new_run_id(&host),
        started_at: util::rfc3339(SystemTime::now()),
        host,
        cwd,
        label: capture.label.clone(),
        command: command.iter().map(|a| util::tilde(a)).collect(),
        slurm: col.slurm,
        resources: col.resources,
        components,
        inputs,
        rbom_version: env!("CARGO_PKG_VERSION").into(),
        collect_ms: t0.elapsed().as_millis() as u64,
    };
    store.write_run(&rec)?;
    autopack(store);
    Ok(rec)
}

/// Keep the loose-file count bounded on busy stores. Opportunistic: if
/// another job is already packing, skip silently.
fn autopack(store: &Store) {
    let threshold: usize = std::env::var("RBOM_AUTOPACK").ok().and_then(|v| v.parse().ok()).unwrap_or(2000);
    if threshold > 0 && store.loose_run_count() > threshold {
        if let Err(e) = store.pack() {
            eprintln!("rbom: warning: auto-pack failed: {e:#}");
        }
    }
}

fn digest(p: &Path) -> Result<Vec<FileDigest>> {
    let md = std::fs::metadata(p).with_context(|| format!("cannot read {}", p.display()))?;
    if md.is_file() {
        return Ok(vec![FileDigest { path: util::tilde_path(p), size: md.len(), sha256: util::sha256_file(p)? }]);
    }
    let mut out = Vec::new();
    let mut stack = vec![p.to_path_buf()];
    while let Some(d) = stack.pop() {
        let mut entries: Vec<_> = std::fs::read_dir(&d)?.flatten().map(|e| e.path()).collect();
        entries.sort();
        for e in entries {
            if e.is_dir() {
                stack.push(e);
            } else if let Ok(m) = std::fs::metadata(&e) {
                out.push(FileDigest { path: util::tilde_path(&e), size: m.len(), sha256: util::sha256_file(&e)? });
                if out.len() >= 10_000 {
                    bail!("{} has more than 10000 files; pass specific files instead", p.display());
                }
            }
        }
    }
    Ok(out)
}

fn cmd_run(
    store_arg: &Option<PathBuf>,
    capture: &CaptureOpts,
    outputs: &[PathBuf],
    no_libs: bool,
    command: Vec<String>,
) -> Result<i32> {
    let store = Store::init(&Store::locate(store_arg.as_deref()));
    let rec =
        match store.as_ref().map_err(|e| anyhow::anyhow!("{e:#}")).and_then(|s| record(s, capture, command.clone())) {
            Ok(r) => Some(r),
            Err(e) if !capture.strict => {
                eprintln!("rbom: warning: environment not recorded, running anyway: {e:#}");
                None
            }
            Err(e) => return Err(e),
        };
    let env: Vec<(String, String)> = rec.iter().map(|r| ("RBOM_RUN_ID".to_string(), r.run_id.clone())).collect();
    let res = run::run(&command, &env, !no_libs)?;
    if let (Some(rec), Ok(store)) = (&rec, &store) {
        let finish = || -> Result<()> {
            let mut out = Outcome {
                run_id: rec.run_id.clone(),
                finished_at: util::rfc3339(SystemTime::now()),
                exit_code: res.exit_code,
                signal: res.signal,
                wall_seconds: res.wall_seconds,
                max_rss_kib: res.max_rss_kib,
                user_cpu_seconds: res.user_cpu_seconds,
                sys_cpu_seconds: res.sys_cpu_seconds,
                ..Default::default()
            };
            if !res.sampler.is_empty() {
                let c = Component { kind: "loaded_libs".into(), data: res.sampler.component() };
                out.components.insert("loaded_libs".into(), store.put(&c)?);
            }
            for p in outputs {
                match digest(p) {
                    Ok(d) => out.outputs.extend(d),
                    Err(e) => eprintln!("rbom: warning: output not hashed: {e:#}"),
                }
            }
            store.write_outcome(&out)
        };
        if let Err(e) = finish() {
            eprintln!("rbom: warning: outcome not recorded: {e:#}");
        }
    }
    Ok(res.shell_status())
}

fn cmd_log(store: &Store, job: Option<String>, n: usize, json: bool) -> Result<i32> {
    let runs: Vec<store::Run> = store
        .runs()?
        .into_iter()
        .filter(|r| {
            job.as_ref().map_or(true, |j| {
                r.record.slurm.get("SLURM_JOB_ID") == Some(j) || r.record.slurm.get("SLURM_ARRAY_JOB_ID") == Some(j)
            })
        })
        .collect();
    let start = runs.len().saturating_sub(n);
    if json {
        let v: Vec<_> =
            runs[start..].iter().map(|r| serde_json::json!({"run": r.record, "outcome": r.outcome})).collect();
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(0);
    }
    println!("{:<27} {:<20} {:<16} {:<14} {:<9} WHAT", "RUN", "STARTED (UTC)", "HOST", "JOB", "STATUS");
    for r in &runs[start..] {
        let rec = &r.record;
        let job = match (
            rec.slurm.get("SLURM_ARRAY_JOB_ID"),
            rec.slurm.get("SLURM_ARRAY_TASK_ID"),
            rec.slurm.get("SLURM_JOB_ID"),
        ) {
            (Some(a), Some(t), _) => format!("{a}_{t}"),
            (_, _, Some(j)) => j.clone(),
            _ => "-".into(),
        };
        let status = match &r.outcome {
            Some(Outcome { exit_code: Some(c), .. }) => format!("exit {c}"),
            Some(Outcome { signal: Some(s), .. }) => format!("signal {s}"),
            Some(_) => "done".into(),
            None if rec.command.is_empty() => "-".into(),
            None => "no-end".into(),
        };
        let what = rec.label.clone().unwrap_or_else(|| rec.command.join(" "));
        let started = rec.started_at.get(..19).unwrap_or(&rec.started_at).replace('T', " ");
        println!(
            "{:<27} {:<20} {:<16} {:<14} {:<9} {}",
            rec.run_id,
            started,
            trunc(&rec.host, 16),
            job,
            status,
            trunc(&what, 60)
        );
    }
    Ok(0)
}

fn trunc(s: &str, n: usize) -> String {
    if s.chars().count() > n {
        format!("{}…", s.chars().take(n - 1).collect::<String>())
    } else {
        s.to_string()
    }
}

/// A run id / prefix / `latest` in the store, or a path to a bundle file.
fn load_ref(store_arg: &Option<PathBuf>, spec: &str) -> Result<Bundle> {
    let p = Path::new(spec);
    if p.is_file() {
        return export::load_bundle(p);
    }
    let store = open_store(store_arg)?;
    let run = store.resolve(spec)?;
    export::bundle(&store, &run)
}

fn report(r: &diff::Report, opts: &DiffOpts) -> Result<i32> {
    if opts.json {
        println!("{}", serde_json::to_string_pretty(r)?);
    } else {
        print!("{}", diff::render(r, opts.min_severity, if opts.all { usize::MAX } else { 12 }));
    }
    Ok(match (opts.fail_on, r.max_severity()) {
        (Some(t), Some(m)) if m >= t => 3,
        _ => 0,
    })
}

fn human(b: u64) -> String {
    let units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1024.0 && i < units.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else {
        format!("{v:.1} {}", units[i])
    }
}

fn summarize(b: &Bundle) -> String {
    let s = b.snapshot();
    let c = &s.components;
    let g = |k: &str, p: &str| c.get(k).and_then(|v| v.pointer(p)).and_then(|v| v.as_str()).unwrap_or("-").to_string();
    let r = &b.run;
    let mut out =
        format!("run        {}\nstarted    {}\nhost       {}\ncwd        {}\n", r.run_id, r.started_at, r.host, r.cwd);
    if let Some(l) = &r.label {
        out += &format!("label      {l}\n");
    }
    if !r.command.is_empty() {
        out += &format!("command    {}\n", r.command.join(" "));
    }
    for (k, v) in &r.slurm {
        out += &format!("slurm      {k}={v}\n");
    }
    if let Some(o) = &b.outcome {
        out += &format!(
            "outcome    exit={} signal={} wall={:.1}s maxrss={} KiB\n",
            o.exit_code.map_or("-".into(), |c| c.to_string()),
            o.signal.map_or("-".into(), |c| c.to_string()),
            o.wall_seconds,
            o.max_rss_kib.map_or("-".into(), |c| c.to_string())
        );
    }
    out += &format!("cpu        {} ({})\n", g("machine", "/cpu/model_name"), g("machine", "/arch"));
    if let Some(isa) = c.get("machine").and_then(|m| m["cpu"]["isa"].as_array()) {
        let v: Vec<&str> = isa.iter().filter_map(|x| x.as_str()).collect();
        out += &format!("isa        {}\n", v.join(" "));
    }
    let distro = if g("os", "/distro") == "-" { g("os", "/os") } else { g("os", "/distro") };
    out += &format!(
        "os         {} {} kernel={} glibc={}\n",
        distro,
        g("os", "/distro_version"),
        g("os", "/kernel"),
        g("os", "/glibc")
    );
    if let Some(gpu) = c.get("gpu") {
        out += &format!("gpu        {}\n", gpu);
    }
    if let Some(t) = c.get("toolchain").and_then(|t| t["compilers"].as_object()) {
        for (n, v) in t {
            out += &format!("compiler   {n:<10} {}\n", v["version"].as_str().unwrap_or("-"));
        }
    }
    if let Some(p) = c.get("python") {
        let n = p["packages"].as_object().map_or(0, |m| m.len());
        out += &format!("python     {} ({n} packages)\n", p["python_version"].as_str().unwrap_or("-"));
    }
    if let Some(l) = c.get("loaded_libs").and_then(|l| l["libraries"].as_object()) {
        out += &format!("libraries  {} shared objects loaded at run time\n", l.len());
    }
    out += &format!("components {}\n", r.components.keys().cloned().collect::<Vec<_>>().join(", "));
    out
}
