# rbom — a Research Bill of Materials

[![CI](https://github.com/SwaragThaikkandi/rbom/actions/workflows/ci.yml/badge.svg)](https://github.com/SwaragThaikkandi/rbom/actions/workflows/ci.yml)

**An SBOM for computational results.** `rbom` records the hardware and software
environment of every job you run — CPU instruction sets, compilers and how they
treat floating point, the math library's actual numerical behaviour, loaded
BLAS/CUDA libraries, Python/conda packages, modules, environment variables,
SLURM allocation — into a deduplicated store that grows by about half a
kilobyte per job. Later, anyone can compare their machine against that record
and get a ranked list of what is likely to change the numbers.

Illustrative output:

```text
$ rbom check --against paper-fig3.rbom.json
A: 20261211T101112Z-3f9a1c0b2e (node017)
B: this machine (my-laptop)

CRITICAL  The compiler fuses a*b+c into a single FMA instruction (one rounding instead of two). ...
          cc_probe.gcc -O3 -march=native.fp_contract   0  ->  1

CRITICAL  The system math library returns different bits for this function on identical inputs; ...
          numeric.libm.exp                             9f3c0d1e4a7b2c55  ->  1a2b77e0c3d4f6a8
          numeric.libm.pow                             0c4e1f8a9b3d2e67  ->  77d1a0b2c3e4f5a6

HIGH      Thread count changes parallel reduction order, hence rounding.
          env.vars.OMP_NUM_THREADS                     32  ->  8

summary: 3 critical, 1 high, 2 medium, 4 low, 6 info; identical: [python, toolchain]
```

## Why

Software Bills of Materials list *what is installed*. Replication fails on
things an SBOM does not capture: a laptop where FMA is baseline (AArch64) and
GCC silently contracts `a*b+c`, a cluster node whose glibc picks a different
`exp()` code path, `-ffast-math` flushing subnormals to zero, a BLAS that
dispatches AVX-512 kernels on one partition and AVX2 on another, a different
`OMP_NUM_THREADS` reordering a reduction. `rbom` measures these directly and
ranks them.

## Install

```bash
cargo install --path .                      # or: cargo build --release
# Portable static binary for clusters with old glibc:
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl
```

Prefer the default `*-linux-gnu` build when you can: the libm fingerprint
measures the math library rbom is linked against, which for a gnu build is the
node's own glibc. (A musl build fingerprints musl; `diff` knows not to compare
the two.)

## Use with SLURM

One line in your batch script:

```bash
#SBATCH ...
export RBOM_STORE=$SLURM_SUBMIT_DIR/.rbom
rbom record --label "baseline"   # <100 ms after the first run; never fails the job
```

Or wrap the job step to also capture the outcome:

```bash
srun rbom run --label "sweep" --probe-cc "gcc -O3 -march=native" \
     --output results/ -- ./simulate --config params.yaml
```

`rbom run` additionally records exit status, wall time, peak RSS, CPU time,
SHA-256 of outputs and of the program, and **the shared libraries the process
tree actually mapped** (including everything loaded via `dlopen`: BLAS, MKL,
cuBLAS, cuDNN ...), identified by ELF build-id. The child sees `$RBOM_RUN_ID`.
`SIGTERM`/`SIGUSR1`/`SIGUSR2` are forwarded, so `--signal` and `scancel`
behave as usual. If the job is killed hard, the start record is already saved.

More: [examples/slurm/](examples/slurm/) — a single job, a 1000-task array, and
a `TaskProlog` script for administrators who want cluster-wide recording.

## Commands

| command | what it does |
|---|---|
| `rbom record` | capture the environment, print the run id |
| `rbom run -- CMD...` | capture, run `CMD`, capture outcome + loaded libraries |
| `rbom log [--job ID]` | list runs (job/array ids, status, label) |
| `rbom show RUN` | human summary of one run |
| `rbom diff A B` | compare two runs or bundle files, ranked by risk |
| `rbom check --against REF` | compare *this machine* with a run or bundle; exits 3 at `--fail-on` (default `high`) |
| `rbom export RUN [--format cyclonedx]` | self-contained bundle (attach it to a paper) or CycloneDX 1.5 SBOM |
| `rbom probe-cc "gcc -O3 -march=native"` | compile & run the floating-point probe, print findings |
| `rbom pack` / `rbom stats` | compact the store / show dedup savings |

`RUN` is a run id, a unique prefix, `latest`, `latest~N`, or a path to a bundle.
`diff`/`check` take `--min-severity`, `--fail-on`, `--json`, `--all`.

## What is captured

| component | contents | cost |
|---|---|---|
| `machine` | arch, CPU model/family/stepping/microcode, normalized ISA list (`fma`, `avx2`, `avx512*`, `sve` ...), raw flags, caches, sockets/cores, NUMA nodes, RAM | `/proc`, `/sys`, CPUID |
| `gpu` | NVIDIA driver + models (from `/proc/driver/nvidia`), AMD models + ROCm; `--deep` adds compute capability via `nvidia-smi` | file reads |
| `os` | distro, kernel, glibc version, libc flavour, container runtime/image | file reads |
| `numeric` | **libm fingerprint**: 17 functions × 272 inputs, hash of the exact output bits per function | ~1 ms |
| `toolchain` | every compiler on `PATH` + `$CC/$CXX/$FC`: version and the predefined macros that decide FP codegen (`__FMA__`, `__FLT_EVAL_METHOD__`, `__FAST_MATH__`, vector ISA ...); CUDA toolkit | cached per compiler binary |
| `cc_probe` | (`--probe-cc`) compiles a C probe with *your flags* and observes FMA contraction, excess precision, flush-to-zero, reassociated sums, NaN folding, libm-from-C hash | cached per compiler+flags+CPU |
| `python` | effective package versions from `*.dist-info` listings (no interpreter start), conda packages **with build strings** (MKL vs OpenBLAS) | directory listings |
| `env` | allow-listed variables only: `OMP_*`, `MKL_*` (incl. `MKL_CBWR`), `OPENBLAS_*`, `CUDA_*`, `CUBLAS_*`, `NVIDIA_TF32_OVERRIDE`, `*FLAGS`, `CC`, `LD_*`, `PYTHONHASHSEED`, locale, loaded modules ... | — |
| `git` | commit, branch, origin URL (credentials stripped), dirty flag + hash of the uncommitted diff | one `git diff` (5 s cap) |
| `job_script` | the batch script slurmd is executing, its `#SBATCH` directives and setup lines (`module load`, `export` ...) | `/proc` walk |
| `program`, `loaded_libs` | (`rbom run`) program SHA-256/build-id; libraries mapped at run time | sampled at 0.05, 0.2, 1, 3, 10, 30, 90 s, then every 5 min |

Per run (not deduplicated): SLURM job/array/step ids, partition, node list,
CPUs/GPUs requested; the CPUs and cgroup memory actually allowed; visible GPUs;
`--input` file hashes (and script arguments like `train.py` automatically).

**Privacy:** your home directory is replaced by `~` everywhere; variables whose
names look like secrets (`*TOKEN*`, `*SECRET*`, `*PASSWORD*`, `*_KEY` ...) are
never recorded; git remotes lose embedded credentials. Review a bundle before
publishing it.

## How storage stays small

Each component is serialized canonically and stored once under its SHA-256. A
run record is just the job metadata plus a map `kind → hash`: the
*combination* of components in effect. 1000 array tasks on identical nodes
store each component once and add ~0.5 KiB each. Measured on this repo's
smoke test: 204 runs = 1.1 MiB of raw environment data, 8.8 KiB on disk after
`rbom pack` (133×).

```text
.rbom/
  objects/ab/cdef...      loose components (deflate)
  runs/<id>.json          loose run records; <id>.out.json = outcome
  packs/pack-*.pack|.idx  everything merged into one compressed stream
  cache/                  compiler/probe/program results keyed by file identity
```

Designed for shared cluster filesystems (NFS/Lustre/GPFS): no file locking is
needed for correctness. Every write is staged and published with an atomic
`rename`; objects are content-addressed, run ids are globally unique; `pack`
writes the new pack before deleting anything, and readers de-duplicate. Packing
runs automatically when loose run files exceed `$RBOM_AUTOPACK` (default 2000),
guarded by an advisory lock so only one job of an array does it.

## Severity rules

Every difference is classified by the first matching rule in
[`src/diff.rs`](src/diff.rs) (`RULES`), e.g.

* **critical** — libm bits, FMA contraction/flush-to-zero/reassociation in the
  probe, ISA `fma`, `MKL_CBWR`, TF32 toggles, a different BLAS/libm/cuDNN
  loaded, different git commit
* **high** — compiler versions, AVX2/AVX-512, thread counts, glibc, GPU model
  and driver, numpy/scipy/torch/jax versions, loaded modules, dirty tree
* **medium/low/info** — other packages, CPU model, kernel, paths, `#SBATCH` lines

Pull requests that refine these rules with evidence are very welcome.

## Status and roadmap

v0.1. Linux is the primary target (all collectors); macOS and Windows record
CPU/ISA, compilers, libm fingerprint, env, Python, git — enough to compare a
laptop against a cluster node. Ideas: SPANK plugin, R/Julia package
collectors, Spack spec hashes, MPI library identity, `rbom merge` for
combining stores, signed bundles.

## License

MIT
