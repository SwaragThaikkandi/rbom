//! `rbom run -- <command>`: run a job step under observation.
//!
//! The child inherits stdio and environment untouched. A waiter thread blocks
//! in `wait4` (exact exit status + rusage of the child tree), while the main
//! thread wakes on a back-off schedule to sample loaded libraries. No polling:
//! the main thread sleeps in `recv_timeout` and wakes immediately on exit.
//!
//! Signals: SIGTERM/SIGHUP/SIGUSR1/SIGUSR2 sent to rbom are forwarded to the
//! child (SLURM's `--signal` and `scancel -s` reach the job). SIGINT/SIGQUIT
//! are ignored by rbom because the terminal already delivers them to the
//! whole foreground process group, child included.

use crate::collect::libs::Sampler;
use anyhow::{Context, Result};
use std::process::Command;
use std::sync::mpsc;
use std::time::{Duration, Instant};

pub struct RunResult {
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub wall_seconds: f64,
    pub max_rss_kib: Option<u64>,
    pub user_cpu_seconds: Option<f64>,
    pub sys_cpu_seconds: Option<f64>,
    pub sampler: Sampler,
}

impl RunResult {
    /// Shell convention: exit code, or 128 + signal number.
    pub fn shell_status(&self) -> i32 {
        match (self.exit_code, self.signal) {
            (Some(c), _) => c,
            (None, Some(s)) => 128 + s,
            _ => 1,
        }
    }
}

/// Seconds after start at which loaded libraries are sampled; then every 5 min.
const SCHEDULE: &[f64] = &[0.05, 0.2, 1.0, 3.0, 10.0, 30.0, 90.0];

fn next_sample(i: usize) -> Duration {
    let s = SCHEDULE.get(i).copied().unwrap_or_else(|| 90.0 + 300.0 * (i + 1 - SCHEDULE.len()) as f64);
    Duration::from_secs_f64(s)
}

pub fn run(cmd: &[String], env: &[(String, String)], sample_libs: bool) -> Result<RunResult> {
    let start = Instant::now();
    let child = Command::new(&cmd[0])
        .args(&cmd[1..])
        .envs(env.iter().map(|(k, v)| (k, v)))
        .spawn()
        .with_context(|| format!("cannot start {:?}", cmd[0]))?;
    let pid = child.id();
    let rx = imp::wait_in_background(child);
    let mut sampler = Sampler::default();
    let mut i = 0;
    let status = loop {
        let wait = next_sample(i).saturating_sub(start.elapsed());
        match rx.recv_timeout(wait) {
            Ok(st) => break st,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if sample_libs {
                    sampler.sample(pid);
                }
                i += 1;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => anyhow::bail!("lost track of child process {pid}"),
        }
    };
    Ok(RunResult {
        exit_code: status.exit_code,
        signal: status.signal,
        wall_seconds: start.elapsed().as_secs_f64(),
        max_rss_kib: status.max_rss_kib,
        user_cpu_seconds: status.utime,
        sys_cpu_seconds: status.stime,
        sampler,
    })
}

#[derive(Default)]
struct Status {
    exit_code: Option<i32>,
    signal: Option<i32>,
    max_rss_kib: Option<u64>,
    utime: Option<f64>,
    stime: Option<f64>,
}

#[cfg(unix)]
mod imp {
    use super::Status;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::mpsc;

    static CHILD: AtomicI32 = AtomicI32::new(0);

    extern "C" fn forward(sig: libc::c_int) {
        let pid = CHILD.load(Ordering::Relaxed);
        if pid > 0 {
            // SAFETY: kill(2) is async-signal-safe.
            unsafe {
                libc::kill(pid, sig);
            }
        }
    }

    fn install_handlers(pid: i32) {
        CHILD.store(pid, Ordering::Relaxed);
        // SAFETY: plain sigaction setup with a handler that only calls kill().
        unsafe {
            for sig in [libc::SIGTERM, libc::SIGHUP, libc::SIGUSR1, libc::SIGUSR2] {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = forward as extern "C" fn(libc::c_int) as usize;
                libc::sigemptyset(&mut sa.sa_mask);
                sa.sa_flags = libc::SA_RESTART;
                libc::sigaction(sig, &sa, std::ptr::null_mut());
            }
            libc::signal(libc::SIGINT, libc::SIG_IGN);
            libc::signal(libc::SIGQUIT, libc::SIG_IGN);
        }
    }

    fn secs(tv: libc::timeval) -> f64 {
        tv.tv_sec as f64 + tv.tv_usec as f64 / 1e6
    }

    pub(super) fn wait_in_background(child: std::process::Child) -> mpsc::Receiver<Status> {
        let pid = child.id() as libc::pid_t;
        // The std handle is never waited on; wait4 below reaps the child.
        std::mem::forget(child);
        install_handlers(pid);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut status: libc::c_int = 0;
            // SAFETY: zeroed rusage is a valid out-parameter.
            let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
            let r = loop {
                // SAFETY: valid pointers to locals; pid is our own child.
                let r = unsafe { libc::wait4(pid, &mut status, 0, &mut ru) };
                if r == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                break r;
            };
            let mut st = Status::default();
            if r == pid {
                if libc::WIFEXITED(status) {
                    st.exit_code = Some(libc::WEXITSTATUS(status));
                } else if libc::WIFSIGNALED(status) {
                    st.signal = Some(libc::WTERMSIG(status));
                }
                // ru_maxrss is KiB on Linux, bytes on macOS.
                let rss = ru.ru_maxrss as u64;
                st.max_rss_kib = Some(if cfg!(target_os = "macos") { rss / 1024 } else { rss });
                st.utime = Some(secs(ru.ru_utime));
                st.stime = Some(secs(ru.ru_stime));
            }
            let _ = tx.send(st);
        });
        rx
    }
}

#[cfg(not(unix))]
mod imp {
    use super::Status;
    use std::sync::mpsc;

    pub(super) fn wait_in_background(mut child: std::process::Child) -> mpsc::Receiver<Status> {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let st = match child.wait() {
                Ok(s) => Status { exit_code: s.code(), ..Default::default() },
                Err(_) => Status::default(),
            };
            let _ = tx.send(st);
        });
        rx
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn schedule_backs_off() {
        assert!(super::next_sample(0) < super::next_sample(5));
        assert_eq!(super::next_sample(7).as_secs(), 390);
        assert_eq!(super::next_sample(8).as_secs(), 690);
    }
}
