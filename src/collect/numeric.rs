//! Numerical fingerprint of the system math library.
//!
//! Two machines can report the "same" software and still disagree in the
//! last bits of `sin`, `exp` or `pow`: glibc versions differ, and glibc picks
//! FMA/AVX2 code paths at load time depending on the CPU. Instead of guessing,
//! rbom evaluates each function on a fixed set of inputs and hashes the exact
//! output bits. Equal hash = bit-identical results on those inputs.
//!
//! Measures the libm rbom itself is linked against: on a `*-linux-gnu` build
//! that is the node's system glibc; a static musl build measures musl instead
//! (recorded in `linkage`, and `diff` refuses to compare across linkages).

use crate::util::hex;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::hint::black_box;

type F = fn(f64) -> f64;

const FUNCS: &[(&str, F)] = &[
    ("sin", |x| x.sin()),
    ("cos", |x| x.cos()),
    ("tan", |x| x.tan()),
    ("exp", |x| (x / 32.0).exp()),
    ("exp_m1", |x| (x / 32.0).exp_m1()),
    ("ln", |x| x.abs().ln()),
    ("ln_1p", |x| x.abs().ln_1p()),
    ("log10", |x| x.abs().log10()),
    ("log2", |x| x.abs().log2()),
    ("pow", |x| x.abs().powf(1.37)),
    ("cbrt", |x| x.cbrt()),
    ("atan", |x| x.atan()),
    ("asin", |x| (x / (1.0 + x.abs())).asin()),
    ("atan2", |x| x.atan2(1.7)),
    ("sinh", |x| (x / 32.0).sinh()),
    ("tanh", |x| x.tanh()),
    ("hypot", |x| x.hypot(0.3)),
];

/// Hard cases (huge trig arguments, near-overflow exp, subnormal range) plus
/// 256 deterministic pseudo-random values spanning 2^-30 .. 2^30.
fn inputs() -> Vec<f64> {
    let mut v = vec![
        0.5,
        1.0,
        2.0,
        3.0,
        0.1,
        10.0,
        100.25,
        -7.125,
        1e-10,
        1e-300,
        1e22,
        1e300,
        22_000.0,
        std::f64::consts::PI,
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::FRAC_PI_4,
    ];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    for _ in 0..256 {
        // splitmix64
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let exp = 1023 + (z % 61) as i64 - 30;
        let sign = (z >> 63) << 63;
        v.push(f64::from_bits(sign | (exp as u64) << 52 | (z >> 12)));
    }
    v
}

pub fn collect() -> Value {
    let xs = inputs();
    let mut libm = Map::new();
    for (name, f) in FUNCS {
        let mut h = Sha256::new();
        for &x in &xs {
            // black_box stops LLVM from constant-folding the call at compile time.
            let y = f(black_box(x));
            // NaN payloads/signs vary harmlessly between libms; canonicalize.
            let bits = if y.is_nan() { f64::NAN.to_bits() } else { y.to_bits() };
            h.update(bits.to_le_bytes());
        }
        libm.insert((*name).into(), hex(&h.finalize()[..8]).into());
    }
    let linkage = format!(
        "{}-{}",
        if cfg!(target_env = "gnu") {
            "gnu"
        } else if cfg!(target_env = "musl") {
            "musl"
        } else if cfg!(target_env = "msvc") {
            "msvc"
        } else {
            std::env::consts::OS
        },
        if cfg!(target_feature = "crt-static") { "static" } else { "dynamic" }
    );
    json!({ "libm": libm, "linkage": linkage, "inputs": xs.len() })
}

#[cfg(test)]
mod tests {
    #[test]
    fn fingerprint_is_stable_within_a_process() {
        assert_eq!(super::collect(), super::collect());
        assert_eq!(super::collect()["libm"].as_object().unwrap().len(), super::FUNCS.len());
    }
}
