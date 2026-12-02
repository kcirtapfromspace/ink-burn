//! Kernels for models of 3D convolutions on Burn 0.21: the pieces that make such a model as
//! fast as it is with LibTorch, and a check that they compute rightly on the device at hand.
//!
//! A model declares its layers (`layers::Model`: for each 3x3x3 convolution a name, its
//! channels, its stride, the size of its input and how many times a forward pass calls it;
//! the same for its GroupNorms, its 1x1x1 convolutions and its upsamplings) and builds its
//! forward pass from the operations of `ops`. The library does the rest:
//!
//! - `backend`: the backends (CPU, Metal, CUDA), their devices and the tune cache;
//! - `conv`: the convolution in float32, half and split precision, the kernel a 3x3x3
//!   convolution is launched as on the tensor cores (`KernelSpec`) and its tilings, the
//!   1x1x1 convolution;
//! - `product`: the float32 matrix product that is right on every card;
//! - `norm`, `resize`, `split`: GroupNorm with SiLU in one set of kernels, the upsampling
//!   in one kernel, and the two float16 parts of a float32 tensor;
//! - `layers`: the model's declaration, the plan (which kernel each layer runs as), and the
//!   search for the fastest kernel of each layer on a device;
//! - `plan`: a plan file for a device, written by that search;
//! - `selfcheck`: before the first forward pass, every path the model will use, run once
//!   at the model's own shapes and compared with a result computed another way.
//!
//! `README.md` says what is supported and what is not, with one small model as the example
//! (`examples/small_net.rs`).
pub mod backend;
pub mod conv;
pub mod layers;
#[cfg(any(feature = "metal", feature = "cuda"))]
pub mod norm;
#[cfg(all(test, any(feature = "cpu", feature = "metal", feature = "cuda")))]
mod operator_tests;
pub mod ops;
pub mod plan;
pub mod product;
#[cfg(any(feature = "metal", feature = "cuda"))]
pub mod resize;
pub mod selfcheck;
pub mod split;

use anyhow::Result;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::Path,
};

pub const BURN_VERSION: &str = "0.21.0";

pub fn file_hash(path: &Path) -> Result<String> {
    let mut h = Sha256::new();
    let mut f = File::open(path)?;
    let mut buf = [0; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}
pub fn write_json(path: &Path, value: &Value) -> Result<()> {
    let mut f = OpenOptions::new().write(true).create_new(true).open(path)?;
    f.write_all(&serde_json::to_vec_pretty(value)?)?;
    f.write_all(b"\n")?;
    f.sync_all()?;
    Ok(())
}
pub fn median(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    }
}
/// SplitMix64: a fixed, portable stream for seeded inputs and weights.
pub fn split_mix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A fresh directory beside the test executable, inside the build's target directory.
#[cfg(test)]
pub(crate) fn test_scratch(name: &str) -> Result<std::path::PathBuf> {
    use anyhow::Context;
    let root = std::env::current_exe()?
        .parent()
        .context("test executable has no parent")?
        .join(format!("burn-kernels-test-{}", std::process::id()));
    std::fs::create_dir_all(&root)?;
    Ok(root.join(name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_median_is_the_middle_and_the_stream_is_fixed() {
        assert_eq!(median(&[1.0, 2.0, 9.0]), 2.0);
        assert_eq!(median(&[1.0, 2.0, 4.0, 9.0]), 3.0);
        // SplitMix64's first value from a state of zero, as its reference gives it.
        let mut state = 0u64;
        assert_eq!(split_mix(&mut state), 0xE220_A839_7B1D_CDAF);
        assert_eq!(state, 0x9E37_79B9_7F4A_7C15);
    }
}
