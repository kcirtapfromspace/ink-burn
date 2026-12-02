//! The backends this build carries, one cargo feature each: `cpu` (Burn's ndarray backend),
//! `metal` (Burn's wgpu backend on Metal), `cuda` (Burn's CubeCL CUDA backend).
//! A backend is chosen by name and never replaced by another one.
//!
//! The GPU backends are built with Burn's autotune: the first time a convolution or a
//! reduction of a given shape runs, Burn times its kernels for it and keeps the fastest
//! (about three times faster here than its direct convolution alone). The timings are kept
//! on disk between runs. `tune_cache` names the directory; without it CubeCL chooses
//! (`cubecl.toml`, else `target/` of an enclosing cargo project, else the user's cache
//! directory). The kernels chosen can differ from one tuning to the next, and with them
//! the last bits of a map.
use crate::conv::{ConvBackend, ConvChoice, Precision};
use anyhow::{Result, bail};
#[cfg(any(feature = "cpu", feature = "metal", feature = "cuda"))]
use burn_tensor::backend::Backend;
use serde_json::Value;
use std::path::Path;

/// Work that runs on whichever backend is chosen. `used` describes the backend and device
/// actually in use, for the record the work writes.
pub trait Job {
    type Output;
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<Self::Output>;
}

pub const NAMES: [&str; 3] = ["cpu", "metal", "cuda"];

/// The names of the backends compiled into this build.
pub fn built() -> Vec<&'static str> {
    let mut names = Vec::new();
    if cfg!(feature = "cpu") {
        names.push("cpu");
    }
    if cfg!(feature = "metal") {
        names.push("metal");
    }
    if cfg!(feature = "cuda") {
        names.push("cuda");
    }
    names
}

/// Refuses a name that is not a backend, a backend this build does not carry, and a tune
/// cache for the CPU backend, which tunes nothing.
pub fn check(name: &str, tune_cache: Option<&Path>) -> Result<()> {
    if !NAMES.contains(&name) {
        bail!("backend must be cpu, metal or cuda");
    }
    if !built().contains(&name) {
        bail!(
            "This build has no {name} backend (cargo feature `{name}`); it has: {}",
            built().join(", ")
        );
    }
    if name == "cpu" && tune_cache.is_some() {
        bail!("--tune-cache belongs to the metal and cuda backends");
    }
    Ok(())
}

/// Refuses a precision or a convolution kernel the named backend does not have at all, and
/// a kernel the precision does not have. Whether a GPU can run Burn's implicit-GEMM kernel
/// for the precision asked is only known when it is asked to.
pub fn check_conv(name: &str, conv: ConvChoice, precision: Precision) -> Result<()> {
    if name == "cpu" && precision != Precision::Float32 {
        bail!(
            "--precision {} belongs to the metal and cuda backends: the cpu backend has no \
             float16 convolution",
            precision.name()
        );
    }
    if name == "cpu" && conv == ConvChoice::ImplicitGemm {
        bail!("--conv implicit-gemm belongs to the metal and cuda backends");
    }
    crate::conv::resolve(precision, conv).map(|_| ())
}

pub fn run<J: Job>(name: &str, tune_cache: Option<&Path>, job: J) -> Result<J::Output> {
    check(name, tune_cache)?;
    match name {
        "cpu" => cpu(job),
        "metal" => metal(job, tune_cache),
        _ => cuda(job, tune_cache),
    }
}

/// What every backend's record starts with.
#[cfg(any(feature = "cpu", feature = "metal", feature = "cuda"))]
fn describe<B: Backend>(name: &str, device: &B::Device) -> Value {
    serde_json::json!({
        "backend": name,
        "burn": crate::BURN_VERSION,
        "burn_backend": B::name(device),
        "device": format!("{device:?}"),
    })
}

/// Points CubeCL's autotune cache at `tune_cache` when one is given, keeping whatever else
/// a `cubecl.toml` and the environment set. Returns the directory in use. Call it once,
/// before the backend's first use: CubeCL's configuration cannot change afterwards.
#[cfg(any(feature = "metal", feature = "cuda"))]
fn tune_cache_root(tune_cache: Option<&Path>) -> Result<String> {
    use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig, cache::CacheConfig};
    if let Some(directory) = tune_cache {
        let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
        config.autotune.cache = CacheConfig::File(std::path::absolute(directory)?);
        CubeClRuntimeConfig::set(config);
    }
    Ok(CubeClRuntimeConfig::get()
        .autotune
        .cache
        .root()
        .display()
        .to_string())
}

#[cfg(feature = "cpu")]
fn cpu<J: Job>(job: J) -> Result<J::Output> {
    type B = burn_ndarray::NdArray<f32>;
    let device = burn_ndarray::NdArrayDevice::Cpu;
    let mut used = describe::<B>("cpu", &device);
    // The ndarray backend runs its convolutions on rayon's global pool
    // (RAYON_NUM_THREADS sets its size).
    used["threads"] = rayon::current_num_threads().into();
    job.run::<B>(device, used)
}
#[cfg(not(feature = "cpu"))]
fn cpu<J: Job>(_job: J) -> Result<J::Output> {
    bail!("This build has no cpu backend")
}

#[cfg(feature = "metal")]
fn metal<J: Job>(job: J, tune_cache: Option<&Path>) -> Result<J::Output> {
    use burn_wgpu::{Metal, RuntimeOptions, WgpuDevice, graphics, init_setup};
    type B = Metal<f32, i32>;
    let cache = tune_cache_root(tune_cache)?;
    let device = WgpuDevice::DefaultDevice;
    // Ask for Metal by name: wgpu's automatic choice could pick another graphics API.
    let setup = init_setup::<graphics::Metal>(&device, RuntimeOptions::default());
    let adapter = setup.adapter.get_info();
    let (api, kind) = (
        format!("{:?}", adapter.backend),
        format!("{:?}", adapter.device_type),
    );
    anyhow::ensure!(
        api == "Metal" && kind != "Cpu",
        "Expected a Metal GPU, got {api} on a {kind} adapter ({})",
        adapter.name
    );
    let mut used = describe::<B>("metal", &device);
    used["graphics_api"] = api.into();
    used["adapter"] = adapter.name.into();
    used["adapter_type"] = kind.into();
    used["autotune_cache"] = cache.into();
    job.run::<B>(device, used)
}
#[cfg(not(feature = "metal"))]
fn metal<J: Job>(_job: J, _tune_cache: Option<&Path>) -> Result<J::Output> {
    bail!("This build has no metal backend")
}

#[cfg(feature = "cuda")]
fn cuda<J: Job>(job: J, tune_cache: Option<&Path>) -> Result<J::Output> {
    type B = burn_cuda::Cuda<f32, i32>;
    let cache = tune_cache_root(tune_cache)?;
    // The first device CUDA shows this process (CUDA_VISIBLE_DEVICES chooses it).
    let device = burn_cuda::CudaDevice::new(0);
    let mut used = describe::<B>("cuda", &device);
    used["device_index"] = 0.into();
    used["autotune_cache"] = cache.into();
    job.run::<B>(device, used)
}
#[cfg(not(feature = "cuda"))]
fn cuda<J: Job>(_job: J, _tune_cache: Option<&Path>) -> Result<J::Output> {
    bail!("This build has no cuda backend")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_checked_against_the_build() {
        assert!(check("mps", None).is_err());
        assert!(check("", None).is_err());
        for name in NAMES {
            assert_eq!(check(name, None).is_ok(), built().contains(&name));
        }
        assert_eq!(built().contains(&"cpu"), cfg!(feature = "cpu"));
        assert_eq!(built().contains(&"metal"), cfg!(feature = "metal"));
        assert_eq!(built().contains(&"cuda"), cfg!(feature = "cuda"));
        // The CPU backend has Burn's direct loop and this port's matmul kernel.
        let float32 = Precision::Float32;
        for conv in [ConvChoice::Auto, ConvChoice::Direct, ConvChoice::Matmul] {
            assert!(check_conv("cpu", conv, float32).is_ok());
        }
        assert!(check_conv("cpu", ConvChoice::ImplicitGemm, float32).is_err());
        assert!(check_conv("metal", ConvChoice::ImplicitGemm, float32).is_ok());
        assert!(check_conv("cuda", ConvChoice::ImplicitGemm, float32).is_ok());
        // Half precision: not on the CPU backend, whatever the kernel; on a GPU backend
        // with Burn's implicit GEMM, which `auto` then means, and with no float32 kernel.
        for conv in [
            ConvChoice::Auto,
            ConvChoice::Direct,
            ConvChoice::ImplicitGemm,
            ConvChoice::Matmul,
        ] {
            let error = check_conv("cpu", conv, Precision::Half).unwrap_err();
            assert!(error.to_string().contains("--precision half belongs"));
        }
        for name in ["metal", "cuda"] {
            assert!(check_conv(name, ConvChoice::Auto, Precision::Half).is_ok());
            assert!(check_conv(name, ConvChoice::ImplicitGemm, Precision::Half).is_ok());
            assert!(check_conv(name, ConvChoice::Direct, Precision::Half).is_err());
            assert!(check_conv(name, ConvChoice::Matmul, Precision::Half).is_err());
        }
        // Split is half's kernel three times: the same backends, the same refusals.
        let error = check_conv("cpu", ConvChoice::Auto, Precision::Split).unwrap_err();
        assert!(error.to_string().contains("--precision split belongs"));
        for name in ["metal", "cuda"] {
            assert!(check_conv(name, ConvChoice::Auto, Precision::Split).is_ok());
            assert!(check_conv(name, ConvChoice::ImplicitGemm, Precision::Split).is_ok());
            assert!(check_conv(name, ConvChoice::Direct, Precision::Split).is_err());
            assert!(check_conv(name, ConvChoice::Matmul, Precision::Split).is_err());
        }
        // The CPU backend tunes nothing.
        assert!(check("cpu", Some(Path::new("cache"))).is_err());
        assert_eq!(
            check("metal", Some(Path::new("cache"))).is_ok(),
            cfg!(feature = "metal")
        );
    }
}
