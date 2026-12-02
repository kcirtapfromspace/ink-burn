//! The whole network on every backend built: its structure, its kernels against each other
//! at full size, half and split against float32, the self-check, and the convolution of
//! `--precision split` by the model's plans. The operators themselves are held to their
//! definitions by the library's tests (`burn-kernels`, `operator_tests`).
use crate::conv::{ConvBackend, ConvChoice, Precision};
use crate::model::{DEPTH, PARAMETER_COUNT, RandomWeights, Studio, TENSOR_COUNT, split_mix};
use anyhow::{Result, anyhow};
use burn_tensor::{Tensor, TensorData, backend::Backend};

fn tensor<B: Backend, const D: usize>(
    values: &[f32],
    shape: [usize; D],
    device: &B::Device,
) -> Tensor<B, D> {
    Tensor::from_data(TensorData::new(values.to_vec(), shape), device)
}
fn values<B: Backend, const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    t.into_data()
        .convert::<f32>()
        .into_vec::<f32>()
        .map_err(|e| anyhow!("{e:?}"))
}
/// Deterministic values in -1..1.
fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| (split_mix(&mut state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        .collect()
}

fn greatest_and_scale(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    (
        a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs())),
        a.iter().fold(0f32, |m, v| m.max(v.abs())),
    )
}

// ---------------------------------------------------------------------------------------
// The convolution kernels on a device whose tensor cores take TF32.

/// Whether a test only records what the network gives with the kernel `choice` and does
/// not hold it to float32. `tf32` is `ConvBackend::tensor_cores_take_tf32` of the device:
/// true on an NVIDIA card of SM 8.0 or later. There Burn's own choice of float32
/// convolution (`auto`) and its implicit GEMM on float32 operands multiply on the tensor
/// cores in TF32, about ten bits of mantissa, which is not float32: on an A10G the logits
/// with `auto` are up to 1.1e-3 of the greatest from the CPU's, where those with `direct`
/// and `matmul` are within 4e-6 of it (measured 19 Nov 2026; `docs/results.md`). The
/// program takes neither for a float32 result on such a device: its float32 path there is
/// `matmul` with its products launched as a float32 kernel by name (`product`), and
/// Burn's direct loop is float32 everywhere. So on such a device a test holds `direct` and
/// `matmul` to the float32 bound it has, and of `auto` and `implicit-gemm` it prints the
/// greatest difference and asserts only that every value is finite. On every other device
/// every kernel is held.
fn only_recorded(tf32: bool, choice: ConvChoice) -> bool {
    tf32 && matches!(choice, ConvChoice::Auto | ConvChoice::ImplicitGemm)
}

/// Which of `kernels` a test holds to float32 on the device and which it only records
/// (`only_recorded`), in words for the test's output. A test that holds none has said
/// nothing of float32, and on a device whose tensor cores take TF32 neither has one that
/// does not hold the program's own float32 path, `matmul` by the float32 product kernel:
/// both fail here.
fn float32_paths<B: ConvBackend>(device: &B::Device, kernels: &[ConvChoice], tf32: bool) -> String {
    let named = |recorded: bool| -> Vec<String> {
        kernels
            .iter()
            .filter(|&&kernel| only_recorded(tf32, kernel) == recorded)
            .map(|kernel| match kernel {
                ConvChoice::Matmul => {
                    format!("matmul (products by {})", B::product_kernel(device).name())
                }
                other => other.name().to_string(),
            })
            .collect()
    };
    let (held, recorded) = (named(false), named(true));
    assert!(
        !held.is_empty(),
        "no kernel of {kernels:?} is held to float32 on this device"
    );
    if tf32 {
        assert!(
            kernels.contains(&ConvChoice::Matmul),
            "the tensor cores take TF32 and the program's float32 path, matmul, is not among {kernels:?}"
        );
    }
    let really = B::tensor_cores_take_tf32(device);
    if really {
        assert_eq!(
            B::product_kernel(device),
            crate::product::ProductKernel::Named(crate::product::FLOAT32_KERNEL.to_string()),
            "the tensor cores take TF32 and the program's products are not by its float32 kernel"
        );
    }
    let mut said = format!("held to float32 here: {}", held.join(", "));
    if !recorded.is_empty() {
        said += &format!("; recorded only: {}", recorded.join(", "));
    }
    if tf32 && !really {
        said += "; TF32 is only supposed of this device, to run what a card of SM 8.x runs";
    }
    said
}

/// The one line a test prints of a kernel when it is done with it. It starts with the
/// kernel's name and `on this device:`, and says whether the kernel was held to float32
/// or only recorded, what it gave (`result`), and which kernels the test holds (`paths`).
fn kernel_line(tf32: bool, choice: ConvChoice, result: &str, paths: &str) -> String {
    let treatment = if only_recorded(tf32, choice) {
        "recorded, not held to float32 (the tensor cores take TF32)"
    } else if tf32 {
        "held to float32 (the tensor cores take TF32, and this kernel uses none)"
    } else {
        "held to float32 (no tensor core of this device takes TF32)"
    };
    format!(
        "{} on this device: {treatment}: {result}; {paths}",
        choice.name()
    )
}

/// The kernel of `kernels` the others are compared with: the first that is held to float32
/// on the device, which is the first of all where no tensor core takes TF32.
fn held_first(kernels: &[ConvChoice], tf32: bool) -> usize {
    kernels
        .iter()
        .position(|&kernel| !only_recorded(tf32, kernel))
        .expect("a kernel that is held to float32")
}

/// The whole architecture with made-up weights on a 16x16 px window, once for each
/// convolution kernel: every tensor of the release's inventory is asked for once, the
/// output is finite and the right shape, and the kernels agree with the first of them. On
/// a device whose tensor cores take TF32 they agree with the first float32 kernel, and
/// what Burn's own choice gives is printed (`only_recorded`).
fn structure<B: ConvBackend>(device: &B::Device, kernels: &[ConvChoice]) -> Result<()> {
    structure_on::<B>(device, kernels, B::tensor_cores_take_tf32(device))
}

/// `structure` with `tf32` said of the device: what the device says of itself, or true to
/// run on any backend what a card of SM 8.x runs.
fn structure_on<B: ConvBackend>(
    device: &B::Device,
    kernels: &[ConvChoice],
    tf32: bool,
) -> Result<()> {
    let paths = float32_paths::<B>(device, kernels, tf32);
    let shape = [2, 1, DEPTH, 16, 16];
    let x: Vec<f32> = noise(shape.iter().product(), 13)
        .iter()
        .map(|v| v.abs())
        .collect();
    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for &kernel in kernels {
        let mut weights = RandomWeights::new(1);
        let network = Studio::<B>::new(&mut weights, device, kernel, Precision::Float32)?;
        assert_eq!(network.conv(), kernel);
        assert_eq!(weights.tensors, TENSOR_COUNT);
        assert_eq!(weights.parameters, PARAMETER_COUNT);
        // The public entry takes only the 128 px window.
        assert!(network.forward(tensor::<B, 5>(&x, shape, device)).is_err());
        let y = network.forward_sized(tensor::<B, 5>(&x, shape, device))?;
        assert_eq!(y.dims(), [2, 1, 16, 16]);
        let y = values(y)?;
        assert!(y.iter().all(|v| v.is_finite()));
        // The two samples differ, so the output must too.
        assert!(y[..256] != y[256..]);
        outputs.push(y);
    }
    // Every other kernel against the first that is held: where no tensor core takes TF32
    // that is the first of all, and every other is held to it.
    let first = held_first(kernels, tf32);
    let mut compared = Vec::new();
    let (mut furthest, mut others) = (0f32, 0usize);
    for (index, &kernel) in kernels.iter().enumerate() {
        if index == first {
            continue;
        }
        let (greatest, scale) = greatest_and_scale(&outputs[first], &outputs[index]);
        eprintln!(
            "{} against {}: greatest difference {greatest:e} against values up to {scale:e}",
            kernel.name(),
            kernels[first].name()
        );
        if !only_recorded(tf32, kernel) {
            furthest = furthest.max(greatest);
            others += 1;
        }
        compared.push((kernel, greatest, scale));
    }
    // A line for each kernel before anything is asked of the differences, so that what
    // Burn's own choice gave is on record whatever follows.
    let greatest_logit = outputs[first].iter().fold(0f32, |m, v| m.max(v.abs()));
    let of_the_first = if others == 0 {
        "the only kernel held here".to_string()
    } else {
        format!(
            "the kernel the others are held to, the furthest of them {furthest:e} from it \
             against values up to {greatest_logit:e}, where float32 is held to 1e-4 of the \
             greatest"
        )
    };
    eprintln!(
        "{}",
        kernel_line(tf32, kernels[first], &of_the_first, &paths)
    );
    for &(kernel, greatest, scale) in &compared {
        let result = format!(
            "greatest difference {greatest:e} from {}'s against values up to {scale:e}, \
             where float32 is held to 1e-4 of the greatest",
            kernels[first].name()
        );
        eprintln!("{}", kernel_line(tf32, kernel, &result, &paths));
    }
    for (kernel, greatest, scale) in compared {
        if only_recorded(tf32, kernel) {
            // Finite, which every kernel's output was asserted to be above; nothing more.
            continue;
        }
        let bound = agreement_bound::<B>(device, kernel);
        assert!(
            scale > 0.0 && greatest <= bound * scale,
            "{}",
            kernel.name()
        );
    }
    Ok(())
}

/// How far a kernel's logits may be from the first kernel's, as a share of the greatest:
/// 1e-4 where both are float32. On a card whose tensor cores take TF32, Burn's own choice
/// and its implicit GEMM multiply in TF32 (1.1e-3 on an A10G at full size): 5e-3.
fn agreement_bound<B: ConvBackend>(device: &B::Device, kernel: ConvChoice) -> f32 {
    let tf32 = B::tensor_cores_take_tf32(device)
        && matches!(kernel, ConvChoice::Auto | ConvChoice::ImplicitGemm);
    if tf32 { 5e-3 } else { 1e-4 }
}

/// The made-up network on one real window (16 x 128 x 128), once for each kernel: the
/// kernels agree with the first of them. Only the GPU backends run it (the CPU backend
/// takes minutes a window); it is where Burn's implicit GEMM, which refuses the small
/// products of a 16 px window, is checked on the whole network.
fn kernels_agree_at_full_size<B: ConvBackend>(
    device: &B::Device,
    kernels: &[ConvChoice],
) -> Result<()> {
    let shape = [1, 1, DEPTH, crate::model::WINDOW, crate::model::WINDOW];
    let x = crate::normalise(&crate::bench_input(1));
    let mut first: Option<Vec<f32>> = None;
    for &kernel in kernels {
        let network = Studio::<B>::new(
            &mut RandomWeights::new(1),
            device,
            kernel,
            Precision::Float32,
        )?;
        let y = values(network.forward(tensor::<B, 5>(&x, shape, device))?)?;
        assert!(y.iter().all(|v| v.is_finite()));
        match &first {
            None => first = Some(y),
            Some(reference) => {
                let (greatest, scale) = greatest_and_scale(reference, &y);
                eprintln!(
                    "full size, {} against {}: greatest difference {greatest:e} against values up to {scale:e}",
                    kernel.name(),
                    kernels[0].name()
                );
                let bound = agreement_bound::<B>(device, kernel);
                assert!(
                    scale > 0.0 && greatest <= bound * scale,
                    "{}",
                    kernel.name()
                );
            }
        }
    }
    Ok(())
}

/// Keeps the GPU backends' autotune cache of the tests inside the build's target directory
/// (CubeCL would otherwise put it under the crate, in `target/`).
#[cfg(any(feature = "metal", feature = "cuda"))]
fn tune_beside_the_tests() {
    use cubecl_runtime::config::{CubeClRuntimeConfig, RuntimeConfig, cache::CacheConfig};
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let executable = std::env::current_exe().expect("test executable path");
        let directory = executable
            .parent()
            .expect("test executable has a parent")
            .join("ink-burn-test-tune");
        let mut config = CubeClRuntimeConfig::from_current_dir().override_from_env();
        config.autotune.cache = CacheConfig::File(directory);
        CubeClRuntimeConfig::set(config);
    });
}
#[cfg(feature = "metal")]
fn metal_device() -> burn_wgpu::WgpuDevice {
    tune_beside_the_tests();
    burn_wgpu::WgpuDevice::DefaultDevice
}
#[cfg(feature = "cuda")]
fn cuda_device() -> burn_cuda::CudaDevice {
    tune_beside_the_tests();
    burn_cuda::CudaDevice::new(0)
}

macro_rules! operator_tests {
    ($module:ident, $backend:ty, $device:expr, $whole:expr $(, #[$attribute:meta])?) => {
        mod $module {
            #[allow(unused_imports)]
            use crate::conv::ConvChoice::{Auto, Direct, ImplicitGemm, Matmul};
            use anyhow::Result;
            type B = $backend;
            #[test]
            $(#[$attribute])?
            fn structure() -> Result<()> {
                super::structure::<B>(&$device, &$whole)
            }
        }
    };
}
// The CPU backend has Burn's one direct loop (which `auto` also means) and the matmul kernel.
#[cfg(feature = "cpu")]
operator_tests!(
    cpu,
    burn_ndarray::NdArray<f32>,
    burn_ndarray::NdArrayDevice::Cpu,
    [Auto, Matmul]
);
// Metal runs all four on float32; Burn's implicit GEMM only where the product is not small,
// so not on the 16 px window of `structure`.
#[cfg(feature = "metal")]
operator_tests!(
    metal,
    burn_wgpu::Metal<f32, i32>,
    super::metal_device(),
    [Auto, Direct, Matmul]
);
// CUDA has cooperative matrices for float16 only: Burn's implicit GEMM may be refused there.
// On a card whose tensor cores take TF32, Burn's own choice multiplies in TF32: `structure`
// only records it there and holds `matmul` to `direct` (`only_recorded`).
#[cfg(feature = "cuda")]
operator_tests!(
    cuda,
    burn_cuda::Cuda<f32, i32>,
    super::cuda_device(),
    [Auto, Direct, Matmul],
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
);

macro_rules! full_size_tests {
    ($name:ident, $backend:ty, $device:expr, $kernels:expr, #[$attribute:meta]) => {
        #[test]
        #[$attribute]
        fn $name() -> Result<()> {
            kernels_agree_at_full_size::<$backend>(&$device, &$kernels)
        }
    };
}
// Two windows on the CPU backend take two minutes: run it by name with `--ignored`.
#[cfg(feature = "cpu")]
full_size_tests!(
    cpu_kernels_agree_at_full_size,
    burn_ndarray::NdArray<f32>,
    burn_ndarray::NdArrayDevice::Cpu,
    [ConvChoice::Direct, ConvChoice::Matmul],
    #[ignore = "two minutes on the CPU backend"]
);
#[cfg(feature = "metal")]
full_size_tests!(
    metal_kernels_agree_at_full_size,
    burn_wgpu::Metal<f32, i32>,
    metal_device(),
    [
        ConvChoice::Direct,
        ConvChoice::Auto,
        ConvChoice::ImplicitGemm,
        ConvChoice::Matmul
    ],
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
);
#[cfg(feature = "cuda")]
full_size_tests!(
    cuda_kernels_agree_at_full_size,
    burn_cuda::Cuda<f32, i32>,
    cuda_device(),
    [ConvChoice::Direct, ConvChoice::Auto, ConvChoice::Matmul],
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
);

// ---------------------------------------------------------------------------------------
// Half precision.

/// The model's ten 3x3x3 convolutions at full size: input channels, output channels,
/// stride, input depth, height and width.
const FULL_SIZE_CONVOLUTIONS: [(usize, usize, [usize; 3], [usize; 3]); 10] = [
    (1, 48, [1, 1, 1], [16, 128, 128]),
    (48, 48, [1, 1, 1], [16, 128, 128]),
    (48, 96, [1, 2, 2], [16, 128, 128]),
    (96, 96, [1, 1, 1], [16, 64, 64]),
    (96, 192, [2, 2, 2], [16, 64, 64]),
    (192, 192, [1, 1, 1], [8, 32, 32]),
    (192, 384, [2, 2, 2], [8, 32, 32]),
    (384, 384, [1, 1, 1], [4, 16, 16]),
    (384, 640, [2, 2, 2], [4, 16, 16]),
    (640, 640, [1, 1, 1], [2, 8, 8]),
];

/// Output positions to check a convolution at: all of them when they are few, else the
/// eight corners, the centre and pseudo-random ones.
fn sampled_positions(out: [usize; 3], count: usize, seed: u64) -> Vec<[usize; 3]> {
    let [d, h, w] = out;
    if d * h * w <= count {
        return (0..d * h * w)
            .map(|p| [p / (h * w), p / w % h, p % w])
            .collect();
    }
    let mut positions = Vec::new();
    for corner in 0..8 {
        positions.push([
            (corner / 4) * (d - 1),
            (corner / 2 % 2) * (h - 1),
            (corner % 2) * (w - 1),
        ]);
    }
    positions.push([d / 2, h / 2, w / 2]);
    let mut state = seed;
    while positions.len() < count {
        let r = split_mix(&mut state);
        positions.push([
            (r >> 40) as usize % d,
            (r >> 20) as usize % h,
            r as usize % w,
        ]);
    }
    positions
}

/// Made-up weights of the size a trained network's have: a convolution's weights are
/// uniform with variance 1 / fan-in, so that every block changes the tensor it adds to by
/// about as much as the tensor holds; GroupNorm's scales lie around 1 and its shifts
/// around 0. (`RandomWeights` has convolutions fifty times weaker, and with them a wrong
/// convolution deep in the network would hardly reach the output.)
struct ScaledWeights {
    state: u64,
    tensors: usize,
    parameters: usize,
}
impl crate::model::WeightSource for ScaledWeights {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let n = shape.iter().product::<usize>();
        self.tensors += 1;
        self.parameters += n;
        let mut uniform = |spread: f32| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    ((split_mix(&mut self.state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * spread
                })
                .collect()
        };
        Ok(if name == "depth_logits" {
            (0..n).map(|i| i as f32 * 0.13).collect()
        } else if shape.len() == 1 && name.ends_with("weight") {
            uniform(0.25).iter().map(|v| 1.0 + v).collect()
        } else if shape.len() == 1 {
            uniform(0.25)
        } else {
            let fan_in = shape[1..].iter().product::<usize>() as f32;
            uniform((3.0 / fan_in).sqrt())
        })
    }
}

/// The whole network in half precision against the same network in float32 on the same
/// device (its convolutions by `float32_kernel`), with made-up weights of a trained
/// network's size, at full size: one window alone, and two windows in one batch.
///
/// Tolerance. Half precision rounds the two operands of every product of 65 convolutions
/// to float16, each by at most 2^-11 of itself, 2^-11 / sqrt(3) at root mean square if the
/// roundings are independent; a convolution's result then carries sqrt(2) * 2^-11 /
/// sqrt(3) of its own size, and 65 of them in a row, added in quadrature, 0.32%. Asked
/// here: the differences of a window's logits are at root mean square at most 1% of the
/// float32 logits' root mean square (three times that), and the greatest of them at most
/// 2% of the greatest logit (six times that: the rounding of a value grows with the
/// value). A wrong tap, layer or layout shows as tens of percent.
///
/// A window in a batch of two is held to float32 by the same bound, not to itself alone
/// bit for bit: the float32 operators differ in their last bit between batch sizes, a last
/// bit moves some values across a float16 rounding step, and after a few convolutions the
/// two runs carry different roundings of the same size. The test prints that difference.
fn half_agrees_with_float32_at_full_size<B: ConvBackend>(
    device: &B::Device,
    float32_kernel: ConvChoice,
) -> Result<()> {
    let shape = [1, 1, DEPTH, crate::model::WINDOW, crate::model::WINDOW];
    let x = crate::normalise(&crate::bench_input(1));
    // A second window: the first with its planes in reverse order.
    let plane = crate::model::WINDOW * crate::model::WINDOW;
    let reversed: Vec<f32> = x.chunks(plane).rev().flatten().copied().collect();
    let pair = [x.as_slice(), reversed.as_slice()].concat();
    let pair_shape = [2, 1, DEPTH, crate::model::WINDOW, crate::model::WINDOW];
    let mut outputs = Vec::new();
    for (kernel, precision) in [
        (float32_kernel, Precision::Float32),
        (ConvChoice::Auto, Precision::Half),
    ] {
        let mut weights = ScaledWeights {
            state: 5,
            tensors: 0,
            parameters: 0,
        };
        let network = Studio::<B>::new(&mut weights, device, kernel, precision)?;
        assert_eq!(
            (weights.tensors, weights.parameters),
            (TENSOR_COUNT, PARAMETER_COUNT)
        );
        assert_eq!(network.precision(), precision);
        if precision == Precision::Half {
            assert_eq!(network.conv(), ConvChoice::ImplicitGemm);
        }
        // The output as `infer` computes it, then again with every stage held and read.
        let plain = values(network.forward(tensor::<B, 5>(&x, shape, device))?)?;
        let mut held = Vec::new();
        let last = network.forward_tapped(tensor::<B, 5>(&x, shape, device), &mut |name, t| {
            held.push((name.to_string(), t.clone()))
        })?;
        let mut stages = Vec::new();
        for (name, t) in held {
            stages.push((name, t.dims(), values(t)?));
        }
        assert_eq!(
            values(last)?,
            plain,
            "holding the stages changed the output"
        );
        let both = values(network.forward(tensor::<B, 5>(&pair, pair_shape, device))?)?;
        assert_eq!(both.len(), 2 * plain.len());
        assert!(both[..plain.len()] != both[plain.len()..]);
        outputs.push((plain, stages, both));
    }
    let (float32, half) = (&outputs[0], &outputs[1]);
    let rms =
        |v: &[f32]| (v.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    let differences =
        |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
    for ((name, a_shape, a), (_, b_shape, b)) in float32.1.iter().zip(&half.1) {
        assert_eq!(a_shape, b_shape, "{name}: the half network's stage");
        eprintln!(
            "  {name} {a_shape:?}: differences {:.2e} of the stage's root mean square",
            rms(&differences(a, b)) / rms(a)
        );
    }
    let count = float32.0.len();
    // In float32 a window in a batch is the window alone, to the kernels' last bits.
    let (greatest, scale) = greatest_and_scale(&float32.0, &float32.2[..count]);
    assert!(greatest <= 1e-4 * scale, "float32: a batch of two");
    let (alone, in_batch) = (
        rms(&differences(&half.0, &half.2[..count])),
        rms(&float32.0),
    );
    eprintln!(
        "half, the window alone against the same window in a batch of two: differences {:.2e} of the logits' root mean square",
        alone / in_batch
    );
    for (what, reference, got) in [
        ("one window", &float32.0[..], &half.0[..]),
        (
            "the first of two windows",
            &float32.2[..count],
            &half.2[..count],
        ),
        (
            "the second of two windows",
            &float32.2[count..],
            &half.2[count..],
        ),
    ] {
        assert!(got.iter().all(|v| v.is_finite()));
        let (greatest, scale) = greatest_and_scale(reference, got);
        let (size, noise) = (rms(reference), rms(&differences(reference, got)));
        eprintln!(
            "half against float32 ({}), {what}: greatest difference {greatest:e}, root mean square of the differences {noise:e}, of the logits {size:e}, greatest logit {scale:e}",
            float32_kernel.name()
        );
        assert!(
            size > 0.0 && noise <= 0.01 * size,
            "{what}: half differs from float32 by {noise:e} at root mean square, more than 1% of {size:e}"
        );
        assert!(
            greatest <= 0.02 * scale,
            "{what}: half differs from float32 by {greatest:e}, more than 2% of {scale:e}"
        );
    }
    Ok(())
}

/// The half network by this stage's kernels against the half network of the third stage
/// and against the float32 network, with the made-up weights of
/// `half_agrees_with_float32_at_full_size`, one full window: with the fused GroupNorm
/// (`--norm fused`); with it and the fused upsampling (`--upsample fused`); and with it and
/// the upsampling after the 1x1x1 convolution (`--upsample up-first`).
///
/// Each of these computes the same network in another order of float32 sums (the operator
/// tests hold each kernel to the definition). In the half network a last bit moves some
/// values across a float16 rounding step at the next convolution, so two half networks
/// differ from each other by about as much as each differs from float32, as a window does
/// from itself in a batch of two. Asked of every one: against float32 the bounds of
/// `half_agrees_with_float32_at_full_size` (1% at root mean square, 2% of the greatest
/// logit), and the same against the third stage's half network.
fn fused_norm_agrees_at_full_size<B: ConvBackend>(
    device: &B::Device,
    float32_kernel: ConvChoice,
) -> Result<()> {
    use crate::layers::{HalfPlan, NormKind, UpsampleKind, default_plan};
    let shape = [1, 1, DEPTH, crate::model::WINDOW, crate::model::WINDOW];
    let x = crate::normalise(&crate::bench_input(1));
    let fused = HalfPlan {
        norm: NormKind::Fused,
        ..default_plan()
    };
    let networks = [
        (
            "float32",
            float32_kernel,
            Precision::Float32,
            default_plan(),
        ),
        (
            "half as the third stage",
            ConvChoice::Auto,
            Precision::Half,
            default_plan(),
        ),
        (
            "half with the fused GroupNorm",
            ConvChoice::Auto,
            Precision::Half,
            fused.clone(),
        ),
        (
            "half with the fused GroupNorm and upsampling",
            ConvChoice::Auto,
            Precision::Half,
            HalfPlan {
                upsample: UpsampleKind::Fused,
                ..fused.clone()
            },
        ),
        (
            "half with the fused GroupNorm, upsampling after the 1x1x1 convolution",
            ConvChoice::Auto,
            Precision::Half,
            HalfPlan {
                upsample: UpsampleKind::UpFirst,
                ..fused.clone()
            },
        ),
    ];
    let mut outputs = Vec::new();
    for (_, kernel, precision, plan) in networks.clone() {
        let mut weights = ScaledWeights {
            state: 5,
            tensors: 0,
            parameters: 0,
        };
        let network = Studio::<B>::new(&mut weights, device, kernel, precision)?
            .with_half_plan(plan.clone())?;
        assert_eq!(network.half_plan(), &plan);
        outputs.push(values(network.forward(tensor::<B, 5>(&x, shape, device))?)?);
    }
    // The float32 network refuses a plan.
    let mut weights = ScaledWeights {
        state: 5,
        tensors: 0,
        parameters: 0,
    };
    let float32 = Studio::<B>::new(&mut weights, device, float32_kernel, Precision::Float32)?;
    assert!(float32.with_half_plan(fused).is_err());
    let rms =
        |v: &[f32]| (v.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    let differences =
        |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
    for (index, got) in outputs.iter().enumerate().skip(1) {
        for against in 0..index.min(2) {
            let what = format!("{} against {}", networks[index].0, networks[against].0);
            let reference = &outputs[against];
            assert!(got.iter().all(|v| v.is_finite()));
            let (greatest, scale) = greatest_and_scale(reference, got);
            let (size, noise) = (rms(reference), rms(&differences(reference, got)));
            eprintln!(
                "{what}: greatest difference {greatest:e}, root mean square of the differences {noise:e}, of the logits {size:e}, greatest logit {scale:e}"
            );
            assert!(
                size > 0.0 && noise <= 0.01 * size,
                "{what}: {noise:e} at root mean square, more than 1% of {size:e}"
            );
            assert!(
                greatest <= 0.02 * scale,
                "{what}: {greatest:e}, more than 2% of {scale:e}"
            );
        }
    }
    Ok(())
}

macro_rules! half_tests {
    ($module:ident, $backend:ty, $device:expr, $float32_kernel:expr $(, #[$attribute:meta])?) => {
        mod $module {
            use anyhow::Result;
            type B = $backend;
            #[test]
            $(#[$attribute])?
            fn half_agrees_with_float32_at_full_size() -> Result<()> {
                super::half_agrees_with_float32_at_full_size::<B>(&$device, $float32_kernel)
            }
            #[test]
            $(#[$attribute])?
            fn fused_norm_agrees_at_full_size() -> Result<()> {
                super::fused_norm_agrees_at_full_size::<B>(&$device, $float32_kernel)
            }
        }
    };
}
// Float32's fast kernel on each device is the one half is read against.
#[cfg(feature = "metal")]
half_tests!(
    metal_half,
    burn_wgpu::Metal<f32, i32>,
    super::metal_device(),
    crate::conv::ConvChoice::ImplicitGemm,
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
);
#[cfg(feature = "cuda")]
half_tests!(
    cuda_half,
    burn_cuda::Cuda<f32, i32>,
    super::cuda_device(),
    crate::conv::ConvChoice::Matmul,
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
);

// ---------------------------------------------------------------------------------------
// The self-check.

/// The self-check passes for a network that computes as `conv`, `precision` and the plan
/// named say, and records every path it checked.
fn self_check_passes<B: ConvBackend>(
    device: &B::Device,
    conv: ConvChoice,
    precision: Precision,
    plan: &str,
) -> Result<()> {
    let settings = crate::model::convolution::<B>(device, conv, precision)?
        .with_plan(crate::layers::named(plan)?)?;
    let report = crate::selfcheck::run(&settings, device, 1)?;
    assert_eq!(report["passed"], true);
    let paths = report["paths"].as_array().expect("paths");
    // Ten 3x3x3 convolutions, nine 1x1x1, four upsamplings, the pooling, and the nine
    // norms (in half and in split the first level's twice: before a 3x3x3 and before the
    // head).
    let half = precision != Precision::Float32;
    assert_eq!(paths.len(), if half { 34 } else { 33 });
    assert_eq!(report["paths_checked"], paths.len());
    for path in paths {
        let difference = path["greatest_difference"].as_f64().expect("a difference");
        let scale = path["greatest_value"].as_f64().expect("a scale");
        assert!(scale > 0.1 && difference <= 1e-2 * scale, "{path}");
    }
    assert!(
        report["float32_arithmetic"]
            .as_str()
            .is_some_and(|text| text.starts_with("float32") || text.starts_with("tf32"))
    );
    Ok(())
}
#[cfg(feature = "metal")]
mod metal_check {
    use super::*;
    type B = burn_wgpu::Metal<f32, i32>;
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
    fn self_check_passes_in_float32() -> Result<()> {
        self_check_passes::<B>(
            &metal_device(),
            ConvChoice::Matmul,
            Precision::Float32,
            "b3",
        )
    }
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
    fn self_check_passes_in_half() -> Result<()> {
        self_check_passes::<B>(&metal_device(), ConvChoice::Auto, Precision::Half, "r4")
    }
}
#[cfg(feature = "cuda")]
mod cuda_check {
    use super::*;
    type B = burn_cuda::Cuda<f32, i32>;
    #[test]
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
    fn self_check_passes_in_float32() -> Result<()> {
        self_check_passes::<B>(&cuda_device(), ConvChoice::Matmul, Precision::Float32, "b3")
    }
    #[test]
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
    fn self_check_passes_in_half() -> Result<()> {
        self_check_passes::<B>(&cuda_device(), ConvChoice::Auto, Precision::Half, "r4-t4")
    }
}

/// The made-up network on one input: its output as `infer` computes it, then its output
/// again with the tensor after each stage held and read back.
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
type Stages = Vec<(String, Vec<f32>)>;
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn network_outputs<B: ConvBackend>(
    device: &B::Device,
    kernel: ConvChoice,
) -> Result<Vec<(String, Vec<f32>, Stages)>> {
    let network = Studio::<B>::new(
        &mut RandomWeights::new(1),
        device,
        kernel,
        Precision::Float32,
    )?;
    let mut out = Vec::new();
    // A 16 px window ends at 2x1x1 (axes of length one); a 32 px window at 2x2x2, the
    // real model's 2x8x8 in small. Batches of two and of one.
    for shape in [[2, 1, DEPTH, 16, 16], [1, 1, DEPTH, 32, 32]] {
        let x: Vec<f32> = noise(shape.iter().product(), 13)
            .iter()
            .map(|v| v.abs())
            .collect();
        let plain = values(network.forward_sized(tensor::<B, 5>(&x, shape, device))?)?;
        let mut held = Vec::new();
        let last = network.forward_tapped(tensor::<B, 5>(&x, shape, device), &mut |name, t| {
            held.push((name.to_string(), t.clone()))
        })?;
        let mut stages = Vec::new();
        for (name, t) in held {
            stages.push((name, values(t)?));
        }
        stages.push(("output".to_string(), values(last)?));
        out.push((format!("{shape:?}"), plain, stages));
    }
    Ok(out)
}

/// Whether a GPU backend's output of the network passes against the CPU's: within 1e-4 of
/// the greatest logit, and unchanged on either backend by holding the stages (`cpu_held`,
/// `gpu_held`); or, by a kernel that is only recorded, finite and nothing more.
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn passes(
    recorded: bool,
    cpu_plain: &[f32],
    gpu_plain: &[f32],
    cpu_held: f32,
    gpu_held: f32,
) -> bool {
    if recorded {
        return gpu_plain.iter().all(|v| v.is_finite());
    }
    let (greatest, scale) = greatest_and_scale(cpu_plain, gpu_plain);
    scale > 0.0 && greatest <= 1e-4 * scale && cpu_held == 0.0 && gpu_held == 0.0
}

/// The same made-up network gives the same output on the CPU (Burn's direct loop) and on
/// a GPU backend with each of its convolution kernels. If it does not, the stage-by-stage
/// comparison is printed; note that holding the stage tensors keeps the backend from
/// working in place, so the stages can agree where the output does not. On a device whose
/// tensor cores take TF32 that is asked of the float32 kernels, and what Burn's own
/// choice gives is printed, stage by stage (`only_recorded`).
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn agree_on_the_whole_network<G: ConvBackend>(
    device: &G::Device,
    kernels: &[ConvChoice],
) -> Result<()> {
    agree_on_the_whole_network_on::<G>(device, kernels, G::tensor_cores_take_tf32(device))
}

/// `agree_on_the_whole_network` with `tf32` said of the device (`structure_on`).
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn agree_on_the_whole_network_on<G: ConvBackend>(
    device: &G::Device,
    kernels: &[ConvChoice],
    tf32: bool,
) -> Result<()> {
    let paths = float32_paths::<G>(device, kernels, tf32);
    let cpu = network_outputs::<burn_ndarray::NdArray<f32>>(
        &burn_ndarray::NdArrayDevice::Cpu,
        ConvChoice::Direct,
    )?;
    let mut failures = Vec::new();
    for &kernel in kernels {
        let recorded = only_recorded(tf32, kernel);
        let gpu = network_outputs::<G>(device, kernel)?;
        // The input on which the kernel is furthest from the CPU, as a share of the
        // greatest logit, for the kernel's line.
        let mut furthest: Option<(f32, String)> = None;
        for ((input, cpu_plain, cpu_stages), (_, gpu_plain, gpu_stages)) in cpu.iter().zip(&gpu) {
            let (greatest, scale) = greatest_and_scale(cpu_plain, gpu_plain);
            eprintln!(
                "{}, input {input}: greatest difference {greatest:e} against values up to {scale:e}",
                kernel.name()
            );
            // Holding the stages must not change the output of either backend.
            let (cpu_held, _) = greatest_and_scale(cpu_plain, &cpu_stages.last().unwrap().1);
            let (gpu_held, _) = greatest_and_scale(gpu_plain, &gpu_stages.last().unwrap().1);
            if furthest
                .as_ref()
                .is_none_or(|(share, _)| greatest / scale > *share)
            {
                furthest = Some((
                    greatest / scale,
                    format!(
                        "{greatest:e} against values up to {scale:e}, input {input}; holding \
                         the stages changed that output by {cpu_held:e} on the CPU and \
                         {gpu_held:e} here"
                    ),
                ));
            }
            let same = passes(recorded, cpu_plain, gpu_plain, cpu_held, gpu_held);
            if !same {
                failures.push(format!("{}, input {input}", kernel.name()));
            }
            if !same || recorded {
                eprintln!("  held against not held: cpu {cpu_held:e}, gpu {gpu_held:e}");
                for ((name, a), (_, b)) in cpu_stages.iter().zip(gpu_stages) {
                    let (greatest, scale) = greatest_and_scale(a, b);
                    eprintln!("  {name}: {greatest:e} against {scale:e}");
                }
            }
        }
        let (share, place) = furthest.unwrap_or((0.0, "no input".to_string()));
        let result = format!(
            "greatest difference {share:.3e} of the greatest logit from the CPU's ({place}), \
             where float32 is held to 1e-4 of it"
        );
        eprintln!("{}", kernel_line(tf32, kernel, &result, &paths));
    }
    assert!(failures.is_empty(), "differ: {failures:?}");
    Ok(())
}

#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
macro_rules! agreement_tests {
    ($module:ident, $backend:ty, $device:expr, $kernels:expr $(, #[$attribute:meta])?) => {
        mod $module {
            use crate::conv::ConvChoice::{Auto, Direct, Matmul};
            use anyhow::Result;
            type G = $backend;
            #[test]
            $(#[$attribute])?
            fn agree_on_the_whole_network() -> Result<()> {
                super::agree_on_the_whole_network::<G>(&$device, &$kernels)
            }
        }
    };
}
#[cfg(all(feature = "cpu", feature = "metal"))]
agreement_tests!(
    cpu_and_metal,
    burn_wgpu::Metal<f32, i32>,
    super::metal_device(),
    [Auto, Direct, Matmul]
);
#[cfg(all(feature = "cpu", feature = "cuda"))]
agreement_tests!(
    cpu_and_cuda,
    burn_cuda::Cuda<f32, i32>,
    super::cuda_device(),
    [Auto, Direct, Matmul],
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
);

// ---------------------------------------------------------------------------------------
// What a card whose tensor cores take TF32 runs of `structure` and of
// `agree_on_the_whole_network`, where there is no such card: the rule on numbers an A10G
// gave (measured 19 Nov 2026; `docs/results.md`), and the same branch of the tests on
// the backends at hand, with TF32 supposed of them.

mod as_on_a_card_with_tf32 {
    use super::*;
    use crate::conv::ConvChoice::{Auto, Direct, ImplicitGemm, Matmul};

    /// Burn's own choice and its implicit GEMM are only recorded there, and nowhere else;
    /// the kernel the others are held to is then the first float32 one; the line of a
    /// kernel says which it was.
    #[test]
    fn burns_own_choice_is_recorded_and_the_float32_kernels_are_held() {
        for choice in [Auto, Direct, ImplicitGemm, Matmul] {
            assert!(!only_recorded(false, choice));
            assert_eq!(
                only_recorded(true, choice),
                matches!(choice, Auto | ImplicitGemm)
            );
        }
        assert_eq!(held_first(&[Auto, Direct, Matmul], false), 0);
        assert_eq!(held_first(&[Auto, Direct, Matmul], true), 1);
        assert_eq!(held_first(&[Auto, Matmul], true), 1);
        assert_eq!(held_first(&[Direct, Auto, ImplicitGemm, Matmul], true), 0);
        // What a job reads out of a test's output: the line starts with the kernel's name.
        let line = kernel_line(true, Auto, "result", "paths");
        assert!(line.starts_with("auto on this device: recorded, not held to float32 ("));
        assert!(line.ends_with("): result; paths"));
        for (tf32, choice) in [(false, Auto), (true, Direct), (true, Matmul)] {
            let line = kernel_line(tf32, choice, "result", "paths");
            let start = format!("{} on this device: held to float32 (", choice.name());
            assert!(line.starts_with(&start), "{line}");
        }
    }

    /// The whole network's rule on the logits as an A10G gave them.
    #[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
    #[test]
    fn the_agreement_rule_on_what_an_a10g_gave() {
        // Input [2, 1, 16, 16, 16], logits up to 1.1762388e-2: `auto` 9.635463e-6 from the
        // CPU's, `direct` and `matmul` 3.306195e-8.
        let cpu = [1.1762388e-2f32, -2.5e-3];
        let by_tf32 = [1.1762388e-2 - 9.635463e-6, -2.5e-3];
        let by_float32 = [1.1762388e-2 - 3.306195e-8, -2.5e-3];
        assert!(!passes(false, &cpu, &by_tf32, 0.0, 0.0));
        assert!(passes(true, &cpu, &by_tf32, 0.0, 0.0));
        assert!(passes(false, &cpu, &by_float32, 0.0, 0.0));
        // Held, an output that holding the stages changed fails, on either backend.
        assert!(!passes(false, &cpu, &by_float32, 1e-9, 0.0));
        assert!(!passes(false, &cpu, &by_float32, 0.0, 1e-9));
        // Recorded, a value that is not finite still fails.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!passes(true, &cpu, &[bad, -2.5e-3], 0.0, 0.0));
        }
    }

    /// What a test says of the kernels it was given, and the two ways it can have said
    /// nothing of float32.
    #[cfg(feature = "cpu")]
    mod on_the_cpu {
        use super::*;
        type B = burn_ndarray::NdArray<f32>;
        const DEVICE: burn_ndarray::NdArrayDevice = burn_ndarray::NdArrayDevice::Cpu;

        #[test]
        fn a_test_says_which_kernels_it_holds() {
            assert_eq!(
                float32_paths::<B>(&DEVICE, &[Auto, Direct, Matmul], false),
                "held to float32 here: auto, direct, matmul (products by tuned)"
            );
            assert_eq!(
                float32_paths::<B>(&DEVICE, &[Auto, Direct, Matmul], true),
                "held to float32 here: direct, matmul (products by tuned); recorded only: \
                 auto; TF32 is only supposed of this device, to run what a card of SM 8.x \
                 runs"
            );
        }

        #[test]
        #[should_panic(expected = "is held to float32 on this device")]
        fn a_test_that_holds_no_kernel_fails() {
            float32_paths::<B>(&DEVICE, &[Auto, ImplicitGemm], true);
        }

        #[test]
        #[should_panic(expected = "the program's float32 path, matmul, is not among")]
        fn a_test_that_does_not_hold_the_programs_own_path_fails() {
            float32_paths::<B>(&DEVICE, &[Auto, Direct], true);
        }

        /// `structure` as such a card runs it, with the CPU backend's two kernels: `auto`
        /// (on this backend Burn's direct loop, and exact) is recorded against `matmul`.
        #[test]
        fn structure() -> Result<()> {
            structure_on::<B>(&DEVICE, &[Auto, Matmul], true)
        }
    }

    /// `structure` as such a card runs it, on Metal: `auto` is recorded against `direct`,
    /// and `matmul` is held to `direct`.
    #[cfg(feature = "metal")]
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
    fn metal_structure() -> Result<()> {
        structure_on::<burn_wgpu::Metal<f32, i32>>(&metal_device(), &[Auto, Direct, Matmul], true)
    }

    /// `agree_on_the_whole_network` as such a card runs it, between the CPU and Metal.
    #[cfg(all(feature = "cpu", feature = "metal"))]
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
    fn cpu_and_metal_agree_on_the_whole_network() -> Result<()> {
        agree_on_the_whole_network_on::<burn_wgpu::Metal<f32, i32>>(
            &metal_device(),
            &[Auto, Direct, Matmul],
            true,
        )
    }
}

// ---------------------------------------------------------------------------------------
// `--precision split`: the three convolutions and their sum, and the network.

/// Hands out the one tensor it was made with: the weights of one convolution.
#[cfg(any(feature = "metal", feature = "cuda"))]
struct GivenWeights(Vec<f32>);
#[cfg(any(feature = "metal", feature = "cuda"))]
impl crate::model::WeightSource for GivenWeights {
    fn take(&mut self, _name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        assert_eq!(shape.iter().product::<usize>(), self.0.len());
        Ok(self.0.clone())
    }
}

/// The convolution of `--precision split` against the definition, on each of the model's
/// 3x3x3 layers at full size, with float32 operands that have all their bits, through
/// `model::Conv` as the network runs it and with the kernels the plan names.
///
/// Each checked output is held to the definition in float64 from the float32 operands,
/// within what float32 accumulation of K products can do in any order and with any
/// rounding (K * 2^-23 of the sum of the products' magnitudes) plus the dropped terms
/// (2^-21 of it). The greatest difference is printed as a share of the greatest value:
/// on an NVIDIA card it is the tensor-core accumulator's doing. Beside it, from the same
/// operands: the main product alone, which is half's convolution, and the sum with one of
/// the two low products left out.
#[cfg(any(feature = "metal", feature = "cuda"))]
fn split_convolution<B: ConvBackend>(device: &B::Device, plan: &str) -> Result<()> {
    use crate::{
        conv::weight_channels_last,
        model::{Conv, Maker},
        split::host_parts,
    };
    use burn_tensor::{DType, FloatDType};
    let settings = crate::model::convolution::<B>(device, ConvChoice::Auto, Precision::Split)?
        .with_plan(crate::layers::named(plan)?)?;
    let maker = Maker {
        device,
        conv: settings.choice,
        precision: Precision::Split,
    };
    for (case, (channels, out, stride, [d, h, w])) in FULL_SIZE_CONVOLUTIONS.into_iter().enumerate()
    {
        let what = format!("{channels}->{out} stride {stride:?} on {d}x{h}x{w}");
        let taps = 27 * channels;
        let x = noise(d * h * w * channels, 900 + case as u64);
        let spread = 3.0 / (taps as f32).sqrt();
        // The weights as a checkpoint holds them, [O,C,3,3,3]; and channels last,
        // [O,3,3,3,C], as the definition below and the kernels read them.
        let weight: Vec<f32> = noise(out * taps, 920 + case as u64)
            .iter()
            .map(|v| v * spread)
            .collect();
        let last = weight_channels_last(&weight, out, channels, 3);
        let conv = Conv::<B>::new(
            &mut GivenWeights(weight),
            &maker,
            "layer",
            channels,
            out,
            3,
            stride,
            false,
        )?;
        let input = || tensor::<B, 5>(&x, [1, d, h, w, channels], device);
        let y = conv.forward_last(input(), &settings)?;
        let [od, oh, ow] = [
            (d - 1) / stride[0] + 1,
            (h - 1) / stride[1] + 1,
            (w - 1) / stride[2] + 1,
        ];
        assert_eq!(y.dims(), [1, od, oh, ow, out], "{what}");
        assert_eq!(y.dtype(), DType::F32, "{what}: the result is float32");
        let y = values(y)?;
        // The pieces, by the same kernels: the main product alone is half's convolution.
        let (weight_head, weight_tail) = host_parts(&last)?;
        let part = |values: &[f32]| {
            tensor::<B, 5>(values, [out, 3, 3, 3, channels], device).cast(FloatDType::F16)
        };
        let spec = settings
            .plan
            .kernel(channels, out, stride, [d, h, w])
            .copied()
            .unwrap_or_default();
        let (head, tail) = B::split_parts(input())?;
        let main = B::tensor_core_conv3d_as(head.clone(), part(&weight_head), stride, &spec)?;
        let first = B::tensor_core_conv3d_as(tail, part(&weight_head), stride, &spec)?;
        let second = B::tensor_core_conv3d_as(head, part(&weight_tail), stride, &spec)?;
        let again = values(B::split_sum(main.clone(), first.clone(), second)?)?;
        assert!(
            again == y,
            "{what}: the pieces do not add up to the network's convolution"
        );
        // With the second low product left out, added on the host as the kernel adds.
        let (half, first) = (values(main)?, values(first)?);
        let one_left_out: Vec<f32> = half
            .iter()
            .zip(&first)
            .map(|(main, first)| main + first * crate::split::TAIL_SCALE_BACK)
            .collect();
        let (mut greatest, mut scale, mut worst_share) = (0f64, 0f64, 0f64);
        let (mut greatest_left_out, mut greatest_half) = (0f64, 0f64);
        let mut patch = vec![0f32; taps];
        for [z, row, column] in sampled_positions([od, oh, ow], 64, 940 + case as u64) {
            // The 27 neighbours of this output position, zero outside the input.
            for tap in 0..27 {
                let (iz, iy, ix) = (
                    (z * stride[0] + tap / 9) as isize - 1,
                    (row * stride[1] + tap / 3 % 3) as isize - 1,
                    (column * stride[2] + tap % 3) as isize - 1,
                );
                let inside = (0..d as isize).contains(&iz)
                    && (0..h as isize).contains(&iy)
                    && (0..w as isize).contains(&ix);
                for c in 0..channels {
                    patch[tap * channels + c] = if inside {
                        x[((iz as usize * h + iy as usize) * w + ix as usize) * channels + c]
                    } else {
                        0.0
                    };
                }
            }
            for o in 0..out {
                let weights = &last[o * taps..(o + 1) * taps];
                let (mut definition, mut magnitude) = (0f64, 0f64);
                for i in 0..taps {
                    let product = f64::from(patch[i]) * f64::from(weights[i]);
                    definition += product;
                    magnitude += product.abs();
                }
                let index = ((z * oh + row) * ow + column) * out + o;
                let difference = (f64::from(y[index]) - definition).abs();
                let bound = (taps as f64 * 2f64.powi(-23) + 2f64.powi(-21)) * magnitude + 1e-30;
                assert!(
                    difference <= bound,
                    "{what}: output ({z},{row},{column},{o}) is {}; the definition gives {definition}, split allows {bound:e}",
                    y[index]
                );
                worst_share = worst_share.max(difference / bound);
                greatest = greatest.max(difference);
                scale = scale.max(definition.abs());
                greatest_left_out =
                    greatest_left_out.max((f64::from(one_left_out[index]) - definition).abs());
                greatest_half = greatest_half.max((f64::from(half[index]) - definition).abs());
            }
        }
        eprintln!(
            "split convolution {what} ({spec}): greatest difference from the definition {:.2e} of the greatest value ({worst_share:.4} of its bound); with one low product left out {:.2e}; the main product alone (half) {:.2e}",
            greatest / scale,
            greatest_left_out / scale,
            greatest_half / scale
        );
        // One low product is worth having, and the two worth more than float16 alone.
        assert!(
            greatest < greatest_left_out && greatest_left_out < greatest_half,
            "{what}"
        );
    }
    Ok(())
}

/// The whole network in `--precision split` against the same network in float32 on the
/// same device (its convolutions by `float32_kernel`), with the made-up weights of
/// `half_agrees_with_float32_at_full_size`, at full size: one window as the third stage's
/// pass computes it (`--plan b3`) and by `plan`, and two windows in one batch by `plan`.
///
/// Tolerance. Split forms every product to within 2^-21 of itself and adds in float32; what
/// is left is float32's accumulation, in the order and with the rounding of the device's
/// kernel. Asked: the differences of a window's logits are at root mean square at most
/// 1e-3 of the float32 logits' root mean square, and the greatest of them at most 2e-3 of
/// the greatest logit: a tenth of what half is held to, and far above what is expected
/// (the numbers are printed, with half's by the same plan for scale).
#[cfg(any(feature = "metal", feature = "cuda"))]
fn split_agrees_with_float32_at_full_size<B: ConvBackend>(
    device: &B::Device,
    float32_kernel: ConvChoice,
    plan: &str,
) -> Result<()> {
    use crate::layers::{default_plan, named};
    let shape = [1, 1, DEPTH, crate::model::WINDOW, crate::model::WINDOW];
    let x = crate::normalise(&crate::bench_input(1));
    // A second window: the first with its planes in reverse order.
    let plane = crate::model::WINDOW * crate::model::WINDOW;
    let reversed: Vec<f32> = x.chunks(plane).rev().flatten().copied().collect();
    let pair = [x.as_slice(), reversed.as_slice()].concat();
    let pair_shape = [2, 1, DEPTH, crate::model::WINDOW, crate::model::WINDOW];
    let networks = [
        (
            "float32".to_string(),
            float32_kernel,
            Precision::Float32,
            default_plan(),
        ),
        (
            "split, --plan b3".to_string(),
            ConvChoice::Auto,
            Precision::Split,
            default_plan(),
        ),
        (
            format!("split, --plan {plan}"),
            ConvChoice::Auto,
            Precision::Split,
            named(plan)?,
        ),
        (
            format!("half, --plan {plan}"),
            ConvChoice::Auto,
            Precision::Half,
            named(plan)?,
        ),
    ];
    let mut outputs = Vec::new();
    for (_, kernel, precision, half_plan) in &networks {
        let mut weights = ScaledWeights {
            state: 5,
            tensors: 0,
            parameters: 0,
        };
        let network = Studio::<B>::new(&mut weights, device, *kernel, *precision)?
            .with_half_plan(half_plan.clone())?;
        assert_eq!(
            (weights.tensors, weights.parameters),
            (TENSOR_COUNT, PARAMETER_COUNT)
        );
        assert_eq!(network.precision(), *precision);
        if *precision == Precision::Split {
            assert_eq!(network.conv(), ConvChoice::ImplicitGemm);
            let mut record = serde_json::json!({});
            network.record_split(&mut record);
            assert!(record["split_precision"].is_string() && record["half_plan"].is_object());
        }
        let plain = values(network.forward(tensor::<B, 5>(&x, shape, device))?)?;
        let both = values(network.forward(tensor::<B, 5>(&pair, pair_shape, device))?)?;
        assert_eq!(both.len(), 2 * plain.len());
        outputs.push((plain, both));
    }
    let rms =
        |v: &[f32]| (v.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
    let differences =
        |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
    let float32 = &outputs[0];
    let count = float32.0.len();
    for ((name, _, precision, _), got) in networks.iter().zip(&outputs).skip(1) {
        for (what, reference, got) in [
            ("one window", &float32.0[..], &got.0[..]),
            (
                "the first of two windows",
                &float32.1[..count],
                &got.1[..count],
            ),
            (
                "the second of two windows",
                &float32.1[count..],
                &got.1[count..],
            ),
        ] {
            assert!(got.iter().all(|v| v.is_finite()));
            let (greatest, scale) = greatest_and_scale(reference, got);
            let (size, noise) = (rms(reference), rms(&differences(reference, got)));
            eprintln!(
                "{name} against float32 ({}), {what}: greatest difference {:.3e} of the greatest logit, root mean square of the differences {:.3e} of the logits'",
                float32_kernel.name(),
                greatest / scale,
                noise / size
            );
            if *precision == Precision::Split {
                assert!(
                    size > 0.0 && noise <= 1e-3 * size,
                    "{name}, {what}: {noise:e} at root mean square, more than 1e-3 of {size:e}"
                );
                assert!(
                    greatest <= 2e-3 * scale,
                    "{name}, {what}: {greatest:e}, more than 2e-3 of {scale:e}"
                );
            }
        }
    }
    Ok(())
}

macro_rules! split_tests {
    ($module:ident, $backend:ty, $device:expr, $float32_kernel:expr, $plan:expr $(, #[$attribute:meta])?) => {
        mod $module {
            use anyhow::Result;
            type B = $backend;
            #[test]
            $(#[$attribute])?
            fn split_convolution() -> Result<()> {
                super::split_convolution::<B>(&$device, $plan)
            }
            #[test]
            $(#[$attribute])?
            fn split_agrees_with_float32_at_full_size() -> Result<()> {
                super::split_agrees_with_float32_at_full_size::<B>(&$device, $float32_kernel, $plan)
            }
            #[test]
            $(#[$attribute])?
            fn self_check_passes_in_split() -> Result<()> {
                super::self_check_passes::<B>(
                    &$device,
                    crate::conv::ConvChoice::Auto,
                    crate::conv::Precision::Split,
                    $plan,
                )
            }
        }
    };
}
// On Metal by the fourth stage's plan; on CUDA by that with the T4's kernels.
#[cfg(feature = "metal")]
split_tests!(
    metal_split,
    burn_wgpu::Metal<f32, i32>,
    super::metal_device(),
    crate::conv::ConvChoice::ImplicitGemm,
    "r4",
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
);
#[cfg(feature = "cuda")]
split_tests!(
    cuda_split,
    burn_cuda::Cuda<f32, i32>,
    super::cuda_device(),
    crate::conv::ConvChoice::Matmul,
    "r4-t4",
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
);
