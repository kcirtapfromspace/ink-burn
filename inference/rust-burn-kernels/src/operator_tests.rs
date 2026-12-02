//! The operators on small inputs and at the sizes of a real model, against hand-worked
//! values and against plain-loop references written here from the definitions. Each test
//! runs on every backend built.
use crate::conv::{
    ConvBackend, ConvChoice, Gathers, IM2COL_LIMIT, conv1x1_last, conv3d_matmul, weight_matrix,
};
use crate::ops::{group_norm_silu, group_norm_silu_last, upsample_to, upsample_to_last};
use crate::split_mix;
use anyhow::{Result, anyhow};
use burn_tensor::{Tensor, TensorData, backend::Backend, module::conv3d, ops::ConvOptions};

/// The groups the cases are run with: gcd(32, channels), the count of the model these
/// operators were first written for.
fn group_count(channels: usize) -> usize {
    let (mut a, mut b) = (32, channels);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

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
fn assert_close(got: &[f32], expected: &[f64], tolerance: f64, what: &str) {
    assert_eq!(got.len(), expected.len(), "{what}: length");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (f64::from(g) - e).abs() <= tolerance,
            "{what}: element {i} is {g}, expected {e}"
        );
    }
}
/// Deterministic values in -1..1.
fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| (split_mix(&mut state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        .collect()
}

/// PyTorch's `upsample_trilinear3d(align_corners=false)` from its definition: for each output
/// index, source = (index + 0.5) * in/out - 0.5 clamped at 0, and the eight corners mixed.
fn trilinear_reference(x: &[f32], shape: [usize; 5], size: [usize; 3]) -> Vec<f64> {
    let [batch, channels, d, h, w] = shape;
    let corner = |output: usize, input: usize, target: usize| -> (usize, usize, f64) {
        let source = ((output as f64 + 0.5) * input as f64 / target as f64 - 0.5).max(0.0);
        let low = source.floor() as usize;
        (low, (low + 1).min(input - 1), source - low as f64)
    };
    let mut out = Vec::new();
    for n in 0..batch * channels {
        let at = |z: usize, y: usize, x_: usize| f64::from(x[((n * d + z) * h + y) * w + x_]);
        for oz in 0..size[0] {
            let (z0, z1, lz) = corner(oz, d, size[0]);
            for oy in 0..size[1] {
                let (y0, y1, ly) = corner(oy, h, size[1]);
                for ox in 0..size[2] {
                    let (x0, x1, lx) = corner(ox, w, size[2]);
                    let plane = |z: usize| {
                        (1.0 - ly) * ((1.0 - lx) * at(z, y0, x0) + lx * at(z, y0, x1))
                            + ly * ((1.0 - lx) * at(z, y1, x0) + lx * at(z, y1, x1))
                    };
                    out.push((1.0 - lz) * plane(z0) + lz * plane(z1));
                }
            }
        }
    }
    out
}

fn upsampling<B: Backend>(device: &B::Device) -> Result<()> {
    // One axis, two values: 0 and 4 become 0, 0.75*0+0.25*4, 0.25*0+0.75*4, 4.
    let x = tensor::<B, 5>(&[0.0, 4.0], [1, 1, 1, 1, 2], device);
    assert_close(
        &values(upsample_to(x, [1, 1, 4])?)?,
        &[0.0, 1.0, 3.0, 4.0],
        1e-6,
        "width of two",
    );
    // Three values 1, 5, 2: both borders repeat their value.
    let x = tensor::<B, 5>(&[1.0, 5.0, 2.0], [1, 1, 1, 1, 3], device);
    assert_close(
        &values(upsample_to(x, [1, 1, 6])?)?,
        &[1.0, 2.0, 4.0, 4.25, 2.75, 2.0],
        1e-6,
        "width of three",
    );
    // The same along height and along depth.
    let x = tensor::<B, 5>(&[1.0, 5.0, 2.0], [1, 1, 1, 3, 1], device);
    assert_close(
        &values(upsample_to(x, [1, 6, 1])?)?,
        &[1.0, 2.0, 4.0, 4.25, 2.75, 2.0],
        1e-6,
        "height of three",
    );
    let x = tensor::<B, 5>(&[1.0, 5.0, 2.0], [1, 1, 3, 1, 1], device);
    assert_close(
        &values(upsample_to(x, [6, 1, 1])?)?,
        &[1.0, 2.0, 4.0, 4.25, 2.75, 2.0],
        1e-6,
        "depth of three",
    );
    // A single value along an axis is repeated.
    let x = tensor::<B, 5>(&[7.0], [1, 1, 1, 1, 1], device);
    assert_close(
        &values(upsample_to(x, [2, 2, 2])?)?,
        &[7.0; 8],
        0.0,
        "single value",
    );
    // Depth unchanged: two planes [0,4] and [8,16], one row each. Height 1 -> 2 repeats the
    // row, width 2 -> 4 interpolates, and the planes do not mix.
    let x = tensor::<B, 5>(&[0.0, 4.0, 8.0, 16.0], [1, 1, 2, 1, 2], device);
    let up = upsample_to(x, [2, 2, 4])?;
    assert_eq!(up.dims(), [1, 1, 2, 2, 4]);
    assert_close(
        &values(up)?,
        &[
            0.0, 1.0, 3.0, 4.0, 0.0, 1.0, 3.0, 4.0, 8.0, 10.0, 14.0, 16.0, 8.0, 10.0, 14.0, 16.0,
        ],
        1e-6,
        "depth unchanged",
    );
    // All three axes doubled on v = 100 d + 10 h + w over a 2x2x2 cube: interpolation is
    // linear inside and flat outside, so each axis reads at 0, 0.25, 0.75, 1.
    let cube: Vec<f32> = (0..8)
        .map(|i| (100 * (i / 4) + 10 * (i / 2 % 2) + i % 2) as f32)
        .collect();
    let steps = [0.0, 0.25, 0.75, 1.0];
    let mut expected = Vec::new();
    for d in steps {
        for h in steps {
            for w in steps {
                expected.push(100.0 * d + 10.0 * h + w);
            }
        }
    }
    let up = upsample_to(tensor::<B, 5>(&cube, [1, 1, 2, 2, 2], device), [4, 4, 4])?;
    assert_close(&values(up)?, &expected, 1e-5, "three axes");
    // Against the definition, on noise, with batch and channels: depth doubled and unchanged.
    let shape = [2, 3, 2, 4, 5];
    let x = noise(shape.iter().product(), 7);
    for size in [[4, 8, 10], [2, 8, 10]] {
        let up = upsample_to(tensor::<B, 5>(&x, shape, device), size)?;
        assert_eq!(up.dims(), [2, 3, size[0], size[1], size[2]]);
        assert_close(
            &values(up)?,
            &trilinear_reference(&x, shape, size),
            1e-6,
            "definition",
        );
    }
    // Any other size is refused.
    let x = tensor::<B, 5>(&[0.0, 4.0], [1, 1, 1, 1, 2], device);
    assert!(upsample_to(x, [1, 1, 3]).is_err());
    Ok(())
}

/// GroupNorm then SiLU from the definition, in float64.
fn group_norm_silu_reference(
    x: &[f32],
    shape: [usize; 5],
    groups: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f64> {
    let [batch, channels, d, h, w] = shape;
    let per_channel = d * h * w;
    let per_group = channels / groups * per_channel;
    let mut out = Vec::new();
    for n in 0..batch {
        for g in 0..groups {
            let start = (n * channels + g * (channels / groups)) * per_channel;
            let group = &x[start..start + per_group];
            let mean = group.iter().map(|&v| f64::from(v)).sum::<f64>() / per_group as f64;
            let variance = group
                .iter()
                .map(|&v| (f64::from(v) - mean).powi(2))
                .sum::<f64>()
                / per_group as f64;
            for (i, &v) in group.iter().enumerate() {
                let channel = g * (channels / groups) + i / per_channel;
                let y = (f64::from(v) - mean) / (variance + 1e-5).sqrt()
                    * f64::from(weight[channel])
                    + f64::from(bias[channel]);
                out.push(y / (1.0 + (-y).exp()));
            }
        }
    }
    out
}

fn group_norm_with_silu<B: Backend>(device: &B::Device) -> Result<()> {
    // Two channels, two groups. Channel 0 holds 1, 2, 3, 4: mean 2.5, variance 1.25, so the
    // normalised values are -+1.5 and -+0.5 over sqrt(1.25001) = 1.118038461, that is
    // -+1.341635 and -+0.447212; scaled by 2 and shifted by 0.5: -2.183271, -0.394424,
    // 1.394424, 3.183271; SiLU (y / (1 + e^-y)): -0.221084, -0.158816, 1.117348, 3.056576.
    // Channel 1 is constant: it normalises to 0, becomes the shift -1, and SiLU(-1) is
    // -0.268941.
    let x = [1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0];
    let (weight, bias) = ([2.0, 3.0], [0.5, -1.0]);
    assert_eq!(group_count(2), 2);
    let y = group_norm_silu(
        tensor::<B, 5>(&x, [1, 2, 1, 2, 2], device),
        2,
        tensor::<B, 5>(&weight, [1, 2, 1, 1, 1], device),
        tensor::<B, 5>(&bias, [1, 2, 1, 1, 1], device),
    );
    let y = values(y)?;
    assert_close(
        &y,
        &[
            -0.221084, -0.158816, 1.117348, 3.056576, -0.268941, -0.268941, -0.268941, -0.268941,
        ],
        2e-6,
        "hand-worked",
    );
    assert_close(
        &y,
        &group_norm_silu_reference(&x, [1, 2, 1, 2, 2], 2, &weight, &bias),
        2e-6,
        "definition, one channel a group",
    );
    // Six channels in two groups of three, two samples: the statistics are those of a
    // group of one sample, not of a channel or of the batch.
    let shape = [2, 6, 2, 3, 4];
    assert_eq!(group_count(6), 2);
    let x: Vec<f32> = noise(shape.iter().product(), 11)
        .iter()
        .enumerate()
        .map(|(i, v)| v * (1 + i / 24 % 6) as f32 + (i / 144) as f32 * 5.0)
        .collect();
    let weight = [1.0, -0.5, 2.0, 0.25, 1.5, -1.0];
    let bias = [0.0, 0.1, -0.2, 0.3, -0.4, 0.5];
    let y = group_norm_silu(
        tensor::<B, 5>(&x, shape, device),
        2,
        tensor::<B, 5>(&weight, [1, 6, 1, 1, 1], device),
        tensor::<B, 5>(&bias, [1, 6, 1, 1, 1], device),
    );
    assert_eq!(y.dims(), shape);
    assert_close(
        &values(y)?,
        &group_norm_silu_reference(&x, shape, 2, &weight, &bias),
        1e-5,
        "definition, three channels a group",
    );
    // The model's own layouts: 16 groups of 3 channels, and 32 groups of 20 and of 24.
    for (seed, (channels, [d, h, w])) in [(48, [16, 16, 16]), (640, [2, 1, 1]), (768, [4, 2, 2])]
        .into_iter()
        .enumerate()
    {
        let shape = [2, channels, d, h, w];
        let x = noise(shape.iter().product(), 20 + seed as u64);
        let weight = noise(channels, 30 + seed as u64);
        let bias = noise(channels, 40 + seed as u64);
        let groups = group_count(channels);
        let y = group_norm_silu(
            tensor::<B, 5>(&x, shape, device),
            groups,
            tensor::<B, 5>(&weight, [1, channels, 1, 1, 1], device),
            tensor::<B, 5>(&bias, [1, channels, 1, 1, 1], device),
        );
        assert_close(
            &values(y)?,
            &group_norm_silu_reference(&x, shape, groups, &weight, &bias),
            1e-5,
            &format!("definition, {channels} channels in {groups} groups"),
        );
    }
    Ok(())
}

/// 3D cross-correlation with zero padding from its definition, in float64.
fn conv_reference(
    x: &[f32],
    x_shape: [usize; 5],
    weight: &[f32],
    w_shape: [usize; 5],
    bias: Option<&[f32]>,
    stride: [usize; 3],
    padding: usize,
) -> (Vec<f64>, [usize; 5]) {
    let [batch, c_in, d, h, w] = x_shape;
    let [c_out, _, kd, kh, kw] = w_shape;
    let size = |n: usize, k: usize, s: usize| (n + 2 * padding - k) / s + 1;
    let (od, oh, ow) = (
        size(d, kd, stride[0]),
        size(h, kh, stride[1]),
        size(w, kw, stride[2]),
    );
    let mut out = Vec::new();
    for n in 0..batch {
        for o in 0..c_out {
            for z in 0..od {
                for y in 0..oh {
                    for x_ in 0..ow {
                        let mut sum = bias.map_or(0.0, |b| f64::from(b[o]));
                        for c in 0..c_in {
                            for (k, &wv) in weight[(o * c_in + c) * kd * kh * kw..][..kd * kh * kw]
                                .iter()
                                .enumerate()
                            {
                                let iz =
                                    (z * stride[0] + k / (kh * kw)) as isize - padding as isize;
                                let iy = (y * stride[1] + k / kw % kh) as isize - padding as isize;
                                let ix = (x_ * stride[2] + k % kw) as isize - padding as isize;
                                if (0..d as isize).contains(&iz)
                                    && (0..h as isize).contains(&iy)
                                    && (0..w as isize).contains(&ix)
                                {
                                    let index =
                                        (((n * c_in + c) * d + iz as usize) * h + iy as usize) * w
                                            + ix as usize;
                                    sum += f64::from(wv) * f64::from(x[index]);
                                }
                            }
                        }
                        out.push(sum);
                    }
                }
            }
        }
    }
    (out, [batch, c_out, od, oh, ow])
}

/// One convolution by the kernel `choice` names: Burn's own, or this port's `matmul`.
#[allow(clippy::too_many_arguments)]
fn convolve<B: ConvBackend>(
    choice: ConvChoice,
    x: &[f32],
    x_shape: [usize; 5],
    weight: &[f32],
    w_shape: [usize; 5],
    bias: Option<&[f32]>,
    stride: [usize; 3],
    gathers: &Gathers<B>,
    device: &B::Device,
) -> Result<Tensor<B, 5>> {
    let [out, input, k, _, _] = w_shape;
    let x = tensor::<B, 5>(x, x_shape, device);
    let bias = bias.map(|b| tensor::<B, 1>(b, [out], device));
    if choice == ConvChoice::Matmul {
        let matrix = weight_matrix(weight, out, input, k);
        conv3d_matmul(
            x,
            tensor::<B, 2>(&matrix, [k * k * k * input, out], device),
            bias,
            k,
            stride,
            gathers,
            &B::product_kernel(device),
        )
    } else {
        B::burn_conv3d(
            choice,
            x,
            tensor::<B, 5>(weight, w_shape, device),
            bias,
            ConvOptions::new(stride, [k / 2; 3], [1; 3], 1),
        )
    }
}

/// Whether a backend must run a kernel, or may refuse it with an error (Burn's
/// implicit-GEMM kernel on a device without float32 cooperative matrices).
#[derive(Clone, Copy, PartialEq)]
enum Kernel {
    Runs(ConvChoice),
    // Only the CUDA tests name a kernel that may be refused.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    MayRefuse(ConvChoice),
}
/// A convolution to check: input shape, weight shape, bias, strides.
type Case<'a> = ([usize; 5], [usize; 5], Option<&'a [f32]>, &'a [[usize; 3]]);

// ---------------------------------------------------------------------------------------
// The convolution kernels on a device whose tensor cores take TF32.

/// Whether a test only records what the kernel `choice` gives and does not hold it to
/// float32. `tf32` is `ConvBackend::tensor_cores_take_tf32` of the device: true on an
/// NVIDIA card of SM 8.0 or later. There Burn's own choice of float32 convolution (`auto`)
/// and its implicit GEMM on float32 operands multiply on the tensor cores in TF32, about
/// ten bits of mantissa, which is not float32: on an A10G `auto` is up to 1.5e-3 from the
/// CPU's values of order one, where `direct` and `matmul` are within 5e-6
/// (measured 19 Nov 2026; `docs/results.md`). The library takes neither for a float32
/// result on such a device: its float32 path there is `matmul` with its products launched
/// as a float32 kernel by name (`product`), and Burn's direct loop is float32 everywhere.
/// So on such a device a test holds `direct` and `matmul` to the float32 bound it has, and
/// of `auto` and `implicit-gemm` it prints the greatest difference and asserts only that
/// every value is finite. On every other device every kernel is held.
fn only_recorded(tf32: bool, choice: ConvChoice) -> bool {
    tf32 && matches!(choice, ConvChoice::Auto | ConvChoice::ImplicitGemm)
}

/// Which of `kernels` a test holds to float32 on the device and which it only records
/// (`only_recorded`), in words for the test's output. A test that holds none has said
/// nothing of float32, and on a device whose tensor cores take TF32 neither has one that
/// does not hold the library's own float32 path, `matmul` by the float32 product kernel:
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
            "the tensor cores take TF32 and the library's float32 path, matmul, is not among {kernels:?}"
        );
    }
    let really = B::tensor_cores_take_tf32(device);
    if really {
        assert_eq!(
            B::product_kernel(device),
            crate::product::ProductKernel::Named(crate::product::FLOAT32_KERNEL.to_string()),
            "the tensor cores take TF32 and the library's products are not by its float32 kernel"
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

/// The greatest difference a kernel gave in a test, and where it gave it.
#[derive(Default)]
struct Greatest {
    difference: f64,
    place: String,
    results: usize,
}
impl Greatest {
    fn note(&mut self, difference: f64, place: &str) {
        self.results += 1;
        if self.results == 1 || difference > self.difference {
            self.difference = difference;
            self.place = place.to_string();
        }
    }
    /// In words; `measure` says what the difference is from and what float32 is held to.
    fn said(&self, measure: &str) -> String {
        if self.results == 0 {
            return format!("it ran in no case ({measure})");
        }
        format!(
            "greatest difference {:.3e} {measure} ({})",
            self.difference, self.place
        )
    }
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

/// A kernel's values against the definition's: held to `tolerance` (`assert_close`) or,
/// where the kernel is only recorded, asserted finite and nothing more. Either way the
/// greatest difference, for the test's output.
fn held_or_recorded(
    recorded: bool,
    got: &[f32],
    expected: &[f64],
    tolerance: f64,
    what: &str,
) -> f64 {
    if recorded {
        assert_eq!(got.len(), expected.len(), "{what}: length");
        for (i, &g) in got.iter().enumerate() {
            assert!(g.is_finite(), "{what}: element {i} is {g}, not finite");
        }
    } else {
        assert_close(got, expected, tolerance, what);
    }
    got.iter()
        .zip(expected)
        .fold(0f64, |m, (&g, &e)| m.max((f64::from(g) - e).abs()))
}

/// Every kernel the backend offers gives the convolution of the definition; a kernel it
/// cannot run says so and computes nothing else instead. On a device whose tensor cores
/// take TF32 that is asked of the float32 kernels, and what Burn's own choice and its
/// implicit GEMM give is printed (`only_recorded`).
fn convolution<B: ConvBackend>(device: &B::Device, kernels: &[Kernel]) -> Result<()> {
    convolution_on::<B>(device, kernels, B::tensor_cores_take_tf32(device))
}

/// `convolution` with `tf32` said of the device: what the device says of itself, or true
/// to run on any backend what a card of SM 8.x runs.
fn convolution_on<B: ConvBackend>(
    device: &B::Device,
    kernels: &[Kernel],
    tf32: bool,
) -> Result<()> {
    let choices: Vec<ConvChoice> = kernels
        .iter()
        .map(|kernel| match kernel {
            Kernel::Runs(choice) | Kernel::MayRefuse(choice) => *choice,
        })
        .collect();
    let paths = float32_paths::<B>(device, &choices, tf32);
    for &kernel in kernels {
        let (choice, may_refuse) = match kernel {
            Kernel::Runs(choice) => (choice, false),
            Kernel::MayRefuse(choice) => (choice, true),
        };
        let recorded = only_recorded(tf32, choice);
        let mut greatest = Greatest::default();
        // The matmul kernel once with a piece for every output plane and once whole.
        let limits = if choice == ConvChoice::Matmul {
            vec![1, IM2COL_LIMIT]
        } else {
            vec![IM2COL_LIMIT]
        };
        for limit in limits {
            let gathers = Gathers::<B>::new(limit);
            let what = format!("{} (im2col limit {limit})", choice.name());
            // (input shape, weight shape, bias, strides): the neighbour count, the model's
            // three 3x3x3 forms and its 1x1x1 form with a bias, and wider layers. The last
            // case has more than 32 output positions and more than 32 output channels at
            // every stride: Burn's implicit GEMM refuses smaller products on Metal.
            let bias = [0.25, -0.75];
            const WIDE: usize = 4;
            let cases: [Case; 5] = [
                ([1, 1, 4, 4, 4], [1, 1, 3, 3, 3], None, &[[1, 1, 1]]),
                (
                    [2, 3, 4, 6, 8],
                    [4, 3, 3, 3, 3],
                    None,
                    &[[1, 1, 1], [1, 2, 2], [2, 2, 2]],
                ),
                ([2, 3, 4, 6, 8], [2, 3, 1, 1, 1], Some(&bias), &[[1, 1, 1]]),
                (
                    [1, 16, 4, 8, 8],
                    [32, 16, 3, 3, 3],
                    None,
                    &[[1, 1, 1], [2, 2, 2]],
                ),
                (
                    [1, 8, 4, 8, 12],
                    [40, 8, 3, 3, 3],
                    None,
                    &[[1, 1, 1], [1, 2, 2], [2, 2, 2]],
                ),
            ];
            for (case, (x_shape, w_shape, bias, strides)) in cases.into_iter().enumerate() {
                let fan_in = (w_shape[1] * w_shape[2] * w_shape[3] * w_shape[4]) as f32;
                let (x, weight): (Vec<f32>, Vec<f32>) = if case == 0 {
                    // Ones through a kernel of ones: each output counts the neighbours
                    // inside the 4x4x4 cube.
                    (vec![1.0; 64], vec![1.0; 27])
                } else {
                    (
                        noise(x_shape.iter().product(), 3 + case as u64),
                        noise(w_shape.iter().product(), 5 + case as u64)
                            .iter()
                            .map(|v| v / fan_in.sqrt() * 3.0)
                            .collect(),
                    )
                };
                for &stride in strides {
                    let padding = w_shape[2] / 2;
                    let (expected, shape) =
                        conv_reference(&x, x_shape, &weight, w_shape, bias, stride, padding);
                    let y = match convolve(
                        choice, &x, x_shape, &weight, w_shape, bias, stride, &gathers, device,
                    ) {
                        Ok(y) => y,
                        Err(error)
                            if may_refuse
                                || (choice == ConvChoice::ImplicitGemm && case != WIDE) =>
                        {
                            eprintln!("{what}, case {case}: refused: {error}");
                            continue;
                        }
                        Err(error) => return Err(error),
                    };
                    assert_eq!(y.dims(), shape, "{what}, case {case}, stride {stride:?}");
                    let y = values(y)?;
                    let place = format!("{what}, case {case}, stride {stride:?}");
                    let difference = held_or_recorded(recorded, &y, &expected, 2e-5, &place);
                    greatest.note(difference, &place);
                    if recorded {
                        eprintln!("{place}: recorded: greatest difference {difference:.3e}");
                    }
                    if case == 0 && !recorded {
                        // 8 at a corner, 12 on an edge, 18 on a face, 27 inside.
                        for (index, count) in
                            [(0, 8.0), (1, 12.0), (5, 18.0), (21, 27.0), (63, 8.0)]
                        {
                            assert_eq!(y[index], count, "{what}: neighbour count at {index}");
                        }
                    }
                    if case == 1 {
                        assert_eq!(
                            shape[2..],
                            [4 / stride[0], 6 / stride[1], 8 / stride[2]],
                            "stride {stride:?} halves even sizes"
                        );
                    }
                }
            }
        }
        eprintln!(
            "{}",
            kernel_line(
                tf32,
                choice,
                &greatest.said("from the definition, where float32 is held to 2e-5"),
                &paths
            )
        );
    }
    Ok(())
}

/// Upsampling what a convolution hands on. On the CubeCL backends that is a permuted tensor
/// (stored channels last), and a tensor that later operations may change in place; with an
/// axis of length one it is the case Burn 0.21's `Tensor::stack` gets wrong (see
/// `ops::double_axis`). The reference is the definition applied to the convolution's
/// own output read back from the backend.
fn upsampling_after_convolution<B: Backend>(device: &B::Device) -> Result<()> {
    // (channels, depth/height/width, target size)
    let cases = [
        (640, [2, 1, 1], [4, 2, 2]),
        (64, [1, 1, 3], [2, 2, 6]),
        (384, [4, 2, 2], [8, 4, 4]),
        (96, [16, 8, 8], [16, 16, 16]),
    ];
    for (channels, [d, h, w], size) in cases {
        for batch in [1, 2] {
            let shape = [batch, channels, d, h, w];
            let count: usize = shape.iter().product();
            let spread = 1.0 / (channels as f32).sqrt();
            let weight: Vec<f32> = noise(channels * channels, 1)
                .iter()
                .map(|v| v * spread)
                .collect();
            let convolved = |seed: u64| -> Tensor<B, 5> {
                conv3d(
                    tensor::<B, 5>(&noise(count, seed), shape, device),
                    tensor::<B, 5>(&weight, [channels, channels, 1, 1, 1], device),
                    None,
                    ConvOptions::new([1; 3], [0; 3], [1; 3], 1),
                )
            };
            let what = format!("{channels} channels, batch {batch}, {d}x{h}x{w} to {size:?}");
            // A convolution's output as it comes.
            let x = convolved(2);
            let expected = trilinear_reference(&values(x.clone())?, shape, size);
            drop(x);
            let up = upsample_to(convolved(2), size)?;
            assert_close(&values(up)?, &expected, 2e-6, &format!("output, {what}"));
            // The sum of two of them, as a residual block leaves it.
            let x = convolved(2).add(convolved(3));
            let expected = trilinear_reference(&values(x.clone())?, shape, size);
            drop(x);
            let up = upsample_to(convolved(2).add(convolved(3)), size)?;
            assert_close(&values(up)?, &expected, 2e-6, &format!("sum, {what}"));
        }
    }
    Ok(())
}

#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn greatest_and_scale(a: &[f32], b: &[f32]) -> (f32, f32) {
    assert_eq!(a.len(), b.len());
    (
        a.iter().zip(b).fold(0f32, |m, (a, b)| m.max((a - b).abs())),
        a.iter().fold(0f32, |m, v| m.max(v.abs())),
    )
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
            .join("burn-kernels-test-tune");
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
    ($module:ident, $backend:ty, $device:expr, $kernels:expr $(, #[$attribute:meta])?) => {
        mod $module {
            #[allow(unused_imports)]
            use super::Kernel::{MayRefuse, Runs};
            #[allow(unused_imports)]
            use crate::conv::ConvChoice::{Auto, Direct, ImplicitGemm, Matmul};
            use anyhow::Result;
            type B = $backend;
            #[test]
            $(#[$attribute])?
            fn upsampling() -> Result<()> {
                super::upsampling::<B>(&$device)
            }
            #[test]
            $(#[$attribute])?
            fn group_norm_with_silu() -> Result<()> {
                super::group_norm_with_silu::<B>(&$device)
            }
            #[test]
            $(#[$attribute])?
            fn convolution() -> Result<()> {
                super::convolution::<B>(&$device, &$kernels)
            }
            #[test]
            $(#[$attribute])?
            fn upsampling_after_convolution() -> Result<()> {
                super::upsampling_after_convolution::<B>(&$device)
            }
            #[test]
            $(#[$attribute])?
            fn group_norm_with_silu_channels_last() -> Result<()> {
                super::group_norm_with_silu_channels_last::<B>(&$device)
            }
            #[test]
            $(#[$attribute])?
            fn upsampling_channels_last() -> Result<()> {
                super::upsampling_channels_last::<B>(&$device)
            }
            #[test]
            $(#[$attribute])?
            fn convolution_1x1_channels_last() -> Result<()> {
                super::convolution_1x1_channels_last::<B>(&$device)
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
    [Runs(Auto), Runs(Direct), Runs(Matmul)]
);
// Metal runs all four on float32; Burn's implicit GEMM only where the product is not small.
#[cfg(feature = "metal")]
operator_tests!(
    metal,
    burn_wgpu::Metal<f32, i32>,
    super::metal_device(),
    [Runs(Auto), Runs(Direct), Runs(ImplicitGemm), Runs(Matmul)]
);
// CUDA has cooperative matrices for float16 only: Burn's implicit GEMM may be refused there.
// On a card whose tensor cores take TF32 it runs on them, in TF32, and so does Burn's own
// choice: the convolution test only records those two there (`only_recorded`).
#[cfg(feature = "cuda")]
operator_tests!(
    cuda,
    burn_cuda::Cuda<f32, i32>,
    super::cuda_device(),
    [Runs(Auto), Runs(Direct), MayRefuse(ImplicitGemm), Runs(Matmul)],
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
);

// ---------------------------------------------------------------------------------------
// Channels last, and half precision.

/// `[B,C,D,H,W]` values in the order of `[B,D,H,W,C]`.
fn channels_last(values: &[f32], shape: [usize; 5]) -> Vec<f32> {
    let [batch, channels, d, h, w] = shape;
    let positions = d * h * w;
    let mut last = vec![0f32; values.len()];
    for n in 0..batch {
        for c in 0..channels {
            for p in 0..positions {
                last[(n * positions + p) * channels + c] =
                    values[(n * channels + c) * positions + p];
            }
        }
    }
    last
}
/// `[B,D,H,W,C]` values in the order of `[B,C,D,H,W]`; `shape` is `[B,C,D,H,W]`.
fn channels_first(values: &[f32], shape: [usize; 5]) -> Vec<f32> {
    let [batch, channels, d, h, w] = shape;
    let positions = d * h * w;
    let mut first = vec![0f32; values.len()];
    for n in 0..batch {
        for c in 0..channels {
            for p in 0..positions {
                first[(n * channels + c) * positions + p] =
                    values[(n * positions + p) * channels + c];
            }
        }
    }
    first
}
/// A `[B,C,D,H,W]` shape read channels last.
fn last_shape([batch, channels, d, h, w]: [usize; 5]) -> [usize; 5] {
    [batch, d, h, w, channels]
}

/// `group_norm_silu_last` gives GroupNorm with SiLU of the definition on a channels-last
/// tensor: the cases of `group_norm_with_silu`, and two of the model's layers at full size.
fn group_norm_with_silu_channels_last<B: Backend>(device: &B::Device) -> Result<()> {
    let run = |x: &[f32], shape: [usize; 5], groups: usize, weight: &[f32], bias: &[f32]| {
        let channels = shape[1];
        let y = group_norm_silu_last(
            tensor::<B, 5>(&channels_last(x, shape), last_shape(shape), device),
            groups,
            tensor::<B, 5>(weight, [1, 1, 1, 1, channels], device),
            tensor::<B, 5>(bias, [1, 1, 1, 1, channels], device),
        );
        assert_eq!(y.dims(), last_shape(shape));
        values(y).map(|y| channels_first(&y, shape))
    };
    // The hand-worked case of `group_norm_with_silu`.
    let x = [1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0];
    let y = run(&x, [1, 2, 1, 2, 2], 2, &[2.0, 3.0], &[0.5, -1.0])?;
    assert_close(
        &y,
        &[
            -0.221084, -0.158816, 1.117348, 3.056576, -0.268941, -0.268941, -0.268941, -0.268941,
        ],
        2e-6,
        "hand-worked, channels last",
    );
    // Groups of three channels, two samples; then the model's layouts, the first and the
    // last of them at the model's full size (16 x 128 x 128 and 2 x 8 x 8).
    let cases = [
        (6, [2, 3, 4], 2),
        (48, [16, 16, 16], 2),
        (768, [4, 2, 2], 2),
        (48, [16, 128, 128], 1),
        (640, [2, 8, 8], 1),
    ];
    for (seed, (channels, [d, h, w], batch)) in cases.into_iter().enumerate() {
        let shape = [batch, channels, d, h, w];
        let per_channel = d * h * w;
        // Channels of different spread and a different offset for each sample.
        let x: Vec<f32> = noise(shape.iter().product(), 700 + seed as u64)
            .iter()
            .enumerate()
            .map(|(i, v)| {
                v * (1 + i / per_channel % 5) as f32 + (i / (per_channel * channels)) as f32 * 3.0
            })
            .collect();
        let weight = noise(channels, 710 + seed as u64);
        let bias = noise(channels, 720 + seed as u64);
        let groups = if channels == 6 {
            2
        } else {
            group_count(channels)
        };
        let y = run(&x, shape, groups, &weight, &bias)?;
        assert_close(
            &y,
            &group_norm_silu_reference(&x, shape, groups, &weight, &bias),
            1e-5,
            &format!("channels last, {channels} channels in {groups} groups on {d}x{h}x{w}"),
        );
    }
    Ok(())
}

/// A channels-last tensor as the network's 1x1x1 convolution leaves it: computed as a
/// matrix of one row a position and then reshaped. On CUDA CubeCL pads each row of a tensor
/// it computes to a power of two of bytes, and Burn's reshape of such a tensor keeps the
/// rows where they are and gives the new axes of length one strides of its own choosing;
/// the fused kernels must read it as it lies. (A tensor made from host data is contiguous.)
fn reshaped_from_rows<B: Backend>(
    values: &[f32],
    shape: [usize; 5],
    device: &B::Device,
) -> Tensor<B, 5> {
    let rows = tensor::<B, 2>(values, [shape[..4].iter().product(), shape[4]], device);
    let zeros = rows.zeros_like();
    // Both operands live on, so their sum is a tensor of its own, laid out by the backend.
    let sum = rows.clone().add(zeros.clone());
    sum.reshape(shape)
}

/// `ConvBackend::group_norm_silu_fused` gives GroupNorm with SiLU of the definition on a
/// channels-last tensor, in float32 to the tolerance `group_norm_silu_last` is held to, and
/// in float16 to that plus float16's rounding of the result (2^-11 of it): the cases of
/// `group_norm_with_silu_channels_last`, one of every channel count of the model, and the
/// first and the last of the model's layouts at full size; each on a tensor made from host
/// data and on one computed and reshaped on the device (`reshaped_from_rows`).
fn group_norm_with_silu_fused<B: ConvBackend>(device: &B::Device) -> Result<()> {
    use burn_tensor::DType;
    let computed = std::cell::Cell::new(false);
    let run =
        |x: &[f32], shape: [usize; 5], groups: usize, weight: &[f32], bias: &[f32], half: bool| {
            let channels = shape[1];
            let (last, laid) = (channels_last(x, shape), last_shape(shape));
            let y = B::group_norm_silu_fused(
                if computed.get() {
                    reshaped_from_rows::<B>(&last, laid, device)
                } else {
                    tensor::<B, 5>(&last, laid, device)
                },
                groups,
                tensor::<B, 1>(weight, [channels], device),
                tensor::<B, 1>(bias, [channels], device),
                half,
            )?;
            assert_eq!(y.dims(), laid);
            assert_eq!(y.dtype(), if half { DType::F16 } else { DType::F32 });
            values(y).map(|y| channels_first(&y, shape))
        };
    let x = [1.0, 2.0, 3.0, 4.0, 10.0, 10.0, 10.0, 10.0];
    let y = run(&x, [1, 2, 1, 2, 2], 2, &[2.0, 3.0], &[0.5, -1.0], false)?;
    assert_close(
        &y,
        &[
            -0.221084, -0.158816, 1.117348, 3.056576, -0.268941, -0.268941, -0.268941, -0.268941,
        ],
        2e-6,
        "hand-worked, fused",
    );
    let cases = [
        (6, [2, 3, 4], 2),
        (48, [16, 16, 16], 2),
        (96, [4, 8, 4], 2),
        (192, [8, 4, 2], 3),
        (384, [4, 4, 4], 2),
        (640, [2, 2, 6], 2),
        (768, [4, 2, 2], 2),
        (1280, [1, 2, 3], 2),
        (48, [16, 128, 128], 1),
        (640, [2, 8, 8], 1),
    ];
    for (seed, (channels, [d, h, w], batch)) in cases.into_iter().enumerate() {
        let shape = [batch, channels, d, h, w];
        let per_channel = d * h * w;
        let x: Vec<f32> = noise(shape.iter().product(), 700 + seed as u64)
            .iter()
            .enumerate()
            .map(|(i, v)| {
                v * (1 + i / per_channel % 5) as f32 + (i / (per_channel * channels)) as f32 * 3.0
            })
            .collect();
        let weight = noise(channels, 710 + seed as u64);
        let bias = noise(channels, 720 + seed as u64);
        let groups = if channels == 6 {
            2
        } else {
            group_count(channels)
        };
        let reference = group_norm_silu_reference(&x, shape, groups, &weight, &bias);
        for on_device in [false, true] {
            computed.set(on_device);
            let what = format!(
                "fused, {channels} channels in {groups} groups on {d}x{h}x{w}, {batch} samples{}",
                if on_device {
                    ", computed and reshaped"
                } else {
                    ""
                }
            );
            let y = run(&x, shape, groups, &weight, &bias, false)?;
            assert_close(&y, &reference, 1e-5, &what);
            let y = run(&x, shape, groups, &weight, &bias, true)?;
            for (i, (&got, &expected)) in y.iter().zip(&reference).enumerate() {
                assert!(
                    (f64::from(got) - expected).abs() <= expected.abs() * 2f64.powi(-11) + 1e-5,
                    "{what}, float16: element {i} is {got}, expected {expected}"
                );
            }
        }
    }
    computed.set(false);
    // Groups that do not divide the channels, and parameters of another length.
    let x = || tensor::<B, 5>(&[0.0; 12], [1, 1, 1, 2, 6], device);
    let six = || tensor::<B, 1>(&[1.0; 6], [6], device);
    assert!(B::group_norm_silu_fused(x(), 4, six(), six(), false).is_err());
    let five = tensor::<B, 1>(&[1.0; 5], [5], device);
    assert!(B::group_norm_silu_fused(x(), 2, six(), five, false).is_err());
    Ok(())
}

/// `ConvBackend::upsample_fused` gives trilinear upsampling of the definition on a
/// channels-last tensor: the cases of `upsampling_channels_last`, every choice of doubled
/// axes, channel counts whose rows CubeCL pads on CUDA, and the model's last upsampling at
/// full size (depth kept, 64 x 64 to 128 x 128), there also against `upsample_to_last`.
fn upsampling_fused<B: ConvBackend>(device: &B::Device) -> Result<()> {
    for (shape, size) in [
        ([1, 1, 1, 3, 1], [1, 1, 6]),
        ([1, 1, 3, 1, 1], [1, 6, 1]),
        ([1, 3, 1, 1, 1], [6, 1, 1]),
    ] {
        let x = tensor::<B, 5>(&[1.0, 5.0, 2.0], shape, device);
        assert_close(
            &values(B::upsample_fused(x, size)?)?,
            &[1.0, 2.0, 4.0, 4.25, 2.75, 2.0],
            1e-6,
            "three values, fused",
        );
    }
    // [B,C,D,H,W] and the sizes to bring it to.
    let cases: [([usize; 5], Vec<[usize; 3]>); 5] = [
        (
            [2, 3, 2, 4, 5],
            vec![
                [4, 8, 10],
                [2, 8, 10],
                [4, 4, 10],
                [4, 8, 5],
                [4, 4, 5],
                [2, 8, 5],
                [2, 4, 10],
            ],
        ),
        ([1, 40, 2, 1, 1], vec![[4, 2, 2]]),
        ([2, 48, 3, 5, 2], vec![[6, 10, 4], [3, 10, 4]]),
        ([1, 96, 2, 3, 4], vec![[4, 6, 8]]),
        ([1, 96, 16, 64, 64], vec![[16, 128, 128]]),
    ];
    for (seed, (shape, sizes)) in cases.into_iter().enumerate() {
        let x = noise(shape.iter().product(), 40 + seed as u64);
        for size in sizes {
            let input = || tensor::<B, 5>(&channels_last(&x, shape), last_shape(shape), device);
            let up = B::upsample_fused(input(), size)?;
            let up_shape = [shape[0], shape[1], size[0], size[1], size[2]];
            assert_eq!(up.dims(), last_shape(up_shape));
            let got = values(up)?;
            let what = format!("fused upsampling of {shape:?} to {size:?}");
            if shape[1..].iter().product::<usize>() <= 100_000 {
                assert_close(
                    &channels_first(&got, up_shape),
                    &trilinear_reference(&x, shape, size),
                    1e-6,
                    &what,
                );
            }
            let separable: Vec<f64> = values(upsample_to_last(input(), size)?)?
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            assert_close(
                &got,
                &separable,
                1e-6,
                &format!("{what}, against the operations"),
            );
            // The same from a tensor computed and reshaped on the device: the same values.
            let computed =
                reshaped_from_rows::<B>(&channels_last(&x, shape), last_shape(shape), device);
            assert_eq!(
                values(B::upsample_fused(computed, size)?)?,
                got,
                "{what}, computed and reshaped"
            );
        }
    }
    // The same size is the tensor itself; any other size is refused.
    let x = || tensor::<B, 5>(&[0.0, 4.0], [1, 1, 1, 2, 1], device);
    assert_eq!(values(B::upsample_fused(x(), [1, 1, 2])?)?, [0.0, 4.0]);
    assert!(B::upsample_fused(x(), [1, 1, 3]).is_err());
    Ok(())
}

/// `upsample_to_last` gives trilinear upsampling of the definition on a channels-last tensor.
fn upsampling_channels_last<B: Backend>(device: &B::Device) -> Result<()> {
    // One axis, three values 1, 5, 2, along width, height and depth.
    for (shape, size) in [
        ([1, 1, 1, 3, 1], [1, 1, 6]),
        ([1, 1, 3, 1, 1], [1, 6, 1]),
        ([1, 3, 1, 1, 1], [6, 1, 1]),
    ] {
        let x = tensor::<B, 5>(&[1.0, 5.0, 2.0], shape, device);
        assert_close(
            &values(upsample_to_last(x, size)?)?,
            &[1.0, 2.0, 4.0, 4.25, 2.75, 2.0],
            1e-6,
            "three values, channels last",
        );
    }
    // Against the definition, on noise, with batch and channels: depth doubled and unchanged,
    // and an axis of length one.
    for (shape, sizes) in [
        ([2, 3, 2, 4, 5], vec![[4, 8, 10], [2, 8, 10]]),
        ([1, 40, 2, 1, 1], vec![[4, 2, 2]]),
    ] {
        let x = noise(shape.iter().product(), 7);
        for size in sizes {
            let up = upsample_to_last(
                tensor::<B, 5>(&channels_last(&x, shape), last_shape(shape), device),
                size,
            )?;
            let up_shape = [shape[0], shape[1], size[0], size[1], size[2]];
            assert_eq!(up.dims(), last_shape(up_shape));
            assert_close(
                &channels_first(&values(up)?, up_shape),
                &trilinear_reference(&x, shape, size),
                1e-6,
                "definition, channels last",
            );
        }
    }
    let x = tensor::<B, 5>(&[0.0, 4.0], [1, 1, 1, 2, 1], device);
    assert!(upsample_to_last(x, [1, 1, 3]).is_err());
    Ok(())
}

/// `conv1x1_last` gives the 1x1x1 convolution of the definition on a channels-last tensor,
/// with and without a bias; the last case is the model's head at full size.
fn convolution_1x1_channels_last<B: ConvBackend>(device: &B::Device) -> Result<()> {
    // Input shape as `[B,C,D,H,W]`, output channels, bias.
    type Case<'a> = ([usize; 5], usize, Option<&'a [f32]>);
    let bias = [0.25, -0.75];
    let cases: [Case; 4] = [
        ([2, 3, 4, 6, 8], 2, Some(&bias)),
        ([2, 3, 4, 6, 8], 4, None),
        ([1, 96, 4, 8, 8], 48, None),
        ([1, 48, 16, 128, 128], 1, Some(&bias[..1])),
    ];
    for (case, (x_shape, out, bias)) in cases.into_iter().enumerate() {
        let channels = x_shape[1];
        let w_shape = [out, channels, 1, 1, 1];
        let x = noise(x_shape.iter().product(), 800 + case as u64);
        let weight: Vec<f32> = noise(out * channels, 810 + case as u64)
            .iter()
            .map(|v| v / (channels as f32).sqrt() * 3.0)
            .collect();
        let (expected, shape) = conv_reference(&x, x_shape, &weight, w_shape, bias, [1; 3], 0);
        let y = conv1x1_last(
            tensor::<B, 5>(&channels_last(&x, x_shape), last_shape(x_shape), device),
            tensor::<B, 2>(
                &weight_matrix(&weight, out, channels, 1),
                [channels, out],
                device,
            ),
            bias.map(|b| tensor::<B, 1>(b, [out], device)),
            &B::product_kernel(device),
        )?;
        assert_eq!(y.dims(), last_shape(shape));
        assert_close(
            &channels_first(&values(y)?, shape),
            &expected,
            2e-5,
            &format!("1x1x1 channels last, case {case}"),
        );
    }
    // A matrix for another channel count is refused.
    let x = tensor::<B, 5>(&[0.0; 6], [1, 1, 1, 2, 3], device);
    assert!(
        conv1x1_last(
            x,
            tensor::<B, 2>(&[0.0; 4], [2, 2], device),
            None,
            &B::product_kernel(device)
        )
        .is_err()
    );
    Ok(())
}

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

/// The tensor-core convolution against the definition, on each of the model's 3x3x3
/// layers at full size, with float16 operands made on the device.
///
/// Two readings of each checked output, both in float64 from the definition:
/// - from the operands as the device rounded them to float16 (read back). The kernel may
///   differ only by adding K products up in float32: at most K * 2^-23 of the sum of the
///   products' magnitudes, whatever the order and whichever way each addition rounds.
///   This is the sharp one: it holds only if the products are exact and the accumulator
///   is float32.
/// - from the float32 operands before rounding. A float16 value is within 2^-11 of the
///   value it rounds (2^-25 absolute below float16's normal range), so a product is within
///   (2^-10 + 2^-22) |x||w| + 2^-24 (|x| + |w|), and the sum within the sum of these plus
///   the float32 accumulation above. That is float16's own bound, all errors aligned.
///
/// Then a convolution whose result float16 cannot hold shows the float32 accumulator and
/// the float32 result directly.
fn tensor_core_convolution<B: ConvBackend>(device: &B::Device) -> Result<()> {
    use burn_tensor::{DType, FloatDType};
    let half = |values: &[f32], shape: [usize; 5]| -> Tensor<B, 5> {
        tensor::<B, 5>(values, shape, device).cast(FloatDType::F16)
    };
    for (case, (channels, out, stride, [d, h, w])) in FULL_SIZE_CONVOLUTIONS.into_iter().enumerate()
    {
        let what = format!("{channels}->{out} stride {stride:?} on {d}x{h}x{w}");
        let taps = 27 * channels;
        let x = noise(d * h * w * channels, 900 + case as u64);
        let spread = 3.0 / (taps as f32).sqrt();
        let weight: Vec<f32> = noise(out * taps, 920 + case as u64)
            .iter()
            .map(|v| v * spread)
            .collect();
        // Channels last on the host: x is [1,D,H,W,C], the weights [O,3,3,3,C].
        let (x16, w16) = (
            half(&x, [1, d, h, w, channels]),
            half(&weight, [out, 3, 3, 3, channels]),
        );
        assert_eq!((x16.dtype(), w16.dtype()), (DType::F16, DType::F16));
        let (x_rounded, w_rounded) = (values(x16.clone())?, values(w16.clone())?);
        for (name, exact, rounded) in [("input", &x, &x_rounded), ("weight", &weight, &w_rounded)] {
            for (&e, &r) in exact.iter().zip(rounded) {
                assert!(
                    f64::from(e - r).abs() <= f64::from(e.abs()) * 2f64.powi(-11) + 2f64.powi(-25),
                    "{what}: {name} {e} was rounded to {r}"
                );
            }
        }
        let y = B::tensor_core_conv3d(x16, w16, stride)?;
        let [od, oh, ow] = [
            (d - 1) / stride[0] + 1,
            (h - 1) / stride[1] + 1,
            (w - 1) / stride[2] + 1,
        ];
        assert_eq!(y.dims(), [1, od, oh, ow, out], "{what}");
        assert_eq!(y.dtype(), DType::F32, "{what}: the result is float32");
        let y = values(y)?;
        let (mut worst_sharp, mut worst_definition, mut greatest) = (0f64, 0f64, 0f64);
        let mut patch = vec![0f32; taps];
        let mut patch_rounded = vec![0f32; taps];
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
                    let (value, rounded) = if inside {
                        let index =
                            ((iz as usize * h + iy as usize) * w + ix as usize) * channels + c;
                        (x[index], x_rounded[index])
                    } else {
                        (0.0, 0.0)
                    };
                    patch[tap * channels + c] = value;
                    patch_rounded[tap * channels + c] = rounded;
                }
            }
            let x_magnitude: f64 = patch.iter().map(|v| f64::from(v.abs())).sum();
            for o in 0..out {
                let row_exact = &weight[o * taps..(o + 1) * taps];
                let row_rounded = &w_rounded[o * taps..(o + 1) * taps];
                let (mut definition, mut magnitude) = (0f64, 0f64);
                let (mut from_rounded, mut rounded_magnitude) = (0f64, 0f64);
                let mut w_magnitude = 0f64;
                for i in 0..taps {
                    let product = f64::from(patch[i]) * f64::from(row_exact[i]);
                    definition += product;
                    magnitude += product.abs();
                    let product = f64::from(patch_rounded[i]) * f64::from(row_rounded[i]);
                    from_rounded += product;
                    rounded_magnitude += product.abs();
                    // Only where the kernel reads the input does a weight's rounding count.
                    if patch[i] != 0.0 {
                        w_magnitude += f64::from(row_exact[i].abs());
                    }
                }
                let got = f64::from(y[((z * oh + row) * ow + column) * out + o]);
                let accumulation = taps as f64 * 2f64.powi(-23);
                let sharp = accumulation * rounded_magnitude + 1e-30;
                let loose = (2f64.powi(-10) + 2f64.powi(-22) + accumulation) * magnitude
                    + 2f64.powi(-24) * (x_magnitude + w_magnitude)
                    + 1e-30;
                assert!(
                    (got - from_rounded).abs() <= sharp,
                    "{what}: output ({z},{row},{column},{o}) is {got}; the float16 operands give {from_rounded}, float32 accumulation allows {sharp:e}"
                );
                assert!(
                    (got - definition).abs() <= loose,
                    "{what}: output ({z},{row},{column},{o}) is {got}; the definition gives {definition}, float16 allows {loose:e}"
                );
                worst_sharp = worst_sharp.max((got - from_rounded).abs() / sharp);
                worst_definition = worst_definition.max((got - definition).abs() / loose);
                greatest = greatest.max((got - definition).abs());
            }
        }
        eprintln!(
            "tensor-core convolution {what}: greatest difference from the definition {greatest:e} ({:.3} of float16's bound); from the float16 operands' products {:.4} of float32 accumulation's bound",
            worst_definition, worst_sharp
        );
    }
    // Ones through weights of 0.75, with 1.5 at the centre tap of output 0's channel 0, on
    // the 640-channel layer: output 0 is 0.75 * 640 * n + 0.75 and the others 0.75 * 640 * n
    // for n neighbours inside. Every product and every partial sum is a multiple of 0.75
    // below 2^24, so float32 gives these exactly in any order; float16 holds no number
    // ending in .75 above 2048 (its step is 2 there, and 8 above 8192), and the least of
    // these is 3840.75.
    let (channels, out, [d, h, w]) = (640, 640, [2, 8, 8]);
    let taps = 27 * channels;
    let mut weight = vec![0.75f32; out * taps];
    weight[13 * channels] = 1.5;
    let y = B::tensor_core_conv3d(
        half(&vec![1.0; d * h * w * channels], [1, d, h, w, channels]),
        half(&weight, [out, 3, 3, 3, channels]),
        [1; 3],
    )?;
    let y = values(y)?;
    for (index, &got) in y.iter().enumerate() {
        let (position, o) = (index / out, index % out);
        let inside = |p: usize, n: usize| 3 - usize::from(p == 0) - usize::from(p == n - 1);
        let neighbours =
            inside(position / (h * w), d) * inside(position / w % h, h) * inside(position % w, w);
        let expected = 0.75 * (channels * neighbours) as f32 + if o == 0 { 0.75 } else { 0.0 };
        assert_eq!(
            got, expected,
            "position {position}, output {o}: {neighbours} neighbours"
        );
    }
    assert_eq!(y[0], 3840.75);
    assert_eq!(y[(h * w + w + 1) * out], 8640.75);
    // Float32 operands are refused: the caller casts.
    let x = tensor::<B, 5>(&[0.0; 64 * 48], [1, 4, 4, 4, 48], device);
    let w32 = tensor::<B, 5>(&vec![0.0; 48 * 27 * 48], [48, 3, 3, 3, 48], device);
    assert!(B::tensor_core_conv3d(x, w32, [1; 3]).is_err());
    Ok(())
}

macro_rules! half_tests {
    ($module:ident, $backend:ty, $device:expr $(, #[$attribute:meta])?) => {
        mod $module {
            use anyhow::Result;
            type B = $backend;
            #[test]
            $(#[$attribute])?
            fn tensor_core_convolution() -> Result<()> {
                super::tensor_core_convolution::<B>(&$device)
            }
            #[test]
            $(#[$attribute])?
            fn group_norm_with_silu_fused() -> Result<()> {
                super::group_norm_with_silu_fused::<B>(&$device)
            }
            #[test]
            $(#[$attribute])?
            fn upsampling_fused() -> Result<()> {
                super::upsampling_fused::<B>(&$device)
            }
        }
    };
}
#[cfg(feature = "metal")]
half_tests!(
    metal_half,
    burn_wgpu::Metal<f32, i32>,
    super::metal_device(),
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
);
#[cfg(feature = "cuda")]
half_tests!(
    cuda_half,
    burn_cuda::Cuda<f32, i32>,
    super::cuda_device(),
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
);

/// The CPU backend has no float16 convolution and says so.
#[cfg(feature = "cpu")]
#[test]
fn the_cpu_backend_refuses_the_tensor_core_convolution() {
    type B = burn_ndarray::NdArray<f32>;
    let device = burn_ndarray::NdArrayDevice::Cpu;
    let x = tensor::<B, 5>(&[0.0; 8 * 2], [1, 2, 2, 2, 2], &device);
    let weight = tensor::<B, 5>(&[0.0; 2 * 27 * 2], [2, 3, 3, 3, 2], &device);
    let error = B::tensor_core_conv3d(x, weight, [1; 3]).unwrap_err();
    assert!(error.to_string().contains("no float16 convolution"));
}
// ---------------------------------------------------------------------------------------
// The float32 matrix product by kernel, and the self-check.
// The float32 matrix product by kernel.

/// The float32 matrix product against the host's float64: by the kernel this port's
/// products use on the device, by Burn's own choice where that is a float32 product, and
/// on a GPU backend by cubek's naive kernel and by the float32 unit kernel a card of
/// SM 8.x is forced to. Whole numbers come
/// out exact. A name that is no kernel is refused.
fn products_by_kernel<B: ConvBackend>(device: &B::Device) -> Result<()> {
    use crate::product::{FLOAT32_KERNEL, ProductKernel, host_rows, operands, product};
    let mut kernels = vec![B::product_kernel(device)];
    // Burn's own choice is held to the host's float64 only where this port uses it: on a
    // card whose tensor cores take TF32 it is not a float32 product (`product`).
    if !B::tensor_cores_take_tf32(device) {
        kernels.push(ProductKernel::Tuned);
    }
    if B::product_kernels().is_empty() {
        // The CPU backend has one product and no names.
        assert_eq!(B::product_kernel(device), ProductKernel::Tuned);
    } else {
        for name in ["matmul_naive", FLOAT32_KERNEL] {
            assert!(B::product_kernels().iter().any(|k| k == name), "{name}");
            kernels.push(ProductKernel::Named(name.to_string()));
        }
    }
    // The last two are the model's own smallest products: the head's of one column, on
    // fewer rows, and level 4's.
    let shapes = [
        [5, 3, 2],
        [70, 54, 33],
        [300, 27, 48],
        [640, 48, 1],
        [128, 17_280, 640],
    ];
    for (case, shape) in shapes.into_iter().enumerate() {
        let [m, k, n] = shape;
        let rows: Vec<usize> = (0..m).collect();
        for pattern in ["noise", "integers"] {
            let [lhs, rhs] = operands(pattern, shape, 40 + case as u64)?;
            let expected = host_rows(&lhs, &rhs, shape, &rows);
            let scale = expected.iter().fold(0f64, |a, v| a.max(v.abs()));
            let tolerance = if pattern == "noise" {
                2e-5 * scale
            } else {
                0.0
            };
            for kernel in &kernels {
                let got = values(product(
                    tensor::<B, 2>(&lhs, [m, k], device),
                    tensor::<B, 2>(&rhs, [k, n], device),
                    kernel,
                )?)?;
                assert_close(
                    &got,
                    &expected,
                    tolerance,
                    &format!("{pattern} {shape:?} by {}", kernel.name()),
                );
            }
        }
    }
    let a = tensor::<B, 2>(&[0.0; 4], [2, 2], device);
    let unknown = ProductKernel::Named("matmul_of_no_such_name".to_string());
    assert!(product(a.clone(), a, &unknown).is_err());
    Ok(())
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_products_by_kernel() -> Result<()> {
    products_by_kernel::<burn_ndarray::NdArray<f32>>(&burn_ndarray::NdArrayDevice::Cpu)
}
#[cfg(feature = "metal")]
mod metal_check {
    use super::*;
    type B = burn_wgpu::Metal<f32, i32>;
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
    fn products_by_kernel() -> Result<()> {
        super::products_by_kernel::<B>(&metal_device())
    }
}
#[cfg(feature = "cuda")]
mod cuda_check {
    use super::*;
    type B = burn_cuda::Cuda<f32, i32>;
    #[test]
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
    fn products_by_kernel() -> Result<()> {
        super::products_by_kernel::<B>(&cuda_device())
    }
}

/// Every operator of the model at its real channel counts (on a 16x16 px window, so the
/// spatial sizes are an eighth of the real ones), on noise, the convolutions by the
/// kernel named: for comparing two backends.
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn model_operators<B: ConvBackend>(
    device: &B::Device,
    kernel: ConvChoice,
) -> Result<Vec<(String, Vec<f32>)>> {
    let mut out = Vec::new();
    let gathers = Gathers::<B>::new(IM2COL_LIMIT);
    // (input channels, output channels, kernel, stride, input depth/height/width)
    let convolutions = [
        (1, 48, 3, [1, 1, 1], [16, 16, 16]),
        (48, 48, 3, [1, 1, 1], [16, 16, 16]),
        (48, 96, 3, [1, 2, 2], [16, 16, 16]),
        (96, 96, 3, [1, 1, 1], [16, 8, 8]),
        (96, 192, 3, [2, 2, 2], [16, 8, 8]),
        (192, 192, 3, [1, 1, 1], [8, 4, 4]),
        (192, 384, 3, [2, 2, 2], [8, 4, 4]),
        (384, 384, 3, [1, 1, 1], [4, 2, 2]),
        (384, 640, 3, [2, 2, 2], [4, 2, 2]),
        (640, 640, 3, [1, 1, 1], [2, 1, 1]),
        (640, 384, 1, [1, 1, 1], [4, 2, 2]),
        (768, 384, 1, [1, 1, 1], [4, 2, 2]),
        (384, 192, 1, [1, 1, 1], [8, 4, 4]),
        (192, 96, 1, [1, 1, 1], [16, 8, 8]),
        (96, 48, 1, [1, 1, 1], [16, 16, 16]),
        (48, 1, 1, [1, 1, 1], [16, 16, 16]),
    ];
    for (seed, (input, output, k, stride, [d, h, w])) in convolutions.into_iter().enumerate() {
        let x_shape = [2, input, d, h, w];
        let w_shape = [output, input, k, k, k];
        // Weights of about 1/sqrt(fan-in), so that the outputs are of order one.
        let spread = 1.0 / ((input * k * k * k) as f32).sqrt();
        let weight: Vec<f32> = noise(w_shape.iter().product(), 100 + seed as u64)
            .iter()
            .map(|v| v * spread)
            .collect();
        let y = convolve(
            kernel,
            &noise(x_shape.iter().product(), 200 + seed as u64),
            x_shape,
            &weight,
            w_shape,
            (output == 1).then_some(&[0.5][..]),
            stride,
            &gathers,
            device,
        )?;
        out.push((
            format!("convolution {input}->{output} k{k} stride {stride:?} on {d}x{h}x{w}"),
            values(y)?,
        ));
    }
    let norms = [
        (48, [16, 16, 16]),
        (96, [16, 16, 16]),
        (96, [16, 8, 8]),
        (192, [16, 8, 8]),
        (192, [8, 4, 4]),
        (384, [8, 4, 4]),
        (384, [4, 2, 2]),
        (768, [4, 2, 2]),
        (640, [2, 1, 1]),
    ];
    for (seed, (channels, [d, h, w])) in norms.into_iter().enumerate() {
        let shape = [2, channels, d, h, w];
        let y = group_norm_silu(
            tensor::<B, 5>(
                &noise(shape.iter().product(), 300 + seed as u64),
                shape,
                device,
            ),
            group_count(channels),
            tensor::<B, 5>(
                &noise(channels, 400 + seed as u64),
                [1, channels, 1, 1, 1],
                device,
            ),
            tensor::<B, 5>(
                &noise(channels, 500 + seed as u64),
                [1, channels, 1, 1, 1],
                device,
            ),
        );
        out.push((
            format!("group norm with SiLU, {channels} channels on {d}x{h}x{w}"),
            values(y)?,
        ));
    }
    let upsamplings = [
        (640, [2, 1, 1], [4, 2, 2]),
        (384, [4, 2, 2], [8, 4, 4]),
        (192, [8, 4, 4], [16, 8, 8]),
        (96, [16, 8, 8], [16, 16, 16]),
    ];
    for (seed, (channels, [d, h, w], size)) in upsamplings.into_iter().enumerate() {
        let shape = [2, channels, d, h, w];
        let x = noise(shape.iter().product(), 600 + seed as u64);
        let y = upsample_to(tensor::<B, 5>(&x, shape, device), size)?;
        out.push((
            format!("upsampling {channels} channels from {d}x{h}x{w} to {size:?}"),
            values(y)?,
        ));
    }
    Ok(out)
}

/// Whether a GPU backend's values `b` of an operator fail against the CPU's `a`: by a
/// difference beyond 2e-5 of the greatest value (of one, if that is greater), or, where
/// the operator is a convolution by a kernel that is only recorded, by a value that is not
/// finite and by nothing else.
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn differs(recorded: bool, a: &[f32], b: &[f32]) -> bool {
    if recorded {
        return !b.iter().all(|v| v.is_finite());
    }
    let (greatest, scale) = greatest_and_scale(a, b);
    greatest.is_nan() || greatest > 2e-5 * scale.max(1.0)
}

/// A GPU backend, with each of its convolution kernels, gives the CPU backend's values
/// (Burn's direct loop) for every operator of the model at the model's channel counts. On
/// a device whose tensor cores take TF32 that is asked of the float32 kernels, and what
/// Burn's own choice gives is printed (`only_recorded`).
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn agree_on_each_operator<G: ConvBackend>(
    device: &G::Device,
    kernels: &[ConvChoice],
) -> Result<()> {
    agree_on_each_operator_on::<G>(device, kernels, G::tensor_cores_take_tf32(device))
}

/// `agree_on_each_operator` with `tf32` said of the device (`convolution_on`). Only the
/// convolutions are computed by the kernel named: the norms and the upsamplings are the
/// same operations whichever it is, and are held on every device.
#[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
fn agree_on_each_operator_on<G: ConvBackend>(
    device: &G::Device,
    kernels: &[ConvChoice],
    tf32: bool,
) -> Result<()> {
    let paths = float32_paths::<G>(device, kernels, tf32);
    let cpu = model_operators::<burn_ndarray::NdArray<f32>>(
        &burn_ndarray::NdArrayDevice::Cpu,
        ConvChoice::Direct,
    )?;
    let mut failures = Vec::new();
    for &kernel in kernels {
        let gpu = model_operators::<G>(device, kernel)?;
        let mut worst = Greatest::default();
        for ((name, a), (_, b)) in cpu.iter().zip(&gpu) {
            let (greatest, scale) = greatest_and_scale(a, b);
            eprintln!(
                "{}: {name}: greatest difference {greatest:e} against values up to {scale}",
                kernel.name()
            );
            let by_the_kernel = name.starts_with("convolution");
            if by_the_kernel {
                worst.note(
                    f64::from(greatest / scale.max(1.0)),
                    &format!("{greatest:e} against values up to {scale}, {name}"),
                );
            }
            if differs(by_the_kernel && only_recorded(tf32, kernel), a, b) {
                failures.push(format!("{}: {name}", kernel.name()));
            }
        }
        eprintln!(
            "{}",
            kernel_line(
                tf32,
                kernel,
                &worst.said(
                    "of the greatest value (of one, if that is greater) from the CPU's on a \
                     convolution, where float32 is held to 2e-5 of it"
                ),
                &paths
            )
        );
    }
    assert!(failures.is_empty(), "differ: {failures:#?}");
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
            fn agree_on_each_operator() -> Result<()> {
                super::agree_on_each_operator::<G>(&$device, &$kernels)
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
// What a card whose tensor cores take TF32 runs of the tests above, where there is no such
// card: the rule on numbers an A10G gave (measured 19 Nov 2026; `docs/results.md`),
// and the same branch of the tests on the backends at hand, with TF32 supposed of them.

mod as_on_a_card_with_tf32 {
    #[allow(unused_imports)]
    use super::Kernel::Runs;
    use super::*;
    use crate::conv::ConvChoice::{Auto, Direct, ImplicitGemm, Matmul};

    /// Burn's own choice and its implicit GEMM are only recorded there, and nowhere else;
    /// a recorded value keeps its difference; the line of a kernel says which it was.
    #[test]
    fn burns_own_choice_is_recorded_and_the_float32_kernels_are_held() {
        for choice in [Auto, Direct, ImplicitGemm, Matmul] {
            assert!(!only_recorded(false, choice));
            assert_eq!(
                only_recorded(true, choice),
                matches!(choice, Auto | ImplicitGemm)
            );
        }
        // Where the convolution test stopped on an A10G: `auto`, case 3, element 0 was
        // -0.56331646 for -0.5634627833338793. Recorded, that is a difference of 1.46e-4.
        let (got, expected) = ([-0.56331646f32], [-0.5634627833338793f64]);
        let difference = held_or_recorded(true, &got, &expected, 2e-5, "auto");
        assert!((1.4e-4..1.5e-4).contains(&difference), "{difference:e}");
        // A float32 kernel's value is held, and its difference comes back as well.
        let near = [(expected[0] + 1e-5) as f32];
        assert!(held_or_recorded(false, &near, &expected, 2e-5, "direct") <= 2e-5);
        let mut greatest = Greatest::default();
        assert!(greatest.said("from x").starts_with("it ran in no case"));
        greatest.note(3e-7, "case 1");
        greatest.note(difference, "case 3");
        greatest.note(1e-7, "case 4");
        assert!(greatest.said("from x").ends_with("from x (case 3)"));
        // What a job reads out of a test's output: the line starts with the kernel's name.
        let line = kernel_line(true, Auto, &greatest.said("from x"), "paths");
        assert!(line.starts_with("auto on this device: recorded, not held to float32 ("));
        assert!(line.ends_with("from x (case 3); paths"));
        for (tf32, choice) in [(false, Auto), (true, Direct), (true, Matmul)] {
            let line = kernel_line(tf32, choice, "result", "paths");
            let start = format!("{} on this device: held to float32 (", choice.name());
            assert!(line.starts_with(&start), "{line}");
        }
    }

    /// Held, the value an A10G gave fails, as it did there.
    #[test]
    #[should_panic(expected = "auto: element 0 is -0.56331646, expected -0.5634627833338793")]
    fn a_held_kernel_fails_on_what_tf32_gave() {
        held_or_recorded(false, &[-0.56331646], &[-0.5634627833338793], 2e-5, "auto");
    }

    /// Recorded is not unchecked: a value that is not finite fails.
    #[test]
    #[should_panic(expected = "auto: element 1 is NaN, not finite")]
    fn a_recorded_kernel_fails_on_a_value_that_is_not_finite() {
        held_or_recorded(true, &[0.5, f32::NAN], &[0.5, 0.5], 2e-5, "auto");
    }

    /// The agreement test's rule on a convolution as an A10G gave it.
    #[cfg(all(feature = "cpu", any(feature = "metal", feature = "cuda")))]
    #[test]
    fn the_agreement_rule_on_what_an_a10g_gave() {
        // 48->48 k3 on 16x16x16, values up to 1.4491253: `auto` 4.6753883e-4 from the
        // CPU's, `direct` and `matmul` 2.503395e-6.
        let cpu = [1.4491253f32, -0.25];
        let by_tf32 = [1.4491253 - 4.6753883e-4, -0.25];
        let by_float32 = [1.4491253 - 2.503395e-6, -0.25];
        assert!(differs(false, &cpu, &by_tf32));
        assert!(!differs(true, &cpu, &by_tf32));
        assert!(!differs(false, &cpu, &by_float32));
        // Recorded, a value that is not finite still fails.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(differs(true, &cpu, &[bad, -0.25]));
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
                float32_paths::<B>(&DEVICE, &[Auto, Direct, ImplicitGemm, Matmul], true),
                "held to float32 here: direct, matmul (products by tuned); recorded only: \
                 auto, implicit-gemm; TF32 is only supposed of this device, to run what a \
                 card of SM 8.x runs"
            );
        }

        #[test]
        #[should_panic(expected = "is held to float32 on this device")]
        fn a_test_that_holds_no_kernel_fails() {
            float32_paths::<B>(&DEVICE, &[Auto, ImplicitGemm], true);
        }

        #[test]
        #[should_panic(expected = "the library's float32 path, matmul, is not among")]
        fn a_test_that_does_not_hold_the_librarys_own_path_fails() {
            float32_paths::<B>(&DEVICE, &[Auto, Direct], true);
        }

        /// The convolution test as such a card runs it: `auto` (on this backend Burn's
        /// direct loop, and exact) is recorded, `direct` and `matmul` are held.
        #[test]
        fn convolution() -> Result<()> {
            convolution_on::<B>(&DEVICE, &[Runs(Auto), Runs(Direct), Runs(Matmul)], true)
        }
    }

    /// The same on Metal, with its implicit GEMM, which is recorded as well.
    #[cfg(feature = "metal")]
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
    fn metal_convolution() -> Result<()> {
        convolution_on::<burn_wgpu::Metal<f32, i32>>(
            &metal_device(),
            &[Runs(Auto), Runs(Direct), Runs(ImplicitGemm), Runs(Matmul)],
            true,
        )
    }

    /// The agreement test as such a card runs it, between the CPU and Metal.
    #[cfg(all(feature = "cpu", feature = "metal"))]
    #[test]
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
    fn cpu_and_metal_agree_on_each_operator() -> Result<()> {
        agree_on_each_operator_on::<burn_wgpu::Metal<f32, i32>>(
            &metal_device(),
            &[Auto, Direct, Matmul],
            true,
        )
    }
}

// ---------------------------------------------------------------------------------------
// `--precision split`: the two parts of a float32 tensor, their sum, and GroupNorm's parts.

/// Values of every size float16 can hold a head of, from 2^-30 to just under 61,000, both
/// signs; every third one plain noise below one, every 97th zero.
#[cfg(any(feature = "metal", feature = "cuda"))]
fn wide_values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|index| {
            let bits = split_mix(&mut state);
            let fraction = (bits >> 40) as f32 / (1u64 << 24) as f32;
            let size = if index % 97 == 0 {
                0.0
            } else if index % 3 == 0 {
                fraction
            } else {
                2f32.powf(-30.0 + 44.9 * (index % 1000) as f32 / 999.0) * (1.0 + fraction)
            };
            if bits & 1 == 0 { size } else { -size }
        })
        .collect()
}

/// `ConvBackend::split_parts` takes a float32 tensor apart as `split` says: each part a
/// float16, the two together within one unit of the value's last float32 place (2^-36
/// where float16 is subnormal), on values of every size, on a tensor from host data and on
/// one computed and reshaped on the device; and it is what Burn's own casts and operations
/// give. `ConvBackend::split_sum` is `main + (first + second) * 2^-11` in float32.
#[cfg(any(feature = "metal", feature = "cuda"))]
fn split_parts_and_sum<B: ConvBackend>(device: &B::Device) -> Result<()> {
    use crate::split::{
        TAIL_SCALE, TAIL_SCALE_BACK, host_parts, joined, nearest_float16, parts_bound,
    };
    use burn_tensor::{DType, FloatDType};
    let shape = [2, 3, 10, 20, 48];
    let count: usize = shape.iter().product();
    let x = wide_values(count, 31);
    let (host_head, host_tail) = host_parts(&x)?;
    for computed in [false, true] {
        let what = if computed {
            "computed and reshaped on the device"
        } else {
            "from host data"
        };
        let on_device = || {
            if computed {
                reshaped_from_rows::<B>(&x, shape, device)
            } else {
                tensor::<B, 5>(&x, shape, device)
            }
        };
        let (head, tail) = B::split_parts(on_device())?;
        assert_eq!((head.dims(), tail.dims()), (shape, shape), "{what}");
        assert_eq!((head.dtype(), tail.dtype()), (DType::F16, DType::F16));
        // The same from Burn's casts and tensor operations.
        let head_by_cast = on_device().cast(FloatDType::F16);
        let tail_by_operations = on_device()
            .sub(head_by_cast.clone().cast(FloatDType::F32))
            .mul_scalar(TAIL_SCALE)
            .cast(FloatDType::F16);
        let (head, tail) = (values(head)?, values(tail)?);
        assert!(
            head == values(head_by_cast)?,
            "{what}: the head is not Burn's cast"
        );
        assert!(
            tail == values(tail_by_operations)?,
            "{what}: the remainder is not what Burn's operations give"
        );
        let (mut worst, mut otherwise) = (0f64, 0usize);
        for (i, &v) in x.iter().enumerate() {
            for part in [head[i], tail[i]] {
                assert_eq!(
                    nearest_float16(part),
                    part,
                    "{what}: a part of {v} is no float16"
                );
            }
            let error = (f64::from(v) - joined(head[i], tail[i])).abs();
            assert!(
                error <= parts_bound(v),
                "{what}: {v} came apart as {} and {}, {error:e} off",
                head[i],
                tail[i]
            );
            // As a share of the value where float16 is normal for both parts (from
            // 2^-13 up); below, the bound is 2^-36 whatever the value.
            if v.abs() >= 2f32.powi(-13) {
                worst = worst.max(error / f64::from(v.abs()));
            }
            otherwise += usize::from(head[i] != host_head[i] || tail[i] != host_tail[i]);
        }
        eprintln!(
            "split parts, {what}: at most {worst:e} of a value off from 2^-13 up (2^-23 is {:e}); {otherwise} of {count} values came apart otherwise than on the host",
            2f64.powi(-23)
        );
    }
    // The sum, against float32's own in that order: the product by 2^-11 is exact, so a
    // device that contracts it with the sum gives the same bits.
    let (main, first, second) = (noise(count, 41), noise(count, 42), noise(count, 43));
    for computed in [false, true] {
        let on_device = |values: &[f32]| {
            if computed {
                reshaped_from_rows::<B>(values, shape, device)
            } else {
                tensor::<B, 5>(values, shape, device)
            }
        };
        let got = B::split_sum(on_device(&main), on_device(&first), on_device(&second))?;
        assert_eq!(got.dims(), shape);
        assert_eq!(got.dtype(), DType::F32);
        let got = values(got)?;
        let mut inexact = 0usize;
        for i in 0..count {
            let expected = main[i] + (first[i] + second[i]) * TAIL_SCALE_BACK;
            assert!(
                (got[i] - expected).abs() <= f32::EPSILON * expected.abs(),
                "sum {i}: {} for {expected}",
                got[i]
            );
            inexact += usize::from(got[i] != expected);
        }
        eprintln!(
            "split sum: {inexact} of {count} values differ in their last place from float32's sum in order"
        );
    }
    // A float16 tensor is refused (the caller hands over float32), and so are three
    // tensors of different shapes.
    assert!(B::split_parts(tensor::<B, 5>(&x, shape, device).cast(FloatDType::F16)).is_err());
    let a = tensor::<B, 5>(&[0.0; 8], [1, 1, 2, 2, 2], device);
    let b = tensor::<B, 5>(&[0.0; 4], [1, 1, 1, 2, 2], device);
    assert!(B::split_sum(a.clone(), a, b).is_err());
    Ok(())
}

/// `ConvBackend::group_norm_silu_split` hands on the float32 result of
/// `group_norm_silu_fused` as its two float16 parts: each a float16, the two together
/// within the parts' bound of the float32 kernel's value (and a unit of its last place
/// more, should the two kernels round the result differently); beside it, how many
/// values come apart otherwise than the float32 result does in `split_parts`.
#[cfg(any(feature = "metal", feature = "cuda"))]
fn group_norm_with_silu_split<B: ConvBackend>(device: &B::Device) -> Result<()> {
    use crate::split::{joined, nearest_float16, parts_bound};
    use burn_tensor::DType;
    let cases = [
        (6, [2, 3, 4], 2),
        (48, [16, 16, 16], 2),
        (640, [2, 2, 6], 2),
        (48, [16, 128, 128], 1),
        (640, [2, 8, 8], 1),
    ];
    for (seed, (channels, [d, h, w], batch)) in cases.into_iter().enumerate() {
        let shape = [batch, d, h, w, channels];
        let count: usize = shape.iter().product();
        // Channels of different spread about different centres, channels last.
        let x: Vec<f32> = noise(count, 760 + seed as u64)
            .iter()
            .enumerate()
            .map(|(i, v)| v * (1 + i % channels % 5) as f32 + (i % channels % 3) as f32)
            .collect();
        let weight: Vec<f32> = noise(channels, 770 + seed as u64)
            .iter()
            .map(|v| 1.0 + 0.25 * v)
            .collect();
        let bias: Vec<f32> = noise(channels, 780 + seed as u64)
            .iter()
            .map(|v| 0.25 * v)
            .collect();
        let groups = if channels == 6 {
            2
        } else {
            group_count(channels)
        };
        let parameters = || {
            (
                tensor::<B, 1>(&weight, [channels], device),
                tensor::<B, 1>(&bias, [channels], device),
            )
        };
        for computed in [false, true] {
            let what = format!(
                "{channels} channels in {groups} groups on {d}x{h}x{w}, {batch} samples{}",
                if computed {
                    ", computed and reshaped"
                } else {
                    ""
                }
            );
            let on_device = || {
                if computed {
                    reshaped_from_rows::<B>(&x, shape, device)
                } else {
                    tensor::<B, 5>(&x, shape, device)
                }
            };
            let (w32, b32) = parameters();
            let float32 = B::group_norm_silu_fused(on_device(), groups, w32, b32, false)?;
            let (apart_head, apart_tail) = B::split_parts(float32.clone())?;
            let (w32, b32) = parameters();
            let (head, tail) = B::group_norm_silu_split(on_device(), groups, w32, b32)?;
            assert_eq!((head.dims(), tail.dims()), (shape, shape), "{what}");
            assert_eq!((head.dtype(), tail.dtype()), (DType::F16, DType::F16));
            let (float32, head, tail) = (values(float32)?, values(head)?, values(tail)?);
            let (apart_head, apart_tail) = (values(apart_head)?, values(apart_tail)?);
            let (mut otherwise, mut worst) = (0usize, 0f64);
            for i in 0..count {
                for part in [head[i], tail[i]] {
                    assert_eq!(nearest_float16(part), part, "{what}: no float16");
                }
                let v = float32[i];
                let error = (f64::from(v) - joined(head[i], tail[i])).abs();
                assert!(
                    error <= parts_bound(v) + f64::from(v.abs()) * 2f64.powi(-23),
                    "{what}: element {i} is {v} in float32 and {} with {} in parts",
                    head[i],
                    tail[i]
                );
                if v.abs() >= 2f32.powi(-13) {
                    worst = worst.max(error / f64::from(v.abs()));
                }
                otherwise += usize::from(head[i] != apart_head[i] || tail[i] != apart_tail[i]);
            }
            eprintln!(
                "GroupNorm's parts, {what}: at most {worst:e} of a value (from 2^-13 up) from the float32 kernel's; {otherwise} of {count} values otherwise than the float32 result taken apart"
            );
        }
    }
    Ok(())
}

macro_rules! split_tests {
    ($module:ident, $backend:ty, $device:expr $(, #[$attribute:meta])?) => {
        mod $module {
            use anyhow::Result;
            type B = $backend;
            #[test]
            $(#[$attribute])?
            fn split_parts_and_sum() -> Result<()> {
                super::split_parts_and_sum::<B>(&$device)
            }
            #[test]
            $(#[$attribute])?
            fn group_norm_with_silu_split() -> Result<()> {
                super::group_norm_with_silu_split::<B>(&$device)
            }
        }
    };
}
#[cfg(feature = "metal")]
split_tests!(
    metal_split,
    burn_wgpu::Metal<f32, i32>,
    super::metal_device(),
    #[cfg_attr(not(target_os = "macos"), ignore = "Metal is on macOS")]
);
#[cfg(feature = "cuda")]
split_tests!(
    cuda_split,
    burn_cuda::Cuda<f32, i32>,
    super::cuda_device(),
    #[cfg_attr(target_os = "macos", ignore = "macOS has no CUDA")]
);

/// The CPU backend has no kernels for `--precision split` and says so.
#[cfg(feature = "cpu")]
#[test]
fn the_cpu_backend_refuses_split() {
    type B = burn_ndarray::NdArray<f32>;
    let device = burn_ndarray::NdArrayDevice::Cpu;
    let x = || tensor::<B, 5>(&[0.0; 16], [1, 2, 2, 2, 2], &device);
    let one = || tensor::<B, 1>(&[1.0; 2], [2], &device);
    for error in [
        B::split_parts(x()).unwrap_err(),
        B::split_sum(x(), x(), x()).unwrap_err(),
        B::group_norm_silu_split(x(), 1, one(), one()).unwrap_err(),
    ] {
        assert!(error.to_string().contains("--precision split"));
    }
}
