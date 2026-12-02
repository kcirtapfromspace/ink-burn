//! The self-check: before the first forward pass, every kernel path the run will use is run
//! once at the model's own shapes on operands made here, and its result is compared with a
//! result computed another way. A path that disagrees stops the run and names its kernel.
//! The shapes are the model's declaration (`layers::Model`); a model adds the paths that
//! are its own (`run_with`).
//!
//! It exists because of a fault this port met: on an A10G (SM 8.6) Burn 0.21's matmul
//! autotuner kept, for a product of the `matmul` convolution, a tensor-core kernel that
//! returned wrong values, and nothing between the kernel and the finished map noticed
//! (`product`). The operator tests run on small shapes and on whatever card the tests are
//! run on; this check runs on the card, at the shapes and on the kernels of the run itself.
//!
//! It runs before the checkpoint is loaded, and it reads every convolution's input back
//! afterwards: a kernel that writes where it should only read is caught too. What it cannot catch is a kernel whose result depends on what
//! else the device's memory holds, as the one above did (it read memory it had not
//! filled): such a kernel may be right when it is checked. That fault is met by not
//! using Burn's matmul autotuner where it can keep such a kernel (`product`,
//! `ops::by_matrix_product`), not by this check.
//!
//! What is compared with what:
//! - a convolution (the model's 3x3x3 shapes and its 1x1x1 ones, through the very code the
//!   network runs: `ops::Conv`) with Burn's direct convolution, a plain loop, on the same
//!   device, every value; and both with sums made on the host in float64 at sixteen output
//!   positions of the first and the last sample of the batch. Where the path is itself the
//!   direct loop, the host's sums alone decide;
//! - GroupNorm with SiLU and the upsamplings (the model's shapes), each with the host's
//!   float64, every value.
//!
//! For the 3x3x3 convolutions of half precision the test operands have ten significant
//! bits, so that the cast to float16 changes nothing and the direct loop, given the same
//! numbers in float32, must agree to float32's rounding. For every float32 convolution
//! (in half, the 1x1x1 ones) they have all their bits, and one that agrees with the direct
//! loop only to about one part in a thousand is one that multiplied on the tensor cores in
//! TF32: where Burn's own choice may do that
//! (`--conv auto`, `--conv implicit-gemm` on SM 8.0 and later) it is recorded as `tf32`,
//! everywhere else it is a disagreement.
//!
//! For the 3x3x3 convolutions of `--precision split` the test operands have a float16 head
//! of few bits and a remainder beside it (`coarse_head`): the main product of the heads
//! then adds up exactly in float32 in any order and with any rounding, so that what is left
//! between the result and the host's float64 sums of the full operands is the remainders'
//! doing alone, and the result is held to them a hundred times tighter than a float32
//! path (`SPLIT_TOLERANCE`). GroupNorm before such a convolution hands on two float16
//! parts; they are read back, put together and held to float32's tolerance.
use crate::{
    conv::{ConvBackend, ConvChoice, Precision},
    layers::{Model, NormKind, Other, UpsampleKind, Upsampling},
    ops::{
        Conv, Convolution, Maker, Norm, WeightSource, by_matrix_product, tensor, upsample_to,
        upsample_to_last,
    },
    product::noise,
    split_mix,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use burn_tensor::{Tensor, ops::ConvOptions};
use serde_json::{Value, json};
use std::{collections::HashMap, time::Instant};

/// The greatest difference allowed where both sides compute in float32, as a share of the
/// reference's greatest value. Float32 sums of up to 17,280 products in two orders were
/// measured at most 7e-6 of it apart (`burn-job-6/README.md`).
pub const FLOAT32_TOLERANCE: f64 = 1e-4;
/// The same where Burn's own choice may have multiplied in TF32 (ten bits of mantissa):
/// measured 2.7e-4 with operands rounded to TF32 and 8e-4 with operands cut to it, on an
/// A10G.
pub const TF32_TOLERANCE: f64 = 3e-3;
/// The same for a result written in float16 (the fused GroupNorm before a 3x3x3
/// convolution): half a unit of float16's last place is 4.9e-4 of a value.
pub const FLOAT16_RESULT_TOLERANCE: f64 = 1e-3;
/// The same for a 3x3x3 convolution of `--precision split` against the host's float64 sums,
/// on operands whose head products add up exactly (`coarse_head`). What may differ: the
/// product of the two remainders (2^-24 of a product with these operands), a remainder's
/// last bit (2^-23), the two low convolutions' own float32 sums (2^-11 of the result's)
/// and one float32 rounding of the result (2^-24 of it, 6e-8): about 1e-7 in all. One low
/// product left out would show as about 1e-5, float16 operands as about 1e-4.
pub const SPLIT_TOLERANCE: f64 = 1e-6;
/// Output positions a convolution is summed at on the host, in each of two windows.
const HOST_POSITIONS: usize = 16;
/// Output channels summed at each of them, at most.
const HOST_CHANNELS: usize = 48;

/// `v` with ten significant bits: exact in float16 (and in TF32). Values too small for
/// float16's normal range become zero.
pub(crate) fn ten_bits(v: f32) -> f32 {
    if v.abs() < 6.2e-5 {
        return 0.0;
    }
    let quantum = 2f32.powi(v.abs().log2().floor() as i32 - 9);
    (v / quantum).round() * quantum
}

/// `v` (noise in -1..1) as a float32 whose float16 head has few bits and whose remainder
/// is not nothing: `a (1 + e)`, with `a` the multiple of `unit` nearest to `8 v unit`
/// (never zero, at most `8 unit` in size) and `e` drawn from `state` in
/// [0, 0.9 * 2^-12). `a (1 + e)` lies less than half a float16 step above `a` in size, so
/// its float16 head is `a` whether a device rounds to nearest or cuts.
pub(crate) fn coarse_head(v: f32, unit: f32, state: &mut u64) -> f32 {
    let mut steps = (v * 8.0).round().clamp(-8.0, 8.0);
    if steps == 0.0 {
        steps = if v < 0.0 { -1.0 } else { 1.0 };
    }
    let e = (split_mix(state) >> 40) as f32 / (1u64 << 24) as f32 * (0.9 / 4096.0);
    steps * unit * (1.0 + e)
}
/// The unit of the heads of a 3x3x3 convolution's test weights in `split`: an eighth of
/// the power of two next below the spread a trained layer's weights have. With inputs'
/// heads in eighths, every head product is a whole number of `unit / 8`, at most 64 of
/// them, and a sum of 17,280 products stays below 2^24 of them: exact in float32.
pub(crate) fn coarse_weight_unit(fan_in: usize) -> f32 {
    let spread = 3.0 / (fan_in as f32).sqrt();
    2f32.powi(spread.log2().floor() as i32) / 8.0
}

/// How the test operands of a convolution are made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operands {
    /// Noise with all its bits.
    AllBits,
    /// Ten significant bits (`ten_bits`): exact in float16.
    TenBits,
    /// A head of few bits and a remainder (`coarse_head`), for `--precision split`.
    CoarseHeads,
}

/// Test weights for `ops::Conv` and `ops::Norm`, kept so that the reference can be
/// computed from the same numbers: a convolution's of the spread a trained layer's have
/// (the result is of order one), a norm's scale about one, a shift or bias about zero.
struct TestWeights {
    seed: u64,
    operands: Operands,
    taken: HashMap<String, Vec<f32>>,
}
impl TestWeights {
    fn new(seed: u64, operands: Operands) -> Self {
        Self {
            seed,
            operands,
            taken: HashMap::new(),
        }
    }
    fn get(&self, name: &str) -> Result<&Vec<f32>> {
        self.taken
            .get(name)
            .with_context(|| format!("self-check: no test tensor {name}"))
    }
}
impl WeightSource for TestWeights {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let count = shape.iter().product::<usize>();
        self.seed += 1;
        let values: Vec<f32> = if shape.len() == 1 {
            let centre = if name.ends_with("weight") { 1.0 } else { 0.0 };
            noise(count, self.seed)
                .iter()
                .map(|v| centre + 0.25 * v)
                .collect()
        } else if self.operands == Operands::CoarseHeads {
            let unit = coarse_weight_unit(shape[1..].iter().product::<usize>());
            let mut state = self.seed.wrapping_mul(0x9E37_79B9);
            noise(count, self.seed)
                .iter()
                .map(|&v| coarse_head(v, unit, &mut state))
                .collect()
        } else {
            let spread = 3.0 / (shape[1..].iter().product::<usize>() as f32).sqrt();
            noise(count, self.seed).iter().map(|v| v * spread).collect()
        };
        let values: Vec<f32> = if self.operands == Operands::TenBits {
            values.into_iter().map(ten_bits).collect()
        } else {
            values
        };
        self.taken.insert(name.to_string(), values.clone());
        Ok(values)
    }
}

/// A tensor's values read back from the device, as float32.
pub fn read<B: ConvBackend, const D: usize>(t: Tensor<B, D>) -> Result<Vec<f32>> {
    t.into_data()
        .convert::<f32>()
        .into_vec::<f32>()
        .map_err(|e| anyhow!("self-check: reading a result back: {e:?}"))
}

/// The greatest difference between `got` and `expected`, and `expected`'s greatest value.
/// A value that is not a number is infinitely far off.
pub fn greatest<E: Copy + Into<f64>>(got: &[f32], expected: &[E]) -> (f64, f64) {
    let (mut difference, mut scale) = (0f64, 0f64);
    for (&g, &e) in got.iter().zip(expected) {
        let e: f64 = e.into();
        let d = (f64::from(g) - e).abs();
        difference = if d.is_nan() {
            f64::INFINITY
        } else {
            difference.max(d)
        };
        scale = scale.max(e.abs());
    }
    (difference, scale)
}

/// Whether a difference is within float32's rounding, within TF32's where that is allowed,
/// or a disagreement, which is an error naming the path and its kernel. `tolerance` is a
/// share of the reference's greatest value (`greatest` gives the pair).
pub fn judge(
    path: &str,
    kernel: &str,
    reference: &str,
    (difference, scale): (f64, f64),
    tolerance: f64,
    tf32_allowed: bool,
) -> Result<&'static str> {
    ensure!(
        scale.is_finite() && scale > 0.0,
        "self-check: {path}: the reference ({reference}) is empty, zero or not finite"
    );
    if difference <= tolerance * scale {
        Ok("float32")
    } else if tf32_allowed && difference <= TF32_TOLERANCE * scale {
        Ok("tf32")
    } else {
        bail!(
            "self-check REFUSED the run: {path}, computed by {kernel}, disagrees with \
             {reference}: greatest difference {difference:.4e} on values up to {scale:.4e} \
             ({:.1e} of that; {tolerance:.0e} is allowed). This kernel computes wrong values \
             on this device; nothing was read with it.",
            difference / scale
        )
    }
}

/// Positions `[z, y, x]` of an output of `size`: its corners and pseudo-random ones.
fn positions(size: [usize; 3], seed: u64) -> Vec<[usize; 3]> {
    let [d, h, w] = size;
    let mut all: Vec<[usize; 3]> = Vec::new();
    for corner in 0..8 {
        let p = [
            (corner >> 2 & 1) * (d - 1),
            (corner >> 1 & 1) * (h - 1),
            (corner & 1) * (w - 1),
        ];
        if !all.contains(&p) {
            all.push(p);
        }
    }
    let mut state = seed;
    let total = d * h * w;
    while all.len() < HOST_POSITIONS.min(total) {
        let index = (split_mix(&mut state) % total as u64) as usize;
        let p = [index / (h * w), index / w % h, index % w];
        if !all.contains(&p) {
            all.push(p);
        }
    }
    all
}

/// One convolution of the model as the network runs it, against the direct loop and the
/// host. `input` is the depth, height and width it reads.
#[allow(clippy::too_many_arguments)]
fn convolution<B: ConvBackend>(
    settings: &Convolution<B>,
    device: &B::Device,
    batch: usize,
    name: &str,
    [channels, out, k]: [usize; 3],
    stride: [usize; 3],
    input: [usize; 3],
    bias: bool,
    seed: u64,
) -> Result<Value> {
    let start = Instant::now();
    // Half and split: the channels-last pass.
    let half = settings.precision != Precision::Float32;
    let [d, h, w] = input;
    let size = [0, 1, 2].map(|axis| (input[axis] - 1) / stride[axis] + 1);
    let [od, oh, ow] = size;
    let maker = Maker {
        device,
        conv: settings.choice,
        precision: settings.precision,
    };
    // Ten bits for the convolutions that cast to float16, so that the cast is exact; all
    // the bits for the float32 ones (in half, the 1x1x1), so that TF32 would show; for
    // split's 3x3x3, heads of few bits with a remainder beside them, so that the main
    // product adds up exactly and the remainders' products are what is measured.
    let exact_in_half = settings.precision == Precision::Half && k == 3;
    let split = settings.precision == Precision::Split && k == 3;
    let operands = match (exact_in_half, split) {
        (true, _) => Operands::TenBits,
        (_, true) => Operands::CoarseHeads,
        _ => Operands::AllBits,
    };
    let mut weights = TestWeights::new(seed, operands);
    let conv = Conv::<B>::new(&mut weights, &maker, name, channels, out, k, stride, bias)?;
    let weight = weights.get(&format!("{name}.weight"))?;
    let bias = match bias {
        true => Some(weights.get(&format!("{name}.bias"))?),
        false => None,
    };
    let mut values = noise(batch * channels * d * h * w, seed + 500);
    if exact_in_half {
        values.iter_mut().for_each(|v| *v = ten_bits(*v));
    }
    if split {
        let mut state = seed + 700;
        values
            .iter_mut()
            .for_each(|v| *v = coarse_head(*v, 0.125, &mut state));
    }
    // The half pass keeps its tensors channels last.
    let x_shape = if half {
        [batch, d, h, w, channels]
    } else {
        [batch, channels, d, h, w]
    };
    let x = tensor::<B, 5>(values.clone(), x_shape, device);
    let got = read(if half {
        conv.forward_last(x.clone(), settings)?
    } else {
        conv.forward(x.clone(), settings)?
    })?;
    ensure!(
        got.len() == batch * out * od * oh * ow,
        "self-check: {name}: the result has another size"
    );
    let product = settings.product.record(settings.product_hook);
    let product = product.as_str().unwrap_or_default();
    let kernel = match (half, k, settings.choice) {
        (true, 3, _) if split => format!(
            "this port's parts kernel, three launches of cubek's implicit GEMM on float16 \
             parts of the float32 operands (kernel {}), and this port's sum kernel",
            settings
                .plan
                .kernel(channels, out, stride, input)
                .copied()
                .unwrap_or_default()
        ),
        (true, 3, _) => format!(
            "cubek's implicit GEMM on float16 operands, kernel {}",
            settings
                .plan
                .kernel(channels, out, stride, input)
                .copied()
                .unwrap_or_default()
        ),
        (true, _, _) => format!("matrix product: {product}"),
        (false, 1, conv) if by_matrix_product::<B>(conv, 1, device) => {
            format!("matrix product: {product}")
        }
        (false, _, ConvChoice::Matmul) => {
            format!("this port's gather and matrix product: {product}")
        }
        (false, _, ConvChoice::Auto) => "Burn's convolution autotuner".to_string(),
        (false, _, ConvChoice::Direct) => "Burn's direct convolution".to_string(),
        (false, _, ConvChoice::ImplicitGemm) => "Burn's implicit GEMM on float32 operands".into(),
    };
    // Where Burn itself chooses the kernel it may be a tensor-core one, which on such a
    // device multiplies float32 operands as TF32. (Its tuner's 1x1 candidate is a matrix
    // product by the matmul tuner: `burn-cubecl/src/kernel/conv/im2col.rs`.)
    let tf32_allowed = !half
        && B::tensor_cores_take_tf32(device)
        && !by_matrix_product::<B>(settings.choice, k, device)
        && matches!(settings.choice, ConvChoice::Auto | ConvChoice::ImplicitGemm);
    // The path is itself the direct loop: with --conv direct, and on a backend that has
    // no other convolution (the CPU's).
    let is_direct = !half
        && (settings.choice == ConvChoice::Direct
            || (settings.choice == ConvChoice::Auto && B::product_kernels().is_empty()));
    // What the path was only to read must still be what the host sent: a kernel that
    // writes outside its output (one a tuner tried, say) is caught here even when the
    // kernel that was kept computes rightly.
    let changed = read(x.clone())?
        .iter()
        .zip(&values)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    ensure!(
        changed == 0,
        "self-check REFUSED the run: after the {k}x{k}x{k} convolution {name} ran ({kernel}), \
         {changed} of its {} input values on the device are no longer what the host sent. \
         A kernel wrote where it was only to read; nothing was read with it.",
        values.len()
    );
    let reference = if is_direct {
        None
    } else {
        let x = if half { x.permute([0, 4, 1, 2, 3]) } else { x };
        let y = B::burn_conv3d(
            ConvChoice::Direct,
            x,
            tensor::<B, 5>(weight.clone(), [out, channels, k, k, k], device),
            bias.map(|b| tensor::<B, 1>(b.clone(), [out], device)),
            ConvOptions::new(stride, [k / 2; 3], [1; 3], 1),
        )?;
        Some(read(if half { y.permute([0, 2, 3, 4, 1]) } else { y })?)
    };
    // The host's sums.
    let taps = k * k * k;
    let at = |b: usize, c: usize, z: usize, y: usize, x: usize| -> f32 {
        if half {
            values[(((b * d + z) * h + y) * w + x) * channels + c]
        } else {
            values[(((b * channels + c) * d + z) * h + y) * w + x]
        }
    };
    let result_index = |b: usize, o: usize, [z, y, x]: [usize; 3]| -> usize {
        if half {
            (((b * od + z) * oh + y) * ow + x) * out + o
        } else {
            (((b * out + o) * od + z) * oh + y) * ow + x
        }
    };
    let channels_checked: Vec<usize> = if out <= HOST_CHANNELS {
        (0..out).collect()
    } else {
        (0..HOST_CHANNELS)
            .map(|i| i * (out - 1) / (HOST_CHANNELS - 1))
            .collect()
    };
    let mut windows = vec![0];
    if batch > 1 {
        windows.push(batch - 1);
    }
    let (mut host, mut host_got, mut host_reference) = (Vec::new(), Vec::new(), Vec::new());
    for &b in &windows {
        for position in positions(size, seed + 900) {
            for &o in &channels_checked {
                let mut sum = bias.map_or(0.0, |bias| f64::from(bias[o]));
                for c in 0..channels {
                    let row = &weight[(o * channels + c) * taps..][..taps];
                    for (tap, &wv) in row.iter().enumerate() {
                        // Kernel offset, less the padding (k / 2).
                        let iz =
                            (position[0] * stride[0] + tap / (k * k)) as isize - (k / 2) as isize;
                        let iy =
                            (position[1] * stride[1] + tap / k % k) as isize - (k / 2) as isize;
                        let ix = (position[2] * stride[2] + tap % k) as isize - (k / 2) as isize;
                        if (0..d as isize).contains(&iz)
                            && (0..h as isize).contains(&iy)
                            && (0..w as isize).contains(&ix)
                        {
                            sum += f64::from(wv)
                                * f64::from(at(b, c, iz as usize, iy as usize, ix as usize));
                        }
                    }
                }
                host.push(sum);
                let index = result_index(b, o, position);
                host_got.push(got[index]);
                if let Some(reference) = &reference {
                    host_reference.push(reference[index]);
                }
            }
        }
    }
    let path = format!(
        "the {k}x{k}x{k} convolution {name} ({channels} to {out} channels on {d}x{h}x{w}, {batch} a batch)"
    );
    let against_host = greatest(&host_got, &host);
    let mut record = json!({
        "path": path,
        "kernel": kernel,
        "host_values": host.len(),
        "host_greatest_difference": against_host.0,
    });
    let arithmetic = match &reference {
        Some(reference) => {
            let direct = "Burn's direct convolution on this device";
            // The reference itself, where the host has summed.
            judge(
                &format!("the reference of {path}"),
                direct,
                "the host's float64 sums",
                greatest(&host_reference, &host),
                FLOAT32_TOLERANCE,
                false,
            )?;
            let whole = greatest(&got, reference);
            record["reference"] = direct.into();
            record["values"] = got.len().into();
            record["greatest_difference"] = whole.0.into();
            record["greatest_value"] = whole.1.into();
            if split {
                // The sharp one: the host's sums of the full operands, where the main
                // product cannot have rounded.
                record["host_greatest_value"] = against_host.1.into();
                record["host_tolerance"] = SPLIT_TOLERANCE.into();
                judge(
                    &path,
                    &kernel,
                    "the host's float64 sums",
                    against_host,
                    SPLIT_TOLERANCE,
                    false,
                )?;
            }
            judge(
                &path,
                &kernel,
                direct,
                whole,
                FLOAT32_TOLERANCE,
                tf32_allowed,
            )?
        }
        None => {
            record["reference"] = "the host's float64 sums".into();
            record["values"] = host.len().into();
            record["greatest_difference"] = against_host.0.into();
            record["greatest_value"] = against_host.1.into();
            judge(
                &path,
                &kernel,
                "the host's float64 sums",
                against_host,
                FLOAT32_TOLERANCE,
                false,
            )?
        }
    };
    record["arithmetic"] = if split {
        "float16 parts of float32 operands (head and remainder), float32 sums".into()
    } else if exact_in_half {
        "float16 operands, float32 sums".into()
    } else {
        arithmetic.into()
    };
    record["seconds"] = start.elapsed().as_secs_f64().into();
    Ok(record)
}

/// GroupNorm (population variance, epsilon 1e-5) with SiLU in float64. `x` is `[B,C,P]`
/// (channels first) or `[B,P,C]` (`last`); the result has the same layout.
fn host_group_norm(
    x: &[f32],
    [batch, channels, positions]: [usize; 3],
    last: bool,
    groups: usize,
    weight: &[f32],
    bias: &[f32],
) -> Vec<f64> {
    let per_group = channels / groups;
    let index = |b: usize, c: usize, p: usize| {
        if last {
            (b * positions + p) * channels + c
        } else {
            (b * channels + c) * positions + p
        }
    };
    let mut out = vec![0f64; x.len()];
    let count = (per_group * positions) as f64;
    for b in 0..batch {
        for g in 0..groups {
            let members = g * per_group..(g + 1) * per_group;
            let mut sum = 0f64;
            for c in members.clone() {
                for p in 0..positions {
                    sum += f64::from(x[index(b, c, p)]);
                }
            }
            let mean = sum / count;
            let mut squares = 0f64;
            for c in members.clone() {
                for p in 0..positions {
                    squares += (f64::from(x[index(b, c, p)]) - mean).powi(2);
                }
            }
            let deviation = (squares / count + 1e-5).sqrt();
            for c in members {
                let (scale, shift) = (f64::from(weight[c]) / deviation, f64::from(bias[c]));
                for p in 0..positions {
                    let i = index(b, c, p);
                    let y = (f64::from(x[i]) - mean) * scale + shift;
                    out[i] = y / (1.0 + (-y).exp());
                }
            }
        }
    }
    out
}

/// One of the model's GroupNorms with SiLU as the network runs it, against the host.
/// `to_half`: a 3x3x3 convolution follows (the fused kernels then write float16).
fn group_norm<B: ConvBackend>(
    settings: &Convolution<B>,
    device: &B::Device,
    batch: usize,
    shape: &crate::layers::Norm,
    to_half: bool,
    seed: u64,
) -> Result<Value> {
    let start = Instant::now();
    // Half and split: the channels-last pass. In split a norm before a 3x3x3 convolution
    // hands on two float16 parts.
    let half = settings.precision != Precision::Float32;
    let parts = settings.precision == Precision::Split && to_half;
    let [d, h, w] = shape.input;
    let (channels, positions) = (shape.channels, d * h * w);
    let mut weights = TestWeights::new(seed, Operands::AllBits);
    let norm = Norm::<B>::new(&mut weights, device, shape.name, channels, shape.groups)?;
    // Channels of different spread about different centres.
    let channel = |i: usize| {
        if half {
            i % channels
        } else {
            i / positions % channels
        }
    };
    let values: Vec<f32> = noise(batch * positions * channels, seed + 500)
        .iter()
        .enumerate()
        .map(|(i, v)| v * (1 + channel(i) % 5) as f32 + (channel(i) % 3) as f32)
        .collect();
    let (got, kernel, tolerance) = if parts {
        let x = tensor::<B, 5>(values.clone(), [batch, d, h, w, channels], device);
        let (head, tail) = norm.forward_parts(x, &settings.plan)?;
        // The value the two parts stand for, rounded once more to float32 for the
        // comparison (2^-24 of it at most).
        let joined: Vec<f32> = read(head)?
            .iter()
            .zip(&read(tail)?)
            .map(|(&head, &tail)| crate::split::joined(head, tail) as f32)
            .collect();
        (
            joined,
            if settings.plan.norm == NormKind::Fused {
                "this port's fused GroupNorm kernels, the result as two float16 parts"
            } else {
                "Burn's tensor operations (its reduce autotuner), channels last, then this \
                 port's parts kernel"
            },
            FLOAT32_TOLERANCE,
        )
    } else if half {
        let x = tensor::<B, 5>(values.clone(), [batch, d, h, w, channels], device);
        let fused = settings.plan.norm == NormKind::Fused;
        (
            read(norm.forward_last(x, &settings.plan, to_half)?)?,
            match (fused, to_half) {
                (true, true) => "this port's fused GroupNorm kernels, float16 result",
                (true, false) => "this port's fused GroupNorm kernels, float32 result",
                (false, _) => "Burn's tensor operations (its reduce autotuner), channels last",
            },
            if fused && to_half {
                FLOAT16_RESULT_TOLERANCE
            } else {
                FLOAT32_TOLERANCE
            },
        )
    } else {
        let x = tensor::<B, 5>(values.clone(), [batch, channels, d, h, w], device);
        (
            read(norm.forward(x))?,
            "Burn's tensor operations (its reduce autotuner)",
            FLOAT32_TOLERANCE,
        )
    };
    let expected = host_group_norm(
        &values,
        [batch, channels, positions],
        half,
        shape.groups,
        weights.get(&format!("{}.weight", shape.name))?,
        weights.get(&format!("{}.bias", shape.name))?,
    );
    ensure!(
        got.len() == expected.len(),
        "self-check: GroupNorm {}: the result has another size",
        shape.name
    );
    let path = format!(
        "GroupNorm with SiLU {} ({channels} channels on {d}x{h}x{w}, {batch} a batch{})",
        shape.name,
        if half && to_half {
            ", before a 3x3x3 convolution"
        } else {
            ""
        }
    );
    let whole = greatest(&got, &expected);
    judge(&path, kernel, "the host's float64", whole, tolerance, false)?;
    Ok(json!({
        "path": path, "kernel": kernel, "reference": "the host's float64", "values": got.len(),
        "greatest_difference": whole.0, "greatest_value": whole.1,
        "arithmetic": if parts {
            "float32, written as two float16 parts (head and remainder)"
        } else if tolerance == FLOAT16_RESULT_TOLERANCE {
            "float32, written as float16"
        } else {
            "float32"
        },
        "seconds": start.elapsed().as_secs_f64(),
    }))
}

/// `values` of `shape` interpolated to twice the length along `axis`
/// (`align_corners=false`): output `2k` is `0.25 x[k-1] + 0.75 x[k]`, output `2k+1` is
/// `0.75 x[k] + 0.25 x[k+1]`, the border value standing in for a neighbour outside.
fn host_double(values: &[f64], shape: &mut [usize; 5], axis: usize) -> Vec<f64> {
    let n = shape[axis];
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let mut out = vec![0f64; values.len() * 2];
    for o in 0..outer {
        for i in 0..n {
            let (before, after) = (i.saturating_sub(1), (i + 1).min(n - 1));
            for r in 0..inner {
                let at = |j: usize| values[(o * n + j) * inner + r];
                out[(o * 2 * n + 2 * i) * inner + r] = 0.25 * at(before) + 0.75 * at(i);
                out[(o * 2 * n + 2 * i + 1) * inner + r] = 0.75 * at(i) + 0.25 * at(after);
            }
        }
    }
    shape[axis] = 2 * n;
    out
}

/// One upsampling of the model as the network runs it, against the host.
fn upsampling<B: ConvBackend>(
    settings: &Convolution<B>,
    device: &B::Device,
    batch: usize,
    shape: &Upsampling,
    seed: u64,
) -> Result<Value> {
    let start = Instant::now();
    let half = settings.precision != Precision::Float32;
    let (channels, [d, h, w], target) = (shape.channels, shape.from, shape.to);
    let values = noise(batch * channels * d * h * w, seed);
    let (got, kernel, mut shape, first_axis) = if half {
        let shape = [batch, d, h, w, channels];
        let x = tensor::<B, 5>(values.clone(), shape, device);
        let (y, kernel) = match settings.plan.upsample {
            UpsampleKind::Operations => (
                upsample_to_last(x, target)?,
                "Burn's tensor operations, channels last",
            ),
            UpsampleKind::Fused | UpsampleKind::UpFirst => (
                B::upsample_fused(x, target)?,
                "this port's fused upsampling kernel",
            ),
        };
        (read(y)?, kernel, shape, 1)
    } else {
        let shape = [batch, channels, d, h, w];
        let x = tensor::<B, 5>(values.clone(), shape, device);
        (
            read(upsample_to(x, target)?)?,
            "Burn's tensor operations",
            shape,
            2,
        )
    };
    let mut expected: Vec<f64> = values.iter().map(|&v| f64::from(v)).collect();
    for (axis, &length) in target.iter().enumerate() {
        if length == 2 * shape[first_axis + axis] {
            expected = host_double(&expected, &mut shape, first_axis + axis);
        }
    }
    let path = format!(
        "the upsampling of {channels} channels from {d}x{h}x{w} to {}x{}x{} ({batch} a batch)",
        target[0], target[1], target[2]
    );
    ensure!(
        got.len() == expected.len(),
        "self-check: {path}: the result has another size"
    );
    let whole = greatest(&got, &expected);
    judge(
        &path,
        kernel,
        "the host's float64",
        whole,
        FLOAT32_TOLERANCE,
        false,
    )?;
    Ok(json!({
        "path": path, "kernel": kernel, "reference": "the host's float64", "values": got.len(),
        "greatest_difference": whole.0, "greatest_value": whole.1, "arithmetic": "float32",
        "seconds": start.elapsed().as_secs_f64(),
    }))
}

/// The whole check for a network of `model`'s shapes that computes as `settings` say,
/// `batch` samples a batch. An error if any path disagrees; else the record of every path
/// and of the arithmetic the float32 products ran in.
pub fn run<B: ConvBackend>(
    settings: &Convolution<B>,
    device: &B::Device,
    batch: usize,
    model: &Model,
) -> Result<Value> {
    run_with(settings, device, batch, model, |_| Ok(Vec::new()))
}

/// `run` with the paths that are the model's own and no declaration covers (a pooling,
/// say), checked after the others. `own` is handed the source of the checks' seeds, one
/// call a path, and gives each path's record as the others have it (`path`, `kernel`,
/// `reference`, `values`, `greatest_difference`, `greatest_value`, `arithmetic`,
/// `seconds`), or the error of the path that disagrees (`judge`).
pub fn run_with<B: ConvBackend>(
    settings: &Convolution<B>,
    device: &B::Device,
    batch: usize,
    model: &Model,
    own: impl FnOnce(&mut dyn FnMut() -> u64) -> Result<Vec<Value>>,
) -> Result<Value> {
    ensure!(batch > 0, "self-check: the batch size must be positive");
    let start = Instant::now();
    let half = settings.precision != Precision::Float32;
    let mut paths = Vec::new();
    let mut seed = 31_000u64;
    let mut next_seed = || {
        seed += 1000;
        seed
    };
    for layer in &model.layers {
        paths.push(convolution(
            settings,
            device,
            batch,
            layer.name,
            [layer.channels, layer.out, 3],
            layer.stride,
            layer.input,
            false,
            next_seed(),
        )?);
    }
    // The 1x1x1 convolutions and the upsamplings, in the model's order.
    for other in &model.others {
        paths.push(match other {
            Other::Pointwise(conv) => convolution(
                settings,
                device,
                batch,
                &conv.name,
                [conv.channels, conv.out, 1],
                [1; 3],
                conv.input,
                conv.bias,
                next_seed(),
            )?,
            Other::Upsampling(shape) => upsampling(settings, device, batch, shape, next_seed())?,
        });
    }
    for shape in &model.norms {
        // In float32 a norm computes the same whatever follows it.
        let kinds: &[bool] = match (half, shape.before_3x3x3 > 0, shape.before_1x1x1 > 0) {
            (false, _, _) | (true, false, _) => &[false],
            (true, true, false) => &[true],
            (true, true, true) => &[true, false],
        };
        for &to_half in kinds {
            paths.push(group_norm(
                settings,
                device,
                batch,
                shape,
                to_half,
                next_seed(),
            )?);
        }
    }
    paths.extend(own(&mut next_seed)?);
    B::finish(device)?;

    let tf32: Vec<&str> = paths
        .iter()
        .filter(|p| p["arithmetic"] == "tf32")
        .filter_map(|p| p["path"].as_str())
        .collect();
    let split = settings.precision == Precision::Split;
    let arithmetic = if split {
        "float32 in everything but the 3x3x3 convolutions, each of which adds in float32 \
         three convolutions of float16 parts of its float32 operands (head times head, \
         remainder times head, head times remainder; the product of the two remainders is \
         left out)"
            .to_string()
    } else if half {
        "float32 in everything but the 3x3x3 convolutions, which multiply float16 operands \
         and add in float32"
            .to_string()
    } else if tf32.is_empty() {
        "float32".to_string()
    } else {
        format!(
            "tf32 in {} of the {} convolutions (Burn's own choice of a tensor-core kernel: \
             float32 operands rounded to TF32's ten bits of mantissa, float32 sums); float32 \
             in everything else",
            tf32.len(),
            model.layers.len()
                + model
                    .others
                    .iter()
                    .filter(|other| matches!(other, Other::Pointwise(_)))
                    .count()
        )
    };
    let greatest_share = paths
        .iter()
        .filter_map(|p| Some(p["greatest_difference"].as_f64()? / p["greatest_value"].as_f64()?))
        .fold(0f64, f64::max);
    let mut tolerances = json!({
        "float32": FLOAT32_TOLERANCE, "tf32_where_burn_chooses": TF32_TOLERANCE,
        "float16_result": FLOAT16_RESULT_TOLERANCE,
    });
    let mut record = json!({
        "passed": true,
        "seconds": start.elapsed().as_secs_f64(),
        "batch_size": batch,
        "paths_checked": paths.len(),
        "float32_arithmetic": arithmetic,
        "tf32_paths": tf32,
        "matrix_product": settings.product.record(settings.product_hook),
        "greatest_difference_as_a_share_of_the_greatest_value": greatest_share,
    });
    if split {
        // The split convolutions against the host's sums, the sharpest comparison made.
        let against_host = paths
            .iter()
            .filter_map(|p| {
                Some(p["host_greatest_difference"].as_f64()? / p["host_greatest_value"].as_f64()?)
            })
            .fold(0f64, f64::max);
        record["split_greatest_difference_from_the_host_as_a_share_of_the_greatest_value"] =
            against_host.into();
        tolerances["split_3x3x3_against_the_host"] = SPLIT_TOLERANCE.into();
    }
    record["tolerances_as_a_share_of_the_greatest_value"] = tolerances;
    record["paths"] = paths.into();
    Ok(record)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ten_bits_are_exact_in_float16() {
        // 1 + 2^-9 has ten significant bits and stays; 1 + 3 * 2^-12 has more and goes to
        // the nearest value that has ten, 1.
        assert_eq!(ten_bits(1.0 + 1.0 / 512.0), 1.0 + 1.0 / 512.0);
        assert_eq!(ten_bits(1.0 + 3.0 / 4096.0), 1.0);
        assert_eq!(ten_bits(-0.75), -0.75);
        assert_eq!(ten_bits(3e-5), 0.0);
        assert_eq!(ten_bits(0.0), 0.0);
        for v in noise(2000, 5) {
            let t = ten_bits(v * 0.37);
            // Ten significant bits: a whole multiple of 2^(exponent - 9) below 1024.
            if t != 0.0 {
                let quantum = 2f32.powi(t.abs().log2().floor() as i32 - 9);
                let steps = t.abs() / quantum;
                assert!(steps.fract() == 0.0 && steps <= 1024.0, "{v} {t}");
                assert!((t - v * 0.37).abs() <= quantum / 2.0 + f32::EPSILON);
            }
        }
    }

    #[test]
    fn coarse_heads_add_up_exactly() {
        use crate::split::{host_parts, nearest_float16};
        // An input's head is a nonzero multiple of 1/8 up to 1, whether float16 is reached
        // by rounding or by cutting, and a remainder is left beside it.
        let mut state = 9u64;
        let mut with_remainder = 0;
        for (index, v) in noise(4000, 7).into_iter().enumerate() {
            let x = coarse_head(v, 0.125, &mut state);
            let head = nearest_float16(x);
            let eighths = head * 8.0;
            assert!(eighths.fract() == 0.0 && eighths != 0.0 && eighths.abs() <= 8.0);
            assert!((head - v).abs() <= 0.125, "{index}: {v} became {head}");
            // Above the head in size, by less than half a float16 step (2^-11 of the
            // head's power of two): cutting gives the same head.
            let above = x.abs() - head.abs();
            let step = 2f32.powi(head.abs().log2().floor() as i32 - 10);
            assert!((0.0..step / 2.0).contains(&above), "{x} over {head}");
            with_remainder += usize::from(above > 0.0);
            let (heads, tails) = host_parts(&[x]).unwrap();
            assert_eq!(heads[0], head);
            assert_eq!(tails[0] != 0.0, above > 0.0);
        }
        assert!(with_remainder > 3900);
        // The weights' unit for layers of 1 to 640 channels: head products are whole
        // numbers of unit / 8, at most 64 of them each, and the layer's sum of them stays
        // below 2^24, where float32 holds every whole number.
        for channels in [1, 3, 40, 48, 72, 96, 192, 384, 640] {
            let fan_in = 27 * channels;
            let unit = coarse_weight_unit(fan_in);
            let spread = 3.0 / (fan_in as f32).sqrt();
            assert!(unit.log2().fract() == 0.0 && 8.0 * unit <= spread && 16.0 * unit > spread);
            assert!(64 * fan_in < 1 << 24, "{channels}");
            // Far inside float16's normal range.
            assert!(unit > 1e-3);
            let w = coarse_head(-0.3, unit, &mut state);
            assert_eq!(nearest_float16(w), -2.0 * unit);
        }
        assert_eq!(coarse_weight_unit(27), 0.5 / 8.0);
    }

    #[test]
    fn the_judge_names_what_disagrees() {
        let ok = |d: f64, tf32: bool| judge("path", "kernel", "ref", (d, 2.0), 1e-4, tf32);
        assert_eq!(ok(1e-4, false).unwrap(), "float32");
        assert_eq!(ok(2e-4, false).unwrap(), "float32");
        assert!(ok(3e-4, false).is_err());
        assert_eq!(ok(3e-4, true).unwrap(), "tf32");
        assert_eq!(ok(5e-3, true).unwrap(), "tf32");
        assert!(ok(2e-2, true).is_err());
        let error = ok(0.5, true).unwrap_err().to_string();
        assert!(error.contains("REFUSED") && error.contains("path") && error.contains("kernel"));
        assert!(ok(f64::INFINITY, true).is_err());
        // A reference of nothing but zeros proves nothing.
        assert!(judge("p", "k", "r", (0.0, 0.0), 1e-4, false).is_err());
        assert_eq!(greatest(&[1.0, f32::NAN], &[1.0f64, 2.0]).0, f64::INFINITY);
        assert_eq!(greatest(&[1.0, 2.5], &[1.0f32, -3.0]), (5.5, 3.0));
    }

    #[test]
    fn host_references_hand_worked() {
        // Doubling [0, 4] along its axis: 0, 1, 3, 4.
        let mut shape = [1, 1, 1, 1, 2];
        assert_eq!(
            host_double(&[0.0, 4.0], &mut shape, 4),
            [0.0, 1.0, 3.0, 4.0]
        );
        assert_eq!(shape, [1, 1, 1, 1, 4]);
        // Along an outer axis the inner values travel together: rows [0, 8] and [4, 0].
        let mut shape = [1, 1, 1, 2, 2];
        assert_eq!(
            host_double(&[0.0, 8.0, 4.0, 0.0], &mut shape, 3),
            [0.0, 8.0, 1.0, 6.0, 3.0, 2.0, 4.0, 0.0]
        );
        // One group of two channels on two positions, values 1, 3, 5, 7: mean 4,
        // variance 5; with weight 1 and bias 0 the first value is -3 / sqrt(5.00001).
        let x = [1.0, 3.0, 5.0, 7.0];
        let first = -3.0 / 5.00001f64.sqrt();
        for last in [false, true] {
            let y = host_group_norm(&x, [1, 2, 2], last, 1, &[1.0, 1.0], &[0.0, 0.0]);
            assert!((y[0] - first / (1.0 + (-first).exp())).abs() < 1e-12);
        }
        // Corners first, no position twice, never more than there are.
        let all = positions([2, 8, 8], 3);
        assert_eq!(all.len(), HOST_POSITIONS);
        assert_eq!(all[0], [0, 0, 0]);
        assert_eq!(all[7], [1, 7, 7]);
        assert_eq!(positions([1, 1, 2], 3), [[0, 0, 0], [0, 0, 1]]);
    }
}
