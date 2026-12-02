//! The Studio ink model on Burn: `ink-studio`'s reading of a stack, without LibTorch.
//! Tiling, blend and outputs follow `training/rust-ink-studio/src/lib.rs`.
//!
//! The kernels the model runs on are the library's (`burn-kernels`): the backends, the
//! convolution in its three precisions, the float32 product, the fused GroupNorm and
//! upsampling, the search for a layer's kernel and the self-check. This package has the
//! model (`model`), its layers and plans as the library takes them (`layers`, `plan`,
//! `selfcheck`, `product`), the reading of a stack (`infer`, `read`) and the commands.
pub mod layers;
pub mod model;
#[cfg(all(test, any(feature = "cpu", feature = "metal", feature = "cuda")))]
mod operator_tests;
pub mod plan;
pub mod product;
/// `ink-burn read`: a whole winding as one map, at several depths, in both plane orders
/// and on a moved window grid.
pub mod read;
pub mod selfcheck;

// The library's modules under the names they had when they were this crate's.
pub use burn_kernels::{BURN_VERSION, backend, conv, file_hash, median, split, write_json};
#[cfg(any(feature = "metal", feature = "cuda"))]
pub use burn_kernels::{norm, resize};

use anyhow::{Context, Result, anyhow, ensure};
use burn_tensor::{Tensor, TensorData};
use conv::{ConvBackend, ConvChoice, HALF_DESCRIPTION, Precision};
use layers::{HalfPlan, PlanFile};
use ndarray::{Array2, Array3, ArrayD};
use ndarray_npy::{read_npy, write_npy};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    time::Instant,
};

const OUTPUT: usize = 96;
const MARGIN: usize = 16;

pub fn axis_starts(length: usize, stride: usize) -> Vec<usize> {
    assert!(length > 0 && stride > 0);
    let mut starts: Vec<_> = (0..length)
        .step_by(stride)
        .chain([length.saturating_sub(OUTPUT)])
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
}
/// Pixel-centred Hann window over the 96 px output, as an outer product.
pub fn hann96() -> Vec<f32> {
    let w: Vec<f64> = (0..OUTPUT)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64 + 0.5) / 96.0).cos())
        .collect();
    (0..OUTPUT)
        .flat_map(|y| {
            let w = &w;
            (0..OUTPUT).map(move |x| (w[y] * w[x]) as f32)
        })
        .collect()
}
/// `first .. first+15`; `reverse` reverses these sixteen planes, not the whole stack.
pub fn plane_indices(depth: usize, first: usize, reverse: bool) -> Result<Vec<usize>> {
    ensure!(
        depth >= model::DEPTH && first <= depth - model::DEPTH,
        "Selected sixteen planes exceed stack depth"
    );
    let mut planes: Vec<_> = (first..first + model::DEPTH).collect();
    if reverse {
        planes.reverse();
    }
    Ok(planes)
}
/// NumPy reflect excludes the edge. A singleton repeats its sole value.
pub fn reflect(index: isize, length: usize) -> usize {
    assert!(length > 0);
    if length == 1 {
        return 0;
    }
    let period = 2 * (length as isize - 1);
    let i = index.rem_euclid(period);
    if i < length as isize {
        i as usize
    } else {
        (period - i) as usize
    }
}
/// The 128 px window read at origin - 16. The part inside the stack is cut out first and
/// that tile is reflected (inference.py:19-25); reflecting the whole image instead differs
/// when a far-edge tile needs more than one reflection.
pub fn crop(volume: &Array3<u8>, planes: &[usize], y: usize, x: usize) -> Vec<u8> {
    let (_, h, w) = volume.dim();
    let window = model::WINDOW as isize;
    let sy = y as isize - MARGIN as isize;
    let sx = x as isize - MARGIN as isize;
    let top = sy.max(0) as usize;
    let left = sx.max(0) as usize;
    let bottom = (sy + window).min(h as isize) as usize;
    let right = (sx + window).min(w as isize) as usize;
    let ys: Vec<_> = (0..window)
        .map(|i| top + reflect(sy + i - top as isize, bottom - top))
        .collect();
    let xs: Vec<_> = (0..window)
        .map(|i| left + reflect(sx + i - left as isize, right - left))
        .collect();
    let mut raw = Vec::with_capacity(planes.len() * model::WINDOW * model::WINDOW);
    for &z in planes {
        for &iy in &ys {
            for &ix in &xs {
                raw.push(volume[(z, iy, ix)]);
            }
        }
    }
    raw
}
pub fn support_mask(volume: &Array3<u8>, planes: &[usize]) -> Vec<bool> {
    let (_, h, w) = volume.dim();
    (0..h * w)
        .map(|i| planes.iter().any(|&z| volume[(z, i / w, i % w)] != 0))
        .collect()
}
pub fn round_probability(p: f32) -> u8 {
    (255.0 * p).round_ties_even() as u8
}
/// The network's input scale: clip to 0..200, divide by 255.
pub fn normalise(raw: &[u8]) -> Vec<f32> {
    raw.iter().map(|&v| f32::from(v.min(200)) / 255.0).collect()
}

#[derive(Clone, Debug)]
pub struct Options {
    pub first_plane: usize,
    pub reverse: bool,
    pub stride: usize,
    pub batch_size: usize,
    pub backend: String,
    pub checkpoint_sha256: String,
    /// Where a GPU backend keeps the timings behind its choice of kernels (see `backend`).
    pub tune_cache: Option<PathBuf>,
    /// The kernel that computes the convolutions (see `conv`).
    pub conv: ConvChoice,
    /// Float32, or half: float16 operands in the 3x3x3 convolutions (see `conv`).
    pub precision: Precision,
    /// What half leaves open: GroupNorm's kernels and each layer's kernel (see `layers`).
    pub plan: HalfPlan,
    /// The file `plan` was read from, if `--plan @FILE` named one.
    pub plan_file: Option<PlanFile>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            first_plane: 0,
            reverse: false,
            stride: 64,
            batch_size: 1,
            backend: "cpu".into(),
            checkpoint_sha256: model::RELEASE_HASH.into(),
            tune_cache: None,
            conv: ConvChoice::Auto,
            precision: Precision::Float32,
            plan: layers::default_plan(),
            plan_file: None,
        }
    }
}
pub fn validate_options(o: &Options) -> Result<()> {
    ensure!(
        o.stride > 0 && o.batch_size > 0,
        "stride and batch-size must be positive"
    );
    backend::check(&o.backend, o.tune_cache.as_deref())?;
    backend::check_conv(&o.backend, o.conv, o.precision)
}
pub fn read_stack(input: &Path) -> Result<Array3<u8>> {
    ensure!(
        fs::metadata(input)?.len() <= 1 << 30,
        "Input exceeds 1 GiB admission"
    );
    let volume: Array3<u8> = read_npy(input).context("Expected uint8 [P,H,W] .npy")?;
    let (p, h, w) = volume.dim();
    ensure!(
        p >= model::DEPTH && h > 0 && w > 0 && h.checked_mul(w).is_some_and(|n| n <= 16_777_216),
        "Expected P>=16 and nonempty XY <=16,777,216 pixels"
    );
    Ok(volume)
}

pub struct Prediction {
    pub probabilities: Vec<f32>,
    pub total: usize,
    pub run: usize,
    pub skipped: usize,
    pub seconds: f64,
    pub forward_seconds: f64,
}
fn add_window(
    n: &mut [f32],
    d: &mut [f32],
    dims: (usize, usize),
    origin: (usize, usize),
    kernel: &[f32],
    prediction: Option<&[f32]>,
) {
    let (h, w) = dims;
    let (y, x) = origin;
    for iy in 0..OUTPUT.min(h - y) {
        for ix in 0..OUTPUT.min(w - x) {
            let dst = (y + iy) * w + x + ix;
            let src = iy * OUTPUT + ix;
            d[dst] += kernel[src];
            if let Some(p) = prediction {
                n[dst] += p[src] * kernel[src];
            }
        }
    }
}
fn finish_blend(n: &[f32], d: &[f32], mask: &[bool]) -> Vec<f32> {
    n.iter()
        .zip(d)
        .zip(mask)
        .map(|((&n, &d), &valid)| {
            if valid && d > 0.0 {
                n / d.max(1e-12)
            } else {
                0.0
            }
        })
        .collect()
}
/// One forward pass over `count` normalised windows: the network, the central 96 px, the
/// copy to the host (which also waits for a GPU to finish) and the sigmoid. Returns
/// `count * 96 * 96` probabilities. `infer` and `bench` time exactly this.
pub fn forward_windows<B: ConvBackend>(
    network: &model::Studio<B>,
    device: &B::Device,
    values: Vec<f32>,
    count: usize,
) -> Result<Vec<f32>> {
    let shape = [count, 1, model::DEPTH, model::WINDOW, model::WINDOW];
    ensure!(
        values.len() == shape.iter().product::<usize>(),
        "Window values do not fill B,1,16,128,128"
    );
    let image = Tensor::<B, 5>::from_data(TensorData::new(values, shape), device);
    let logits = network
        .forward(image)?
        .narrow(2, MARGIN, OUTPUT)
        .narrow(3, MARGIN, OUTPUT);
    let logits = logits
        .into_data()
        .convert::<f32>()
        .into_vec::<f32>()
        .map_err(|e| anyhow!("Reading the network output: {e:?}"))?;
    let p: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
    ensure!(
        p.len() == count * OUTPUT * OUTPUT,
        "Network output has the wrong size"
    );
    ensure!(
        p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "Invalid network probabilities"
    );
    Ok(p)
}
/// 1 / (1 + exp(-x)) in float32. A logit below -88 overflows the exponential to infinity
/// and gives 0, which is the right limit.
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub fn predict<B: ConvBackend>(
    network: &model::Studio<B>,
    device: &B::Device,
    volume: &Array3<u8>,
    opt: &Options,
) -> Result<Prediction> {
    let (_, h, w) = volume.dim();
    let planes = plane_indices(volume.dim().0, opt.first_plane, opt.reverse)?;
    let ys = axis_starts(h, opt.stride);
    let xs = axis_starts(w, opt.stride);
    let origins: Vec<_> = ys
        .into_iter()
        .flat_map(|y| xs.iter().map(move |&x| (y, x)))
        .collect();
    let kernel = hann96();
    let mask = support_mask(volume, &planes);
    let mut n = vec![0f32; h * w];
    let mut d = vec![0f32; h * w];
    let (mut run, mut skipped, mut forward_seconds) = (0, 0, 0.0);
    let start = Instant::now();
    for positions in origins.chunks(opt.batch_size) {
        let mut raw = Vec::new();
        let mut active = Vec::new();
        for &(y, x) in positions {
            let patch = crop(volume, &planes, y, x);
            if patch.iter().all(|&v| v == 0) {
                skipped += 1;
                add_window(&mut n, &mut d, (h, w), (y, x), &kernel, None);
            } else {
                raw.extend(patch);
                active.push((y, x));
            }
        }
        if !active.is_empty() {
            let values = normalise(&raw);
            let t = Instant::now();
            let p = forward_windows(network, device, values, active.len())?;
            forward_seconds += t.elapsed().as_secs_f64();
            for (p, &origin) in p.as_chunks::<{ OUTPUT * OUTPUT }>().0.iter().zip(&active) {
                add_window(&mut n, &mut d, (h, w), origin, &kernel, Some(p));
            }
            run += active.len();
        }
        eprintln!(
            "{}/{} windows; run {run}, skipped {skipped}; {:.2}s",
            run + skipped,
            origins.len(),
            start.elapsed().as_secs_f64()
        );
    }
    let probabilities = finish_blend(&n, &d, &mask);
    ensure!(
        probabilities
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "Invalid blended probabilities"
    );
    Ok(Prediction {
        probabilities,
        total: origins.len(),
        run,
        skipped,
        seconds: start.elapsed().as_secs_f64(),
        forward_seconds,
    })
}
pub fn load_network<B: ConvBackend>(
    checkpoint: &Path,
    expected_hash: &str,
    device: &B::Device,
    conv: ConvChoice,
    precision: Precision,
    plan: &HalfPlan,
) -> Result<(model::Studio<B>, Value)> {
    let mut weights = model::Weights::open(checkpoint, expected_hash)?;
    let network =
        model::Studio::new(&mut weights, device, conv, precision)?.with_half_plan(plan.clone())?;
    let inventory = weights.finish()?;
    eprintln!(
        "{} tensors consumed once; {} parameters",
        inventory["tensors_total"], inventory["parameter_count"]
    );
    Ok((network, inventory))
}

struct Infer<'a> {
    checkpoint: &'a Path,
    input: &'a Path,
    out: &'a Path,
    options: &'a Options,
    volume: Array3<u8>,
    input_hash: String,
    total_start: Instant,
}
impl backend::Job for Infer<'_> {
    type Output = Value;
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<Value> {
        let o = self.options;
        let out = self.out;
        let planes = plane_indices(self.volume.dim().0, o.first_plane, o.reverse)?;
        let check = checked::<B>(&device, o.conv, o.precision, &o.plan, o.batch_size)?;
        let load_start = Instant::now();
        let (network, inventory) = load_network::<B>(
            self.checkpoint,
            &o.checkpoint_sha256,
            &device,
            o.conv,
            o.precision,
            &o.plan,
        )?;
        let load_seconds = load_start.elapsed().as_secs_f64();
        let p = predict(&network, &device, &self.volume, o)?;
        let (_, h, w) = self.volume.dim();
        write_npy(
            out.join("probabilities.npy"),
            &Array2::from_shape_vec((h, w), p.probabilities.clone())?,
        )?;
        write_npy(
            out.join("probabilities-u8.npy"),
            &Array2::from_shape_vec(
                (h, w),
                p.probabilities
                    .iter()
                    .map(|&p| round_probability(p))
                    .collect(),
            )?,
        )?;
        let min = p
            .probabilities
            .iter()
            .copied()
            .fold(f32::INFINITY, f32::min);
        let max = p
            .probabilities
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut result = json!({
            "schema_version": 1,
            "tool": "ink-burn",
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": inventory["checkpoint_sha256"],
            "expected_checkpoint_sha256": o.checkpoint_sha256,
            "stack": self.input,
            "stack_sha256": self.input_hash,
            "input_shape_phw": self.volume.shape(),
            "output_shape_hw": [h, w],
            "first_plane": o.first_plane,
            "reverse": o.reverse,
            "planes_used_in_input_order": planes,
            "stride": o.stride,
            "batch_size": o.batch_size,
            "backend": o.backend,
            "backend_used": used,
            "convolution": network.conv().name(),
            "precision": network.precision().name(),
            "blend": "pixel-centred Hann96",
            "window_size": model::WINDOW,
            "output_window_size": OUTPUT,
            "context_margin": MARGIN,
            "clip": [0, 200],
            "divisor": 255,
            "windows_total": p.total,
            "windows_run": p.run,
            "windows_skipped": p.skipped,
            "seconds": p.seconds,
            "forward_seconds": p.forward_seconds,
            "seconds_per_run_window":
                if p.run > 0 { Some(p.forward_seconds / p.run as f64) } else { None },
            "load_seconds": load_seconds,
            "total_seconds": self.total_start.elapsed().as_secs_f64(),
            "peak_memory": peak_memory(),
            "parameter_count": inventory["parameter_count"],
            "tensors_consumed_once": inventory["tensors_consumed_once"],
            "probability_range": [min, max],
            "probabilities_sha256": file_hash(&out.join("probabilities.npy"))?,
            "probabilities_u8_sha256": file_hash(&out.join("probabilities-u8.npy"))?,
            "binary_sha256": file_hash(&std::env::current_exe()?)?,
        });
        if network.precision() == Precision::Half {
            result["half_precision"] = HALF_DESCRIPTION.into();
            result["half_plan"] = network.half_plan().record();
        }
        network.record_split(&mut result);
        record_plan_file(&mut result, o.plan_file.as_ref(), &o.plan);
        // Which arithmetic the float32 products ran in, as the self-check measured it.
        result["float32_arithmetic"] = check["float32_arithmetic"].clone();
        result["matrix_product"] = check["matrix_product"].clone();
        result["selfcheck_seconds"] = check["seconds"].clone();
        result["selfcheck"] = check;
        for name in ["probabilities.npy", "probabilities-u8.npy"] {
            File::open(out.join(name))?.sync_all()?;
        }
        write_json(&out.join("complete.json"), &result)?;
        Ok(result)
    }
}
pub fn infer(checkpoint: &Path, input: &Path, out: &Path, o: &Options) -> Result<Value> {
    ensure!(fs::symlink_metadata(out).is_err(), "OUT_DIR already exists");
    let total_start = Instant::now();
    validate_options(o)?;
    let volume = read_stack(input)?;
    plane_indices(volume.dim().0, o.first_plane, o.reverse)?;
    let input_hash = file_hash(input)?;
    // Atomic directory claim; an interrupted run remains incomplete and is never reused.
    fs::create_dir(out)?;
    let result = backend::run(
        &o.backend,
        o.tune_cache.as_deref(),
        Infer {
            checkpoint,
            input,
            out,
            options: o,
            volume,
            input_hash,
            total_start,
        },
    )?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(result)
}

/// Bounds under which two maps count as the same; each is optional.
#[derive(Clone, Debug, Default)]
pub struct Bounds {
    pub max_abs: Option<f64>,
    pub min_r: Option<f64>,
    pub min_within_one_step: Option<f64>,
}
impl Bounds {
    fn any(&self) -> bool {
        self.max_abs.is_some() || self.min_r.is_some() || self.min_within_one_step.is_some()
    }
}
/// Compares two float32 probability maps of one shape. With bounds, adds `same`.
pub fn compare(a_path: &Path, b_path: &Path, bounds: &Bounds) -> Result<Value> {
    let a: ArrayD<f32> = read_npy(a_path).context("Expected a float32 .npy for A")?;
    let b: ArrayD<f32> = read_npy(b_path).context("Expected a float32 .npy for B")?;
    ensure!(
        a.shape() == b.shape(),
        "Shapes differ: {:?} and {:?}",
        a.shape(),
        b.shape()
    );
    ensure!(!a.is_empty(), "Empty maps");
    ensure!(
        a.iter().chain(b.iter()).all(|v| v.is_finite()),
        "Non-finite values"
    );
    let count = a.len() as f64;
    let mean_a = a.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
    let mean_b = b.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
    let (mut greatest, mut sum_abs) = (0f64, 0f64);
    let (mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64);
    let (mut equal, mut one_step, mut further) = (0u64, 0u64, 0u64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let difference = (f64::from(x) - f64::from(y)).abs();
        greatest = greatest.max(difference);
        sum_abs += difference;
        let (dx, dy) = (f64::from(x) - mean_a, f64::from(y) - mean_b);
        aa += dx * dx;
        bb += dy * dy;
        ab += dx * dy;
        match round_probability(x).abs_diff(round_probability(y)) {
            0 => equal += 1,
            1 => one_step += 1,
            _ => further += 1,
        }
    }
    // Pearson r is undefined for a constant map.
    let r = (aa > 0.0 && bb > 0.0).then(|| ab / (aa * bb).sqrt());
    let within_one_step = (equal + one_step) as f64 / count;
    let mut report = json!({
        "a": a_path,
        "b": b_path,
        "a_sha256": file_hash(a_path)?,
        "b_sha256": file_hash(b_path)?,
        "shape": a.shape(),
        "pixels": a.len(),
        "max_absolute_difference": greatest,
        "mean_absolute_difference": sum_abs / count,
        "pearson_r": r,
        "u8_equal_share": equal as f64 / count,
        "u8_one_step_share": one_step as f64 / count,
        "u8_further_share": further as f64 / count,
        "u8_within_one_step_share": within_one_step,
        "u8_equal": equal,
        "u8_one_step": one_step,
        "u8_further": further,
    });
    if bounds.any() {
        let same = bounds.max_abs.is_none_or(|limit| greatest <= limit)
            && bounds
                .min_r
                .is_none_or(|limit| r.is_some_and(|r| r >= limit))
            && bounds
                .min_within_one_step
                .is_none_or(|limit| within_one_step >= limit);
        report["bounds"] = json!({
            "max_absolute_difference": bounds.max_abs,
            "min_pearson_r": bounds.min_r,
            "min_u8_within_one_step_share": bounds.min_within_one_step,
        });
        report["same"] = json!(same);
    }
    Ok(report)
}

#[derive(Clone, Debug)]
pub struct BenchOptions {
    pub backend: String,
    pub windows: usize,
    pub batch_size: usize,
    pub checkpoint_sha256: String,
    pub tune_cache: Option<PathBuf>,
    pub conv: ConvChoice,
    pub precision: Precision,
    pub plan: HalfPlan,
    pub plan_file: Option<PlanFile>,
}
impl Default for BenchOptions {
    fn default() -> Self {
        Self {
            backend: "cpu".into(),
            windows: 20,
            batch_size: 1,
            checkpoint_sha256: model::RELEASE_HASH.into(),
            tune_cache: None,
            conv: ConvChoice::Auto,
            precision: Precision::Float32,
            plan: layers::default_plan(),
            plan_file: None,
        }
    }
}
pub const BENCH_SEED: u64 = 20_261_117;
pub const BENCH_WARMUP_PASSES: usize = 2;
/// A fixed pseudo-random batch of raw windows, values 0..=255, the same on every machine.
pub fn bench_input(batch_size: usize) -> Vec<u8> {
    let mut state = BENCH_SEED;
    (0..batch_size * model::DEPTH * model::WINDOW * model::WINDOW)
        .map(|_| (model::split_mix(&mut state) >> 56) as u8)
        .collect()
}
struct Bench<'a> {
    checkpoint: &'a Path,
    options: &'a BenchOptions,
}
impl backend::Job for Bench<'_> {
    type Output = Value;
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<Value> {
        let o = self.options;
        let check = checked::<B>(&device, o.conv, o.precision, &o.plan, o.batch_size)?;
        let load_start = Instant::now();
        let (network, inventory) = load_network::<B>(
            self.checkpoint,
            &o.checkpoint_sha256,
            &device,
            o.conv,
            o.precision,
            &o.plan,
        )?;
        let load_seconds = load_start.elapsed().as_secs_f64();
        let values = normalise(&bench_input(o.batch_size));
        let per_window = |seconds: f64| seconds / o.batch_size as f64;
        let pass = || -> Result<(f64, Vec<f32>)> {
            let t = Instant::now();
            let p = forward_windows(&network, &device, values.clone(), o.batch_size)?;
            Ok((t.elapsed().as_secs_f64(), p))
        };
        let (first, output) = pass()?;
        eprintln!("first pass {first:.3}s");
        let mut warmup = Vec::new();
        for _ in 0..BENCH_WARMUP_PASSES {
            warmup.push(per_window(pass()?.0));
        }
        let passes = o.windows.div_ceil(o.batch_size);
        let mut timed = Vec::new();
        for i in 0..passes {
            let (seconds, again) = pass()?;
            ensure!(again.len() == output.len(), "Output size changed");
            timed.push(per_window(seconds));
            eprintln!("pass {}/{passes}: {seconds:.3}s", i + 1);
        }
        let mut sorted = timed.clone();
        sorted.sort_by(f64::total_cmp);
        let mean_output = output.iter().map(|&v| f64::from(v)).sum::<f64>() / output.len() as f64;
        let mut report = json!({
            "tool": "ink-burn",
            "checkpoint": self.checkpoint,
            "checkpoint_sha256": inventory["checkpoint_sha256"],
            "parameter_count": inventory["parameter_count"],
            "tensors_consumed_once": inventory["tensors_consumed_once"],
            "backend": o.backend,
            "backend_used": used,
            "convolution": network.conv().name(),
            "precision": network.precision().name(),
            "float32_arithmetic": check["float32_arithmetic"],
            "matrix_product": check["matrix_product"],
            "batch_size": o.batch_size,
            "windows_timed": passes * o.batch_size,
            "passes_timed": passes,
            "warmup_passes": BENCH_WARMUP_PASSES + 1,
            "input_seed": BENCH_SEED,
            "load_seconds": load_seconds,
            "selfcheck_seconds": check["seconds"],
            "first_seconds_per_window": per_window(first),
            "warmup_seconds_per_window": warmup,
            "median_seconds_per_window": median(&sorted),
            "min_seconds_per_window": sorted[0],
            "max_seconds_per_window": sorted[sorted.len() - 1],
            "seconds_per_window": timed,
            "output_mean_probability": mean_output,
            "peak_memory": peak_memory(),
            "binary_sha256": file_hash(&std::env::current_exe()?)?,
        });
        if network.precision() == Precision::Half {
            report["half_precision"] = HALF_DESCRIPTION.into();
            report["half_plan"] = network.half_plan().record();
        }
        network.record_split(&mut report);
        record_plan_file(&mut report, o.plan_file.as_ref(), &o.plan);
        report["selfcheck"] = check;
        Ok(report)
    }
}
/// Times the forward pass on a fixed seeded input: the first pass (which also compiles
/// kernels), then the median of `windows` windows after two more warm-up passes.
pub fn bench(checkpoint: &Path, o: &BenchOptions) -> Result<Value> {
    ensure!(
        o.windows > 0 && o.batch_size > 0,
        "windows and batch-size must be positive"
    );
    backend::check(&o.backend, o.tune_cache.as_deref())?;
    backend::check_conv(&o.backend, o.conv, o.precision)?;
    backend::run(
        &o.backend,
        o.tune_cache.as_deref(),
        Bench {
            checkpoint,
            options: o,
        },
    )
}

/// What `selfcheck` checks: the options of a run that decide its kernels.
#[derive(Clone, Debug)]
pub struct CheckOptions {
    pub backend: String,
    pub tune_cache: Option<PathBuf>,
    pub conv: ConvChoice,
    pub precision: Precision,
    pub plan: HalfPlan,
    pub plan_file: Option<PlanFile>,
    pub batch_size: usize,
}
impl Default for CheckOptions {
    fn default() -> Self {
        Self {
            backend: "cpu".into(),
            tune_cache: None,
            conv: ConvChoice::Auto,
            precision: Precision::Float32,
            plan: layers::default_plan(),
            plan_file: None,
            batch_size: 1,
        }
    }
}
struct Check<'a>(&'a CheckOptions);
impl backend::Job for Check<'_> {
    type Output = Value;
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<Value> {
        let o = self.0;
        let settings =
            model::convolution::<B>(&device, o.conv, o.precision)?.with_plan(o.plan.clone())?;
        let mut report = json!({
            "tool": "ink-burn selfcheck",
            "backend": o.backend,
            "backend_used": used,
            "convolution": settings.choice.name(),
            "precision": settings.precision.name(),
        });
        if settings.precision == Precision::Half {
            report["half_plan"] = settings.plan.record();
        }
        settings.record_split(&mut report);
        record_plan_file(&mut report, o.plan_file.as_ref(), &o.plan);
        let check = selfcheck::run(&settings, &device, o.batch_size)?;
        for (key, value) in check.as_object().context("the self-check's record")? {
            report[key] = value.clone();
        }
        Ok(report)
    }
}
/// The self-check alone (`selfcheck`), for the kernels a run with these options would use:
/// its record, or the error that names the kernel computing wrong values on this device.
/// `infer`, `bench` and `read` run the same check before their first window.
pub fn selfcheck(o: &CheckOptions) -> Result<Value> {
    ensure!(o.batch_size > 0, "batch-size must be positive");
    backend::check(&o.backend, o.tune_cache.as_deref())?;
    backend::check_conv(&o.backend, o.conv, o.precision)?;
    backend::run(&o.backend, o.tune_cache.as_deref(), Check(o))
}
/// Says in a record which file the run's plan came from (`"plan_file"`: its path, its
/// SHA-256, and whether `--norm`, `--upsample` or `--kernel` changed the plan after it was
/// read). Nothing for a plan given by name.
fn record_plan_file(record: &mut Value, file: Option<&PlanFile>, plan: &HalfPlan) {
    if let Some(file) = file {
        record["plan_file"] = file.record(plan);
    }
}
/// The self-check of a run before its first window, with a line on standard error. An
/// error stops the run. It runs before the checkpoint is on the device: whatever kernels
/// Burn's tuners try while they choose, they try on the check's own tensors, and the
/// network's weights are not there to be written over.
fn checked<B: ConvBackend>(
    device: &B::Device,
    conv: ConvChoice,
    precision: Precision,
    plan: &HalfPlan,
    batch: usize,
) -> Result<Value> {
    let settings = model::convolution::<B>(device, conv, precision)?.with_plan(plan.clone())?;
    let check = selfcheck::run(&settings, device, batch)?;
    eprintln!(
        "self-check: {} kernel paths agree with their references, {:.1} s; float32 arithmetic: {}",
        check["paths_checked"],
        check["seconds"].as_f64().unwrap_or_default(),
        check["float32_arithmetic"].as_str().unwrap_or_default()
    );
    Ok(check)
}

/// Peak memory of this process so far. `resident_bytes` is the peak resident set. On macOS
/// `footprint_bytes` is the peak physical footprint, which also counts memory the GPU holds
/// for the process (Apple GPUs share the machine's memory).
pub fn peak_memory() -> Value {
    // SAFETY: an all-zero rusage is a valid value, and getrusage writes one rusage through
    // a pointer to a live, properly aligned one.
    let (status, usage) = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        (libc::getrusage(libc::RUSAGE_SELF, &mut usage), usage)
    };
    // ru_maxrss is in bytes on macOS and in kibibytes on Linux.
    let unit: u64 = if cfg!(target_os = "macos") { 1 } else { 1024 };
    let resident = (status == 0).then(|| usage.ru_maxrss as u64 * unit);
    json!({"resident_bytes": resident, "footprint_bytes": peak_footprint()})
}
#[cfg(target_os = "macos")]
fn peak_footprint() -> Option<u64> {
    // SAFETY: an all-zero rusage_info_v4 is a valid value, and proc_pid_rusage with flavour
    // RUSAGE_INFO_V4 writes one rusage_info_v4 through the pointer it is given.
    let (status, info) = unsafe {
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        let status = libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&raw mut info).cast::<libc::rusage_info_t>(),
        );
        (status, info)
    };
    (status == 0).then_some(info.ri_lifetime_max_phys_footprint)
}
#[cfg(not(target_os = "macos"))]
fn peak_footprint() -> Option<u64> {
    None
}

/// A fresh directory beside the test executable, inside the build's target directory.
#[cfg(test)]
pub(crate) fn test_scratch(name: &str) -> Result<std::path::PathBuf> {
    let root = std::env::current_exe()?
        .parent()
        .context("test executable has no parent")?
        .join(format!("ink-burn-test-{}", std::process::id()));
    fs::create_dir_all(&root)?;
    Ok(root.join(name))
}
#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::IxDyn;
    use std::path::PathBuf;

    #[test]
    fn origins_hand_worked() {
        assert_eq!(axis_starts(96, 64), [0, 64]);
        assert_eq!(axis_starts(160, 64), [0, 64, 128]);
        assert_eq!(axis_starts(256, 64), [0, 64, 128, 160, 192]);
        assert_eq!(
            axis_starts(1216, 64),
            [
                0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
                1088, 1120, 1152
            ]
        );
        assert_eq!(axis_starts(1, 64), [0]);
    }
    #[test]
    fn reflect_excludes_the_edge_and_repeats() {
        let values: Vec<_> = (-5..=8).map(|i| reflect(i, 4)).collect();
        assert_eq!(values, [1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2]);
        assert_eq!(reflect(-999, 1), 0);
    }
    /// A stack whose value names its pixel: plane 0 holds the row, plane 1 the column.
    fn coordinate_stack(h: usize, w: usize) -> Array3<u8> {
        Array3::from_shape_fn(
            (16, h, w),
            |(z, y, x)| if z == 0 { y as u8 } else { x as u8 },
        )
    }
    /// Row and column of the stack that window pixel (i, j) reads.
    fn source(v: &Array3<u8>, y: usize, x: usize, i: usize, j: usize) -> (usize, usize) {
        let p = crop(v, &[0, 1], y, x);
        (p[i * 128 + j] as usize, p[128 * 128 + i * 128 + j] as usize)
    }
    #[test]
    fn window_padding_at_each_corner_of_a_stack() {
        // 200 x 180 px, stride 64: the first and last windows start at row 0 and 192, and at
        // column 0 and 128.
        let v = coordinate_stack(200, 180);
        assert_eq!(axis_starts(200, 64), [0, 64, 104, 128, 192]);
        assert_eq!(axis_starts(180, 64), [0, 64, 84, 128]);
        // Top left, origin (0,0): the window starts at -16. Pixel 16 is stack pixel 0;
        // pixel 0 is 16 before the edge and reflects to 16; pixel 15 reflects to 1.
        assert_eq!(source(&v, 0, 0, 16, 16), (0, 0));
        assert_eq!(source(&v, 0, 0, 0, 0), (16, 16));
        assert_eq!(source(&v, 0, 0, 15, 15), (1, 1));
        assert_eq!(source(&v, 0, 0, 127, 127), (111, 111));
        // Top right, origin (0,128): columns 112..239 asked, 112..179 exist (68 columns).
        // Window column 67 is the last real one (179); 68 reflects to 178; 127 is 59 past
        // the edge and reflects to 179 - 60 = 119.
        assert_eq!(source(&v, 0, 128, 16, 0), (0, 112));
        assert_eq!(source(&v, 0, 128, 16, 67), (0, 179));
        assert_eq!(source(&v, 0, 128, 16, 68), (0, 178));
        assert_eq!(source(&v, 0, 128, 0, 127), (16, 119));
        // Bottom left, origin (192,0): rows 176..303 asked, 176..199 exist (24 rows, so the
        // reflection repeats every 46). Window row 16 is the origin, 23 the last real row
        // (199), 24 reflects to 198, 46 is back at 176, and 127 = 2*46 + 35 reads 176 + 11.
        assert_eq!(source(&v, 192, 0, 0, 16), (176, 0));
        assert_eq!(source(&v, 192, 0, 16, 16), (192, 0));
        assert_eq!(source(&v, 192, 0, 23, 16), (199, 0));
        assert_eq!(source(&v, 192, 0, 24, 0), (198, 16));
        assert_eq!(source(&v, 192, 0, 46, 15), (176, 1));
        assert_eq!(source(&v, 192, 0, 127, 127), (187, 111));
        // Bottom right, origin (192,128): both axes reflect at the far edge.
        assert_eq!(source(&v, 192, 128, 0, 0), (176, 112));
        assert_eq!(source(&v, 192, 128, 23, 67), (199, 179));
        assert_eq!(source(&v, 192, 128, 24, 68), (198, 178));
        assert_eq!(source(&v, 192, 128, 127, 127), (187, 119));
        // A far-edge tile shorter than half a window reflects more than once, inside the
        // tile and not across the whole image: 160 px, origin 128, rows 112..159 (48 rows,
        // period 94). Window row 48 -> 158, row 94 -> 112, row 95 -> 113.
        let v = coordinate_stack(160, 160);
        assert_eq!(source(&v, 128, 128, 48, 48), (158, 158));
        assert_eq!(source(&v, 128, 128, 94, 94), (112, 112));
        assert_eq!(source(&v, 128, 128, 95, 95), (113, 113));
        // The planes come out in the order given.
        let p = crop(&v, &[1, 0], 0, 0);
        assert_eq!((p[16 * 128 + 17], p[128 * 128 + 16 * 128 + 17]), (1, 0));
    }
    #[test]
    fn hann_hand_values_symmetry_and_constant_blend() {
        let k = hann96();
        assert_eq!(k.len(), 96 * 96);
        // One axis: sin^2(pi (i + 0.5) / 96). At i = 0, sin^2(pi/192) = 0.000267706262;
        // at i = 23, sin^2(47 pi/192) = 0.483640458; at i = 47, sin^2(95 pi/192) = 0.999732294.
        assert!((f64::from(k[0]) - 0.000267706262f64.powi(2)).abs() < 1e-13);
        assert!((f64::from(k[47]) - 0.000267706262 * 0.999732294).abs() < 1e-10);
        assert!((f64::from(k[23 * 96 + 23]) - 0.483640458f64.powi(2)).abs() < 1e-7);
        assert!((f64::from(k[47 * 96 + 47]) - 0.999732294f64.powi(2)).abs() < 1e-7);
        // The window sums to 48 along an axis, 2304 over the square.
        assert!((k.iter().sum::<f32>() - 2304.0).abs() < 0.02);
        for y in 0..96 {
            for x in 0..96 {
                assert!((k[y * 96 + x] - k[(95 - y) * 96 + 95 - x]).abs() < 1e-7);
                assert!((k[y * 96 + x] - k[x * 96 + y]).abs() < 1e-7);
            }
        }
        // Windows of one constant blend back to that constant.
        let mut n = vec![0.0; 160 * 160];
        let mut d = n.clone();
        let p = vec![0.25; 96 * 96];
        for y in [0, 64, 128] {
            for x in [0, 64, 128] {
                add_window(&mut n, &mut d, (160, 160), (y, x), &k, Some(&p));
            }
        }
        assert!(
            finish_blend(&n, &d, &vec![true; 160 * 160])
                .iter()
                .all(|&v| v == 0.25)
        );
        // Two windows 64 px apart: at window pixel 80 of the first (16 of the second) the
        // weights along that axis are sin^2(161 pi/192) and sin^2(33 pi/192).
        let (mut n, mut d) = (vec![0.0; 96 * 160], vec![0.0; 96 * 160]);
        add_window(
            &mut n,
            &mut d,
            (96, 160),
            (0, 0),
            &k,
            Some(&vec![1.0; 96 * 96]),
        );
        add_window(
            &mut n,
            &mut d,
            (96, 160),
            (0, 64),
            &k,
            Some(&vec![0.0; 96 * 96]),
        );
        let blended = finish_blend(&n, &d, &vec![true; 96 * 160]);
        let (first, second) = (
            (161.0 * std::f64::consts::PI / 192.0).sin().powi(2),
            (33.0 * std::f64::consts::PI / 192.0).sin().powi(2),
        );
        assert!((f64::from(blended[40 * 160 + 80]) - first / (first + second)).abs() < 1e-6);
        // A skipped window still counts in the denominator.
        let (mut n, mut d) = (vec![0.0; 96 * 96], vec![0.0; 96 * 96]);
        add_window(&mut n, &mut d, (96, 96), (0, 0), &k, None);
        assert!(n.iter().all(|&v| v == 0.0) && d[50 * 96 + 50] > 0.9);
    }
    #[test]
    fn selected_planes_and_reversal() -> Result<()> {
        assert_eq!(plane_indices(17, 0, false)?, (0..16).collect::<Vec<_>>());
        assert_eq!(plane_indices(17, 1, false)?, (1..17).collect::<Vec<_>>());
        assert_eq!(
            plane_indices(17, 0, true)?,
            (0..16).rev().collect::<Vec<_>>()
        );
        assert_eq!(
            plane_indices(18, 2, true)?,
            (2..18).rev().collect::<Vec<_>>()
        );
        assert!(plane_indices(15, 0, false).is_err());
        assert!(plane_indices(17, 2, false).is_err());
        // The window's planes follow the selection: plane z of this stack holds z.
        let v = Array3::from_shape_fn((17, 96, 96), |(z, _, _)| z as u8);
        let forward = crop(&v, &plane_indices(17, 1, false)?, 0, 0);
        let reverse = crop(&v, &plane_indices(17, 1, true)?, 0, 0);
        for z in 0..16 {
            assert_eq!(forward[z * 128 * 128], 1 + z as u8);
            assert_eq!(reverse[z * 128 * 128], 16 - z as u8);
        }
        Ok(())
    }
    #[test]
    fn zero_mask_uses_only_selected_planes() -> Result<()> {
        let mut v = Array3::zeros((17, 1, 3));
        v[(0, 0, 0)] = 1;
        v[(15, 0, 1)] = 1;
        v[(16, 0, 2)] = 1;
        let mask = support_mask(&v, &plane_indices(17, 0, false)?);
        assert_eq!(mask, [true, true, false]);
        assert_eq!(
            finish_blend(&[0.2, 0.5, 0.9], &[1., 1., 1.], &mask),
            [0.2, 0.5, 0.]
        );
        assert_eq!(finish_blend(&[1.], &[0.], &[true]), [0.]);
        Ok(())
    }
    #[test]
    fn nearest_even_rounding_and_input_scale() {
        for (p, v) in [
            (0., 0),
            (0.5, 128),
            (1., 255),
            (2.5 / 255., 2),
            (3.5 / 255., 4),
        ] {
            assert_eq!(round_probability(p), v);
        }
        assert_eq!(
            normalise(&[0, 51, 200, 201, 255]),
            [0.0, 0.2, 200.0 / 255.0, 200.0 / 255.0, 200.0 / 255.0]
        );
    }
    #[test]
    fn sigmoid_hand_values_and_limits() {
        // 1 / (1 + e^-x): 1/2 at 0, 3/4 at ln 3, 1/4 at -ln 3.
        assert_eq!(sigmoid(0.0), 0.5);
        assert!((sigmoid(3f32.ln()) - 0.75).abs() < 1e-7);
        assert!((sigmoid(-(3f32.ln())) - 0.25).abs() < 1e-7);
        // Far out it reaches 0 and 1 and stays finite.
        assert_eq!(sigmoid(-100.0), 0.0);
        assert_eq!(sigmoid(100.0), 1.0);
        assert_eq!(sigmoid(f32::MIN), 0.0);
        assert_eq!(sigmoid(f32::MAX), 1.0);
    }
    #[test]
    fn options_are_refused() {
        let good = Options::default();
        assert_eq!(
            (good.first_plane, good.reverse, good.stride, good.batch_size),
            (0, false, 64, 1)
        );
        assert_eq!(good.backend, "cpu");
        assert_eq!(good.checkpoint_sha256, model::RELEASE_HASH);
        assert_eq!(good.conv, ConvChoice::Auto);
        assert_eq!(BenchOptions::default().conv, ConvChoice::Auto);
        assert_eq!(good.precision, Precision::Float32);
        assert_eq!(BenchOptions::default().precision, Precision::Float32);
        for bad in [
            Options {
                stride: 0,
                ..good.clone()
            },
            Options {
                batch_size: 0,
                ..good.clone()
            },
            Options {
                backend: "mps".into(),
                ..good.clone()
            },
            // Burn's implicit GEMM is a kernel of the GPU backends.
            Options {
                conv: ConvChoice::ImplicitGemm,
                ..good.clone()
            },
            // Half precision is the GPU backends' (the default backend here is the CPU's).
            Options {
                precision: Precision::Half,
                ..good.clone()
            },
        ] {
            assert!(validate_options(&bad).is_err());
        }
    }
    #[test]
    fn compare_hand_worked() -> Result<()> {
        let write = |name: &str, values: Vec<f32>| -> Result<PathBuf> {
            let path = test_scratch(name)?;
            write_npy(&path, &ArrayD::from_shape_vec(IxDyn(&[2, 2]), values)?)?;
            Ok(path)
        };
        // 8-bit values of A: 0, 51, 102, 255. B moves them by 0, 1, 2 and 0 steps.
        let a = write("a.npy", vec![0.0, 0.2, 0.4, 1.0])?;
        let b = write(
            "b.npy",
            vec![0.0, 0.2 + 1.0 / 255.0, 0.4 - 2.0 / 255.0, 1.0],
        )?;
        let report = compare(&a, &b, &Bounds::default())?;
        assert!((report["max_absolute_difference"].as_f64().unwrap() - 2.0 / 255.0).abs() < 1e-7);
        assert_eq!(report["u8_equal_share"], 0.5);
        assert_eq!(report["u8_one_step_share"], 0.25);
        assert_eq!(report["u8_further_share"], 0.25);
        assert_eq!(report["u8_within_one_step_share"], 0.75);
        assert!(report.get("same").is_none());
        // B = 1 - A has r = -1; B = A has r = 1 and no difference.
        let c = write("c.npy", vec![1.0, 0.8, 0.6, 0.0])?;
        let report = compare(&a, &c, &Bounds::default())?;
        assert!((report["pearson_r"].as_f64().unwrap() + 1.0).abs() < 1e-9);
        let bounds = Bounds {
            max_abs: Some(0.002),
            min_r: Some(0.9999),
            min_within_one_step: Some(0.999),
        };
        let report = compare(&a, &a, &bounds)?;
        assert_eq!(report["max_absolute_difference"], 0.0);
        assert!((report["pearson_r"].as_f64().unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(report["same"], true);
        assert_eq!(compare(&a, &b, &bounds)?["same"], false);
        // Each bound decides alone.
        let only = |max_abs, min_r, min_within_one_step| Bounds {
            max_abs,
            min_r,
            min_within_one_step,
        };
        assert_eq!(
            compare(&a, &b, &only(Some(0.01), None, None))?["same"],
            true
        );
        assert_eq!(
            compare(&a, &b, &only(Some(0.007), None, None))?["same"],
            false
        );
        assert_eq!(
            compare(&a, &b, &only(None, Some(0.99), None))?["same"],
            true
        );
        assert_eq!(
            compare(&a, &c, &only(None, Some(0.99), None))?["same"],
            false
        );
        assert_eq!(
            compare(&a, &b, &only(None, None, Some(0.75)))?["same"],
            true
        );
        assert_eq!(
            compare(&a, &b, &only(None, None, Some(0.76)))?["same"],
            false
        );
        // A constant map has no r, and a different shape is refused.
        let flat = write("flat.npy", vec![0.5; 4])?;
        assert!(compare(&flat, &flat, &Bounds::default())?["pearson_r"].is_null());
        assert_eq!(
            compare(&flat, &flat, &only(None, Some(0.5), None))?["same"],
            false
        );
        let long = test_scratch("long.npy")?;
        write_npy(&long, &ArrayD::from_shape_vec(IxDyn(&[4]), vec![0f32; 4])?)?;
        assert!(compare(&a, &long, &Bounds::default()).is_err());
        Ok(())
    }
    #[test]
    fn bench_input_is_fixed_and_median_is_the_middle() {
        let a = bench_input(1);
        assert_eq!(a.len(), 16 * 128 * 128);
        assert_eq!(a, bench_input(1));
        assert_eq!(&bench_input(2)[..a.len()], &a[..]);
        // SplitMix64 from this seed is not constant and covers the byte range.
        assert!(a.iter().any(|&v| v > 200) && a.iter().any(|&v| v < 50));
        assert_eq!(median(&[1.0, 2.0, 9.0]), 2.0);
        assert_eq!(median(&[1.0, 2.0, 4.0, 9.0]), 3.0);
    }
    #[test]
    fn peak_memory_reports_this_process() {
        let memory = peak_memory();
        assert!(memory["resident_bytes"].as_u64().unwrap() > 1 << 20);
        if cfg!(target_os = "macos") {
            assert!(memory["footprint_bytes"].as_u64().unwrap() > 1 << 20);
        }
    }
}
