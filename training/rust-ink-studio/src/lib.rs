pub mod model;
use anyhow::{Context, Result, ensure};
use ndarray::{Array2, Array3};
use ndarray_npy::{read_npy, write_npy};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::Path,
    time::Instant,
};
use tch::{Device, Kind, Tensor};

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
pub fn axis_starts(length: usize, stride: usize) -> Vec<usize> {
    assert!(length > 0 && stride > 0);
    let mut starts: Vec<_> = (0..length)
        .step_by(stride)
        .chain([length.saturating_sub(96)])
        .collect();
    starts.sort_unstable();
    starts.dedup();
    starts
}
pub fn hann96() -> Vec<f32> {
    let w: Vec<f64> = (0..96)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * (i as f64 + 0.5) / 96.0).cos())
        .collect();
    (0..96)
        .flat_map(|y| {
            let w = &w;
            (0..96).map(move |x| (w[y] * w[x]) as f32)
        })
        .collect()
}
pub fn plane_indices(depth: usize, first: usize, reverse: bool) -> Result<Vec<usize>> {
    ensure!(
        depth >= 16 && first <= depth - 16,
        "Selected sixteen planes exceed stack depth"
    );
    let mut planes: Vec<_> = (first..first + 16).collect();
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
/// Reflect *the clipped tile*, as inference.py:19-25 does. Reflecting the whole
/// image instead differs when a far-edge tile needs more than one reflection.
pub fn crop(volume: &Array3<u8>, planes: &[usize], y: usize, x: usize) -> Vec<u8> {
    let (_, h, w) = volume.dim();
    let sy = y as isize - 16;
    let sx = x as isize - 16;
    let top = sy.max(0) as usize;
    let left = sx.max(0) as usize;
    let bottom = (sy + 128).min(h as isize) as usize;
    let right = (sx + 128).min(w as isize) as usize;
    let ys: Vec<_> = (0..128)
        .map(|i| top + reflect(sy + i - top as isize, bottom - top))
        .collect();
    let xs: Vec<_> = (0..128)
        .map(|i| left + reflect(sx + i - left as isize, right - left))
        .collect();
    let mut raw = Vec::with_capacity(planes.len() * 128 * 128);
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

#[derive(Clone, Debug)]
pub struct Options {
    pub first_plane: usize,
    pub reverse: bool,
    pub stride: usize,
    pub batch_size: usize,
    pub threads: usize,
    pub device: String,
    pub checkpoint_sha256: String,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            first_plane: 0,
            reverse: false,
            stride: 64,
            batch_size: 1,
            threads: 6,
            device: "cpu".into(),
            checkpoint_sha256: model::RELEASE_HASH.into(),
        }
    }
}
pub fn choose_device(name: &str, has_mps: bool) -> Result<Device> {
    match name {
        "cpu" => Ok(Device::Cpu),
        "mps" => {
            ensure!(
                has_mps,
                "This LibTorch does not report an available Apple GPU (MPS)"
            );
            Ok(Device::Mps)
        }
        _ => anyhow::bail!("device must be cpu or mps"),
    }
}
pub fn validate_options(o: &Options) -> Result<Device> {
    ensure!(
        o.stride > 0 && o.batch_size > 0,
        "stride and batch-size must be positive"
    );
    ensure!((1..=64).contains(&o.threads), "threads must be 1..64");
    let device = choose_device(&o.device, tch::utils::has_mps())?;
    if device == Device::Mps {
        ensure!(
            std::env::var("PYTORCH_ENABLE_MPS_FALLBACK").as_deref() != Ok("1"),
            "Unset PYTORCH_ENABLE_MPS_FALLBACK: silent CPU fallback is disallowed"
        );
    }
    Ok(device)
}
pub fn initialize(threads: usize) -> Result<()> {
    ensure!((1..=64).contains(&threads), "threads must be 1..64");
    tch::set_num_threads(threads as i32);
    tch::set_num_interop_threads(1);
    Ok(())
}
pub fn read_stack(input: &Path) -> Result<Array3<u8>> {
    ensure!(
        fs::metadata(input)?.len() <= 1 << 30,
        "Input exceeds 1 GiB admission"
    );
    let volume: Array3<u8> = read_npy(input).context("Expected uint8 [P,H,W] .npy")?;
    let (p, h, w) = volume.dim();
    ensure!(
        p >= 16 && h > 0 && w > 0 && h.checked_mul(w).is_some_and(|n| n <= 16_777_216),
        "Expected P>=16 and nonempty XY <=16,777,216 pixels"
    );
    Ok(volume)
}
pub fn crop256(volume: &Array3<u8>, y: usize, x: usize) -> Result<Array3<u8>> {
    let (p, h, w) = volume.dim();
    ensure!(
        h >= 256 && w >= 256 && y <= h - 256 && x <= w - 256,
        "256x256 crop exceeds stack"
    );
    Ok(Array3::from_shape_fn((p, 256, 256), |(z, iy, ix)| {
        volume[(z, y + iy, x + ix)]
    }))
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
    for iy in 0..96.min(h - y) {
        for ix in 0..96.min(w - x) {
            let dst = (y + iy) * w + x + ix;
            let src = iy * 96 + ix;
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
pub fn predict(
    network: &model::Studio,
    volume: &Array3<u8>,
    opt: &Options,
    device: Device,
) -> Result<Prediction> {
    let _guard = tch::no_grad_guard();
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
            let image = Tensor::f_from_slice(&raw)?
                .f_view([active.len() as i64, 1, 16, 128, 128])?
                .f_to_device(device)?
                .f_to_kind(Kind::Float)?
                .f_clamp(0.0, 200.0)?
                .f_div_scalar(255.0)?;
            let t = Instant::now();
            let p = network
                .forward(&image)?
                .f_select(1, 0)?
                .f_narrow(1, 16, 96)?
                .f_narrow(2, 16, 96)?
                .f_sigmoid()?
                .f_to_device(Device::Cpu)?
                .f_contiguous()?
                .f_view([-1])?;
            let p: Vec<f32> = Vec::<f32>::try_from(p)?;
            forward_seconds += t.elapsed().as_secs_f64();
            ensure!(
                p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "Invalid network probabilities"
            );
            for (p, &origin) in p.as_chunks::<{ 96 * 96 }>().0.iter().zip(&active) {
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
pub fn load_network(
    checkpoint: &Path,
    o: &Options,
    device: Device,
) -> Result<(model::Studio, Value)> {
    let _guard = tch::no_grad_guard();
    let mut weights = model::Weights::open(checkpoint, &o.checkpoint_sha256, device)?;
    let network = model::Studio::new(&mut weights)?;
    let inventory = weights.finish()?;
    eprintln!(
        "{} tensors consumed once; {} parameters",
        inventory["tensors_total"], inventory["parameter_count"]
    );
    Ok((network, inventory))
}
pub fn infer(checkpoint: &Path, input: &Path, out: &Path, o: &Options) -> Result<Value> {
    ensure!(fs::symlink_metadata(out).is_err(), "OUT_DIR already exists");
    let total_start = Instant::now();
    let device = validate_options(o)?;
    let volume = read_stack(input)?;
    let planes = plane_indices(volume.dim().0, o.first_plane, o.reverse)?;
    let input_hash = file_hash(input)?;
    // Atomic directory claim; an interrupted run remains incomplete and is never reused.
    fs::create_dir(out)?;
    let (network, inventory) = load_network(checkpoint, o, device)?;
    let p = predict(&network, &volume, o, device)?;
    let (_, h, w) = volume.dim();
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
    let result = json!({"schema_version":1,"checkpoint":checkpoint,"checkpoint_sha256":inventory["checkpoint_sha256"],"expected_checkpoint_sha256":o.checkpoint_sha256,"stack":input,"stack_sha256":input_hash,"input_shape_phw":volume.shape(),"output_shape_hw":[h,w],"first_plane":o.first_plane,"reverse":o.reverse,"planes_used_in_input_order":planes,"stride":o.stride,"batch_size":o.batch_size,"threads":o.threads,"interop_threads":1,"device":o.device,"precision":"float32","blend":"pixel-centred Hann96","window_size":128,"output_window_size":96,"context_margin":16,"clip":[0,200],"divisor":255,"windows_total":p.total,"windows_run":p.run,"windows_skipped":p.skipped,"seconds":p.seconds,"forward_seconds":p.forward_seconds,"seconds_per_run_window":if p.run>0 {Some(p.forward_seconds/p.run as f64)} else {None},"total_seconds":total_start.elapsed().as_secs_f64(),"parameter_count":inventory["parameter_count"],"tensors_consumed_once":inventory["tensors_consumed_once"],"probability_range":[min,max],"probabilities_sha256":file_hash(&out.join("probabilities.npy"))?,"probabilities_u8_sha256":file_hash(&out.join("probabilities-u8.npy"))?,"binary_sha256":file_hash(&std::env::current_exe()?)?});
    for name in ["probabilities.npy", "probabilities-u8.npy"] {
        File::open(out.join(name))?.sync_all()?;
    }
    write_json(&out.join("complete.json"), &result)?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(result)
}
pub fn compare_devices(
    checkpoint: &Path,
    input: &Path,
    origin: (usize, usize),
    o: &Options,
) -> Result<Value> {
    let mut gpu_opt = o.clone();
    gpu_opt.device = "mps".into();
    validate_options(&gpu_opt)?;
    let volume = crop256(&read_stack(input)?, origin.0, origin.1)?;
    let mut cpu_opt = o.clone();
    cpu_opt.device = "cpu".into();
    let (cpu, _) = load_network(checkpoint, &cpu_opt, Device::Cpu)?;
    let a = predict(&cpu, &volume, &cpu_opt, Device::Cpu)?;
    drop(cpu);
    let (gpu, _) = load_network(checkpoint, &gpu_opt, Device::Mps)?;
    let b = predict(&gpu, &volume, &gpu_opt, Device::Mps)?;
    let delta = a
        .probabilities
        .iter()
        .zip(&b.probabilities)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0f32, f32::max);
    let report = json!({"crop_yx":[origin.0,origin.1],"shape_hw":[256,256],"max_absolute_difference":delta,"checkpoint_sha256":file_hash(checkpoint)?,"stack_sha256":file_hash(input)?,"first_plane":o.first_plane,"reverse":o.reverse,"stride":o.stride,"batch_size":o.batch_size,"threads":o.threads,"cpu_seconds":a.seconds,"mps_seconds":b.seconds});
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn origins_hand_worked() {
        assert_eq!(axis_starts(96, 64), [0, 64]);
        assert_eq!(axis_starts(160, 64), [0, 64, 128]);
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
    fn reflect_edges_exclude_endpoints_and_repeat() {
        let values: Vec<_> = (-5..=8).map(|i| reflect(i, 4)).collect();
        assert_eq!(values, [1, 2, 3, 2, 1, 0, 1, 2, 3, 2, 1, 0, 1, 2]);
        assert_eq!(reflect(-999, 1), 0);
        let v = Array3::from_shape_fn((16, 160, 160), |(_, y, x)| ((y + x) % 256) as u8);
        let p = crop(&v, &[0], 0, 0);
        assert_eq!(p[0], 32);
        assert_eq!(p[16 * 128 + 16], 0);
        let p = crop(&v, &[0], 128, 128);
        // Clipped range 112..159. 48 -> 158; 94 ->112; 95 ->113.
        assert_eq!(p[48 * 128], 14);
        assert_eq!(p[94 * 128], 224);
        assert_eq!(p[95 * 128], 225);
        assert_eq!(p[48], 14);
        assert_eq!(p[94], 224);
        assert_eq!(p[95], 225);
        let p = crop(&v, &[0], 0, 128);
        assert_eq!(p[16 * 128 + 48], 158);
        let p = crop(&v, &[0], 128, 0);
        assert_eq!(p[48 * 128 + 16], 158);
    }
    #[test]
    fn hann_hand_values_symmetry_and_constant_blend() {
        let k = hann96();
        // sin(pi/192)^2 = .0002677062618; sin(95*pi/192)^2 = .9997322937382.
        assert!((f64::from(k[0]) - 7.1666643e-8).abs() < 1e-13);
        assert!((f64::from(k[47 * 96 + 47]) - 0.9994646591).abs() < 1e-7);
        assert!((f64::from(k[23 * 96 + 23]) - 0.2339080932).abs() < 1e-7);
        assert!((k.iter().sum::<f32>() - 2304.0).abs() < 0.02);
        for y in 0..96 {
            for x in 0..96 {
                assert!((k[y * 96 + x] - k[(95 - y) * 96 + 95 - x]).abs() < 1e-7);
            }
        }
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
    }
    #[test]
    fn selected_planes_and_reversal() -> Result<()> {
        assert_eq!(plane_indices(17, 0, false)?, (0..16).collect::<Vec<_>>());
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
    fn nearest_even_rounding() {
        for (p, v) in [
            (0., 0),
            (0.5, 128),
            (1., 255),
            (2.5 / 255., 2),
            (3.5 / 255., 4),
        ] {
            assert_eq!(round_probability(p), v);
        }
    }
    #[test]
    fn explicit_device_gate() -> Result<()> {
        assert_eq!(choose_device("cpu", false)?, Device::Cpu);
        assert_eq!(choose_device("mps", true)?, Device::Mps);
        assert!(choose_device("mps", false).is_err());
        assert!(choose_device("cuda", true).is_err());
        Ok(())
    }
}
