//! The release's training augmentation: the legacy step, then `scroll-shift-v2`.
//!
//! Reference, read only and never run: the release's repository
//! (`github.com/priyankaranke/vesuvius-studio-multiscroll-cpt`, commit `235e3be8`):
//! - `sparse_data.py` is `donor-studio-resunet-scratch-20260926/sparse_data.py`
//!   (`augment` 27-42, `parameters` 45-51);
//! - `scroll_augment.py` is `pherc1447-architecture-study-20260906/scroll_augment.py`
//!   (`PRESET` 12-20, `PRESET_V2` 22-28, `warp` 53-76, `augment` 79-124, `appearance_v2`
//!   127-156);
//! - `train_softloss.py` is `studio-softloss-20261023/train_softloss.py` (296 and 367: one
//!   `parameters(rng, 64)` per update, then `augment(raw, state, params, augmentation_rng)`).
//!
//! Host-side draws come from `StdRng` in the reference's order and structure; its NumPy stream
//! is not reproduced, so no run matches the reference update for update. Tensor work runs on
//! the input's device, in float32, with the reference's operators in the reference's order.
//!
//! Where this port departs from the reference:
//! - the warp samples a context widened from 224 to 256 px by its own edge, over (x, y) and
//!   then through depth, where the reference makes one call over (x, y, z) on the bare
//!   context: the same map, but an unwarped example now comes out equal to its input on the
//!   CPU and the Apple GPU (see `sample`; a test measures it against the reference's call);
//! - the Gaussian noise comes from LibTorch's global generator, reseeded on every call with a
//!   seed drawn on the host (`tch` 0.24 has no separate generator object), where the reference
//!   seeds a private `torch.Generator` (scroll_augment.py:118). For the Apple GPU, whose
//!   generator that reseeding does not reach, the noise is drawn on the CPU and moved;
//! - the output is divided by 255 as the brief and `ink-studio` do, where sparse_data.py:42
//!   multiplies by the float `1/255`: at most one float32 step apart;
//! - a depth-response bound of zero gives a zero curve (`Preset::identity`), where the
//!   reference's formula divides zero by zero; the reference's bounds never take that path;
//! - `einsum('nij,nhwj->nhwi')` (scroll_augment.py:59) is written out as its two sums.
use crate::model::PLANES;
use anyhow::{Result, ensure};
use rand::{Rng, distributions::Standard, rngs::StdRng};
use rand_distr::StandardNormal;
use tch::{Device, Kind, Tensor};

/// Side in pixels of the context every crop arrives with (sparse_data.py:169 fetches 224).
pub const CONTEXT: i64 = 224;
/// Side in pixels of the window the model sees (sparse_data.py:41 passes 128).
pub const WINDOW: i64 = 128;
/// sparse_data.py:46 `rng.integers(0, 129)`: the greatest crop offset on each axis.
const OFFSET_MAX: i64 = 128;
/// sparse_data.py:47-48 and 50: the legacy ranges and the chance of a dropped plane.
const GAIN: [f64; 2] = [0.8, 1.2];
const BIAS: [f64; 2] = [-15., 15.];
const DROP_PROBABILITY: f64 = 0.2;
/// Side of every grid of control points: the literal 3 of scroll_augment.py:91, 98, 104 and 136
/// (`surface_control_grid` in `PRESET_V2`).
const CONTROL: i64 = 3;
/// `F.grid_sample` modes as LibTorch numbers them.
const BILINEAR: i64 = 0;
const NEAREST: i64 = 1;
const BORDER: i64 = 1;

/// sparse_data.py:45-51 `parameters`: the tuple `(gain, bias, rotation, flip, drop)`.
///
/// Reference quirk kept: gain and bias are per example, while the turn, the flip and the
/// dropped plane are one draw for the whole update.
#[derive(Clone, Debug, PartialEq)]
pub struct Legacy {
    /// Per example, a factor on the grey levels (:47).
    pub gain: Vec<f64>,
    /// Per example, grey levels added after the gain (:48).
    pub bias: Vec<f64>,
    /// Quarter turns of the whole update, as `rot90(turns, [-2, -1])` (:34, :49): one turn
    /// carries the top right corner to the top left (anticlockwise, row 0 drawn on top).
    pub turns: i64,
    /// Reverse the columns of the whole update after the turns (:35-36, :49).
    pub flip: bool,
    /// Plane of the whole update replaced by the mean over planes (:37-38, :50).
    pub drop: Option<i64>,
}
impl Legacy {
    /// Gain 1, bias 0, no turn, no flip, no dropped plane: sparse_data.py:33-38 leave the
    /// input unchanged.
    pub fn neutral(n: usize) -> Self {
        Self {
            gain: vec![1.; n],
            bias: vec![0.; n],
            turns: 0,
            flip: false,
            drop: None,
        }
    }
}

/// `[0, 1)`, as `Generator.random`.
fn unit(rng: &mut StdRng) -> f64 {
    rng.sample(Standard)
}

/// `Generator.uniform`: `low + (high - low) * u`. Unlike `gen_range`, `low == high` is allowed
/// and returns that value, which `Preset::identity` relies on.
fn uniform(rng: &mut StdRng, low: f64, high: f64) -> f64 {
    low + (high - low) * unit(rng)
}

fn uniforms(rng: &mut StdRng, low: f64, high: f64, count: usize) -> Vec<f64> {
    (0..count).map(|_| uniform(rng, low, high)).collect()
}

/// scroll_augment.py:83 `selected`: one draw per example, made whatever the probability.
fn selections(rng: &mut StdRng, probability: f64, n: usize) -> Vec<bool> {
    (0..n).map(|_| unit(rng) < probability).collect()
}

/// sparse_data.py:45-51 `parameters(rng, n)`: the crop offsets `(oy, ox)` of each example,
/// uniform integers in 0..=128, and the legacy parameters: gain uniform in 0.8..1.2, bias
/// uniform in -15..15 grey levels, quarter turns uniform in 0..4, a flip with probability
/// 0.5, and with probability 0.2 one plane in 0..16 to replace by the mean over planes.
///
/// Reference quirk kept: the plane index is drawn only when the plane drop is selected (:50).
pub fn draw(rng: &mut StdRng, n: usize) -> (Vec<[i64; 2]>, Legacy) {
    let offsets = (0..n)
        .map(|_| [rng.gen_range(0..=OFFSET_MAX), rng.gen_range(0..=OFFSET_MAX)])
        .collect();
    let gain = uniforms(rng, GAIN[0], GAIN[1], n);
    let bias = uniforms(rng, BIAS[0], BIAS[1], n);
    let turns = rng.gen_range(0..4);
    let flip = rng.gen_range(0..2) == 1;
    let drop = (unit(rng) < DROP_PROBABILITY).then(|| rng.gen_range(0..PLANES));
    (
        offsets,
        Legacy {
            gain,
            bias,
            turns,
            flip,
            drop,
        },
    )
}

/// Every probability and range of `scroll-shift-v2`: scroll_augment.py:12-20 `PRESET` and
/// 22-28 `PRESET_V2['additional']`, with the literals `augment` (79-124) uses in their place.
///
/// Probabilities select examples one by one. Reference quirk kept: `xy_blur_sigma`,
/// `low_resolution_scale`, `depth_blur_mix` and the three `anisotropic_sigma_*` and
/// orientation ranges are one draw for the whole update, shared by its selected examples.
#[derive(Clone, Debug, PartialEq)]
pub struct Preset {
    /// :84 chance of the in-plane warp (rotation, scale, shear, smooth displacement).
    pub spatial_probability: f64,
    /// :85 rotation uniform in plus or minus this many degrees.
    pub rotation_degrees: f64,
    /// :86 scale along x and along y, each uniform in this range.
    pub scale: [f64; 2],
    /// :87 shear uniform in plus or minus this.
    pub shear: f64,
    /// :91 the 3x3 control points of the x and y displacement, pixels, plus or minus this.
    pub smooth_xy_displacement_pixels: f64,
    /// :93 chance of the depth warp (shift, two tilts, scale about the middle plane).
    pub depth_probability: f64,
    /// :94 depth shift in planes, plus or minus this.
    pub depth_shift_planes: f64,
    /// :94 depth tilt in planes at the window's edge, along x and along y, plus or minus this.
    pub depth_tilt_planes: f64,
    /// :94 depth scale about the middle plane; the reference draws `scale - 1` in -0.1..0.1.
    pub depth_scale: [f64; 2],
    /// :97 chance of the surface curvature (`PRESET_V2`).
    pub surface_curvature_probability: f64,
    /// :98 the 3x3 control points of the curvature, planes, plus or minus this.
    pub surface_curvature_planes: f64,
    /// :102 chance of the gamma change.
    pub gamma_probability: f64,
    /// :102 gamma uniform in this range.
    pub gamma: [f64; 2],
    /// :105 chance of the multiplicative bias field.
    pub bias_field_probability: f64,
    /// :104 standard deviation of the 3x3 control points of the field's logarithm.
    pub bias_field_log_sigma: f64,
    /// :111 chance of the in-plane Gaussian blur.
    pub xy_blur_probability: f64,
    /// :106 its sigma in pixels (5 taps), one draw per update.
    pub xy_blur_sigma: [f64; 2],
    /// :115 chance of the low-resolution round trip.
    pub low_resolution_probability: f64,
    /// :112 its reduced side as a share of the window, one draw per update.
    pub low_resolution_scale: [f64; 2],
    /// :117 chance of the smoothing through depth.
    pub depth_blur_probability: f64,
    /// :117 its mix with the 3-plane mean, one draw per update (a literal in the reference).
    pub depth_blur_mix: [f64; 2],
    /// :121 chance of the Gaussian noise.
    pub noise_probability: f64,
    /// :121 its standard deviation in grey levels.
    pub noise_sigma_gray8: [f64; 2],
    /// :138 chance of the local contrast change (`PRESET_V2`).
    pub local_contrast_probability: f64,
    /// :136 the 3x3 control points of the contrast gain.
    pub local_contrast_gain: [f64; 2],
    /// :133 side of the box mean taken as the local background.
    pub local_background_kernel: i64,
    /// :147 chance of the response change through depth (`PRESET_V2`).
    pub depth_response_probability: f64,
    /// :146 bound of the gain curve through depth.
    pub depth_gain_bound: f64,
    /// :146 bound of the bias curve through depth, grey levels.
    pub depth_bias_gray8_bound: f64,
    /// :142 knots of each curve through depth.
    pub depth_response_knots: i64,
    /// :156 chance of the anisotropic blur (`PRESET_V2`).
    pub anisotropic_blur_probability: f64,
    /// :149 sigma along the kernel's long axis, pixels (7x7 taps), one draw per update.
    pub anisotropic_sigma_major: [f64; 2],
    /// :149 sigma along its short axis, one draw per update.
    pub anisotropic_sigma_minor: [f64; 2],
    /// :150 direction of the long axis from x towards y, one draw per update; the reference
    /// draws the same range in radians.
    pub anisotropic_orientation_degrees: [f64; 2],
    /// :155 mix of each selected example with its blurred copy.
    pub anisotropic_blur_mix: [f64; 2],
}
impl Preset {
    /// scroll_augment.py:12-28 `PRESET_V2`, the values `preset('scroll-shift-v2')` returns and
    /// `augment` (79-124) and `appearance_v2` (127-156) use.
    pub fn scroll_shift_v2() -> Self {
        Self {
            spatial_probability: 0.5,
            rotation_degrees: 8.,
            scale: [0.9, 1.1],
            shear: 0.05,
            smooth_xy_displacement_pixels: 0.8,
            depth_probability: 0.5,
            depth_shift_planes: 1.,
            depth_tilt_planes: 0.4,
            depth_scale: [0.9, 1.1],
            surface_curvature_probability: 0.35,
            surface_curvature_planes: 0.6,
            gamma_probability: 0.35,
            gamma: [0.85, 1.18],
            bias_field_probability: 0.3,
            bias_field_log_sigma: 0.05,
            xy_blur_probability: 0.25,
            xy_blur_sigma: [0.4, 0.9],
            low_resolution_probability: 0.2,
            low_resolution_scale: [0.8, 1.],
            depth_blur_probability: 0.2,
            depth_blur_mix: [0.1, 0.3],
            noise_probability: 0.35,
            noise_sigma_gray8: [0., 3.],
            local_contrast_probability: 0.35,
            local_contrast_gain: [0.8, 1.2],
            local_background_kernel: 9,
            depth_response_probability: 0.25,
            depth_gain_bound: 0.06,
            depth_bias_gray8_bound: 3.,
            depth_response_knots: 4,
            anisotropic_blur_probability: 0.25,
            anisotropic_sigma_major: [0.6, 1.1],
            anisotropic_sigma_minor: [0.3, 0.6],
            anisotropic_orientation_degrees: [0., 180.],
            anisotropic_blur_mix: [0.25, 0.65],
        }
    }

    /// For tests: every probability of scroll_augment.py:84-156 at zero and every amplitude
    /// drawn per example at its neutral value, so the output is the context's central window.
    /// The ranges drawn once per update keep the reference's values: a blur sigma has no
    /// neutral value, and no example is selected to receive them.
    pub fn identity() -> Self {
        Self {
            spatial_probability: 0.,
            rotation_degrees: 0.,
            scale: [1., 1.],
            shear: 0.,
            smooth_xy_displacement_pixels: 0.,
            depth_probability: 0.,
            depth_shift_planes: 0.,
            depth_tilt_planes: 0.,
            depth_scale: [1., 1.],
            surface_curvature_probability: 0.,
            surface_curvature_planes: 0.,
            gamma_probability: 0.,
            gamma: [1., 1.],
            bias_field_probability: 0.,
            bias_field_log_sigma: 0.,
            xy_blur_probability: 0.,
            low_resolution_probability: 0.,
            depth_blur_probability: 0.,
            noise_probability: 0.,
            noise_sigma_gray8: [0., 0.],
            local_contrast_probability: 0.,
            local_contrast_gain: [1., 1.],
            depth_response_probability: 0.,
            depth_gain_bound: 0.,
            depth_bias_gray8_bound: 0.,
            anisotropic_blur_probability: 0.,
            anisotropic_blur_mix: [0., 0.],
            ..Self::scroll_shift_v2()
        }
    }
}

/// Every host-side draw of one `scroll-shift-v2` call, in the order scroll_augment.py:84-156
/// makes them. Amplitudes are held as drawn; the `bool` vectors say which examples receive
/// each optional transform (the reference draws both whether or not an example is selected).
/// Returned by `augment_traced` so a run can count and log its selections.
#[derive(Clone, Debug, PartialEq)]
pub struct Draws {
    /// :84 examples that receive the in-plane warp.
    pub spatial: Vec<bool>,
    /// :85 rotation of each example, degrees.
    pub angle_degrees: Vec<f64>,
    /// :86 scale of each example along x and along y.
    pub scales: Vec<[f64; 2]>,
    /// :87 shear of each example.
    pub shear: Vec<f64>,
    /// :91 `[n,2,3,3]` row-major: per example the x then the y displacement, pixels, each a
    /// 3x3 grid of control points with rows along y.
    pub displacement: Vec<f64>,
    /// :93 examples that receive the depth warp.
    pub depth: Vec<bool>,
    /// :94 per example `[shift, tilt along x, tilt along y, scale - 1]`, planes.
    pub depth_parameters: Vec<[f64; 4]>,
    /// :97 examples that receive the surface curvature.
    pub curvature: Vec<bool>,
    /// :98 `[n,1,3,3]` control points of the curvature, planes.
    pub curvature_field: Vec<f64>,
    /// :102 gamma of each example.
    pub gamma: Vec<f64>,
    /// :102 examples that receive it.
    pub gamma_selected: Vec<bool>,
    /// :104 `[n,1,3,3]` control points of the logarithm of the bias field.
    pub bias_field: Vec<f64>,
    /// :105 examples that receive it.
    pub bias_field_selected: Vec<bool>,
    /// :106 sigma of the in-plane blur, pixels: one draw for the update.
    pub blur_sigma: f64,
    /// :111 examples that receive it.
    pub blur_selected: Vec<bool>,
    /// :112 reduced side as a share of the window: one draw for the update.
    pub low_resolution_scale: f64,
    /// :115 examples that receive the low-resolution round trip.
    pub low_resolution_selected: Vec<bool>,
    /// :117 examples that receive the smoothing through depth.
    pub depth_blur_selected: Vec<bool>,
    /// :117 its mix: one draw for the update, made after the selections.
    pub depth_blur_mix: f64,
    /// :118 seed of the device-side Gaussian noise, in 0..2^63-1.
    pub noise_seed: i64,
    /// :121 standard deviation of the noise of each example, grey levels.
    pub noise_amplitude: Vec<f64>,
    /// :121 examples that receive it.
    pub noise_selected: Vec<bool>,
    /// :136 `[n,1,3,3]` control points of the local contrast gain.
    pub local_gain: Vec<f64>,
    /// :138 examples that receive it.
    pub local_contrast_selected: Vec<bool>,
    /// :146 `[n,1,knots]` knots of the gain curve through depth.
    pub depth_gain_knots: Vec<f64>,
    /// :146 `[n,1,knots]` knots of the bias curve through depth, grey levels.
    pub depth_bias_knots: Vec<f64>,
    /// :147 examples that receive the two curves.
    pub depth_response_selected: Vec<bool>,
    /// :149 sigma along the long axis of the anisotropic kernel: one draw for the update.
    pub anisotropic_major: f64,
    /// :149 sigma along its short axis: one draw for the update.
    pub anisotropic_minor: f64,
    /// :150 direction of the long axis, degrees from x towards y: one draw for the update.
    pub anisotropic_angle_degrees: f64,
    /// :155 mix of each example with its blurred copy.
    pub anisotropic_mix: Vec<f64>,
    /// :156 examples that receive it.
    pub anisotropic_selected: Vec<bool>,
}
impl Draws {
    /// The draws of scroll_augment.py:84-122 `augment` and 136-156 `appearance_v2` for `n`
    /// examples, in the reference's order: for each transform the per-example and per-update
    /// draws the reference makes, selected or not.
    pub fn new(rng: &mut StdRng, n: usize, p: &Preset) -> Self {
        let grid = (CONTROL * CONTROL) as usize;
        let spatial = selections(rng, p.spatial_probability, n);
        let angle_degrees = uniforms(rng, -p.rotation_degrees, p.rotation_degrees, n);
        let scales = (0..n)
            .map(|_| [(); 2].map(|_| uniform(rng, p.scale[0], p.scale[1])))
            .collect();
        let shear = uniforms(rng, -p.shear, p.shear, n);
        let reach = p.smooth_xy_displacement_pixels;
        let displacement = uniforms(rng, -reach, reach, n * 2 * grid);
        let depth = selections(rng, p.depth_probability, n);
        // :94 four arrays of n, stacked: every shift is drawn before the first tilt.
        let shift = uniforms(rng, -p.depth_shift_planes, p.depth_shift_planes, n);
        let tilt_x = uniforms(rng, -p.depth_tilt_planes, p.depth_tilt_planes, n);
        let tilt_y = uniforms(rng, -p.depth_tilt_planes, p.depth_tilt_planes, n);
        let stretch = uniforms(rng, p.depth_scale[0] - 1., p.depth_scale[1] - 1., n);
        let depth_parameters = (0..n)
            .map(|i| [shift[i], tilt_x[i], tilt_y[i], stretch[i]])
            .collect();
        let curvature = selections(rng, p.surface_curvature_probability, n);
        let bend = p.surface_curvature_planes;
        let curvature_field = uniforms(rng, -bend, bend, n * grid);
        let gamma = uniforms(rng, p.gamma[0], p.gamma[1], n);
        let gamma_selected = selections(rng, p.gamma_probability, n);
        let bias_field = (0..n * grid)
            .map(|_| p.bias_field_log_sigma * rng.sample::<f64, _>(StandardNormal))
            .collect();
        let bias_field_selected = selections(rng, p.bias_field_probability, n);
        let blur_sigma = uniform(rng, p.xy_blur_sigma[0], p.xy_blur_sigma[1]);
        let blur_selected = selections(rng, p.xy_blur_probability, n);
        let low_resolution_scale =
            uniform(rng, p.low_resolution_scale[0], p.low_resolution_scale[1]);
        let low_resolution_selected = selections(rng, p.low_resolution_probability, n);
        let depth_blur_selected = selections(rng, p.depth_blur_probability, n);
        let depth_blur_mix = uniform(rng, p.depth_blur_mix[0], p.depth_blur_mix[1]);
        let noise_seed = rng.gen_range(0..i64::MAX);
        let noise_amplitude = uniforms(rng, p.noise_sigma_gray8[0], p.noise_sigma_gray8[1], n);
        let noise_selected = selections(rng, p.noise_probability, n);
        let local_gain = uniforms(
            rng,
            p.local_contrast_gain[0],
            p.local_contrast_gain[1],
            n * grid,
        );
        let local_contrast_selected = selections(rng, p.local_contrast_probability, n);
        let knots = n * p.depth_response_knots as usize;
        let depth_gain_knots = uniforms(rng, -p.depth_gain_bound, p.depth_gain_bound, knots);
        let depth_bias_knots = uniforms(
            rng,
            -p.depth_bias_gray8_bound,
            p.depth_bias_gray8_bound,
            knots,
        );
        let depth_response_selected = selections(rng, p.depth_response_probability, n);
        let [major, minor, turn] = [
            p.anisotropic_sigma_major,
            p.anisotropic_sigma_minor,
            p.anisotropic_orientation_degrees,
        ]
        .map(|range| uniform(rng, range[0], range[1]));
        let anisotropic_mix =
            uniforms(rng, p.anisotropic_blur_mix[0], p.anisotropic_blur_mix[1], n);
        let anisotropic_selected = selections(rng, p.anisotropic_blur_probability, n);
        Self {
            spatial,
            angle_degrees,
            scales,
            shear,
            displacement,
            depth,
            depth_parameters,
            curvature,
            curvature_field,
            gamma,
            gamma_selected,
            bias_field,
            bias_field_selected,
            blur_sigma,
            blur_selected,
            low_resolution_scale,
            low_resolution_selected,
            depth_blur_selected,
            depth_blur_mix,
            noise_seed,
            noise_amplitude,
            noise_selected,
            local_gain,
            local_contrast_selected,
            depth_gain_knots,
            depth_bias_knots,
            depth_response_selected,
            anisotropic_major: major,
            anisotropic_minor: minor,
            anisotropic_angle_degrees: turn,
            anisotropic_mix,
            anisotropic_selected,
        }
    }

    /// Refuses draws made for another batch size or preset, and kernels that would turn the
    /// whole update into NaN.
    fn check(&self, n: usize, p: &Preset) -> Result<()> {
        let grid = (CONTROL * CONTROL) as usize;
        let knots = n * p.depth_response_knots as usize;
        let flags = [
            &self.spatial,
            &self.depth,
            &self.curvature,
            &self.gamma_selected,
            &self.bias_field_selected,
            &self.blur_selected,
            &self.low_resolution_selected,
            &self.depth_blur_selected,
            &self.noise_selected,
            &self.local_contrast_selected,
            &self.depth_response_selected,
            &self.anisotropic_selected,
        ];
        let values = [
            (&self.angle_degrees, n),
            (&self.shear, n),
            (&self.displacement, n * 2 * grid),
            (&self.curvature_field, n * grid),
            (&self.gamma, n),
            (&self.bias_field, n * grid),
            (&self.noise_amplitude, n),
            (&self.local_gain, n * grid),
            (&self.depth_gain_knots, knots),
            (&self.depth_bias_knots, knots),
            (&self.anisotropic_mix, n),
        ];
        ensure!(
            flags.iter().all(|f| f.len() == n)
                && values.iter().all(|(v, count)| v.len() == *count)
                && self.scales.len() == n
                && self.depth_parameters.len() == n,
            "Draws were not made for {n} examples of this preset"
        );
        ensure!(
            self.blur_sigma > 0. && self.anisotropic_major > 0. && self.anisotropic_minor > 0.,
            "Blur sigmas must be positive"
        );
        Ok(())
    }
}

/// Host values as float32 of the given shape on `device`, as `torch.as_tensor(a, float32)`.
fn tensor(values: &[f64], shape: &[i64], device: Device) -> Result<Tensor> {
    let values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    Ok(Tensor::f_from_slice(&values)?
        .f_view(shape)?
        .f_to_device(device)?)
}

/// One value per example as `[n,1,1,1,1]`.
fn column(values: &[f64], device: Device) -> Result<Tensor> {
    tensor(values, &[values.len() as i64, 1, 1, 1, 1], device)
}

/// scroll_augment.py:83 `selected`: 1 where the example is selected, as `[n,1,1,1,1]`.
fn mask(flags: &[bool], device: Device) -> Result<Tensor> {
    let values: Vec<f64> = flags.iter().map(|&f| f64::from(u8::from(f))).collect();
    column(&values, device)
}

/// sparse_data.py:28-38: uint8 `[n,h,w,planes]` and `[n,h,w]` to float32 `[n,1,planes,h,w]`
/// and `[n,1,h,w]`: gain and bias, clamp at 0, quarter turns, flip, plane drop.
fn legacy_step(raw: &Tensor, state: &Tensor, legacy: &Legacy) -> Result<(Tensor, Tensor)> {
    let device = raw.device();
    let x = raw
        .f_permute([0, 3, 1, 2])?
        .f_unsqueeze(1)?
        .f_to_kind(Kind::Float)?;
    let state = state.f_unsqueeze(1)?.f_to_kind(Kind::Float)?;
    let x = (x * column(&legacy.gain, device)? + column(&legacy.bias, device)?).f_clamp_min(0.)?;
    let x = x.f_rot90(legacy.turns, [-2, -1])?;
    let state = state.f_rot90(legacy.turns, [-2, -1])?;
    let (x, state) = if legacy.flip {
        (x.f_flip([-1])?, state.f_flip([-1])?)
    } else {
        (x, state)
    };
    if let Some(plane) = legacy.drop {
        // :38 the mean is over all planes, the dropped one among them. `x` is this function's
        // own tensor (the clamp above made it), so writing into it leaves `raw` alone.
        let mean = x.f_mean_dim(2i64, false, Kind::Float)?;
        x.f_select(2, plane)?.f_copy_(&mean)?;
    }
    Ok((x, state))
}

/// A 3x3 grid of control points per example and channel, `[n,channels,3,3]` row-major (rows
/// along y), spread over `side` pixels as `F.interpolate(mode='bilinear',
/// align_corners=False)` spreads it.
fn spread(values: &[f64], channels: i64, side: i64, device: Device) -> Result<Tensor> {
    let n = values.len() as i64 / (channels * CONTROL * CONTROL);
    Ok(
        tensor(values, &[n, channels, CONTROL, CONTROL], device)?.f_upsample_bilinear2d(
            [side, side],
            false,
            None,
            None,
        )?,
    )
}

/// The tensors of one warp: `theta` `[n,2,2]`, `displacement` `[n,2,window,window]` (x then
/// y, pixels), `depth_parameters` `[n,4]` and `depth_field` `[n,1,window,window]` (planes).
struct Geometry {
    theta: Tensor,
    displacement: Tensor,
    depth_parameters: Tensor,
    depth_field: Tensor,
}

/// scroll_augment.py:84-99: the warp of each example from its draws, left at the identity
/// where the example is not selected.
fn geometry(d: &Draws, window: i64, device: Device) -> Result<Geometry> {
    let examples = d.spatial.len();
    let n = examples as i64;
    let on = |flags: &[bool], i: usize| f64::from(u8::from(flags[i]));
    // Host values of each example, zeroed where its flag is off (:91, :98).
    let gated = |values: &[f64], flags: &[bool]| -> Vec<f64> {
        let each = values.len() / examples;
        values
            .iter()
            .enumerate()
            .map(|(k, v)| v * on(flags, k / each))
            .collect()
    };
    // :84-90 rotation times scale, plus shear, about the window's centre.
    let mut theta = Vec::with_capacity(4 * examples);
    for i in 0..examples {
        let s = on(&d.spatial, i);
        let angle = d.angle_degrees[i].to_radians() * s;
        let [scale_x, scale_y] = d.scales[i].map(|v| 1. + (v - 1.) * s);
        theta.extend([
            angle.cos() * scale_x,
            -angle.sin() * scale_y + d.shear[i] * s,
            angle.sin() * scale_x,
            angle.cos() * scale_y,
        ]);
    }
    // :94
    let depth_parameters: Vec<f64> = d
        .depth_parameters
        .iter()
        .enumerate()
        .flat_map(|(i, row)| row.map(|v| v * on(&d.depth, i)))
        .collect();
    Ok(Geometry {
        theta: tensor(&theta, &[n, 2, 2], device)?,
        displacement: spread(&gated(&d.displacement, &d.spatial), 2, window, device)?,
        depth_parameters: tensor(&depth_parameters, &[n, 4], device)?,
        // :96-100 the curvature shares the one resampling pass.
        depth_field: spread(&gated(&d.curvature_field, &d.curvature), 1, window, device)?,
    })
}

/// Where each output voxel reads the context: `x` and `y` `[n,window,window]` in pixels from
/// the context's centre, shared by every plane and by the label, and `plane`
/// `[n,depth,window,window]`.
struct Sources {
    x: Tensor,
    y: Tensor,
    plane: Tensor,
}

/// scroll_augment.py:56-59 and 63-70 of `warp`: the coordinates one grid is made of.
fn sources(g: &Geometry, depth: i64, window: i64) -> Result<Sources> {
    let n = g.theta.size()[0];
    let device = g.theta.device();
    let xy = Tensor::f_arange(window, (Kind::Float, device))? - (window - 1) as f64 / 2.;
    let yy = xy.f_view([window, 1])?.f_expand([window, window], false)?;
    let xx = xy.f_view([1, window])?.f_expand([window, window], false)?;
    // :58-59 source = theta (x, y) + displacement, about the window's centre.
    let t = |i: i64, j: i64| -> Result<Tensor> {
        Ok(g.theta.f_select(1, i)?.f_select(1, j)?.f_view([n, 1, 1])?)
    };
    let x = t(0, 0)? * &xx + t(0, 1)? * &yy + g.displacement.f_select(1, 0)?;
    let y = t(1, 0)? * &xx + t(1, 1)? * &yy + g.displacement.f_select(1, 1)?;
    // :63-70 the depth offset fades to zero at the first and last plane.
    let z = Tensor::f_arange(depth, (Kind::Float, device))?.f_view([1, depth, 1, 1])?;
    let fade = (&z * std::f64::consts::PI / (depth - 1) as f64).f_sin()?;
    let p =
        |i: i64| -> Result<Tensor> { Ok(g.depth_parameters.f_select(1, i)?.f_view([n, 1, 1])?) };
    let half = window as f64 / 2.;
    let offset =
        p(0)? + p(1)? * (&xx / half) + p(2)? * (&yy / half) + g.depth_field.f_select(1, 0)?;
    let plane = &z
        + fade * (offset.f_unsqueeze(1)? + p(3)?.f_unsqueeze(1)? * (&z - (depth - 1) as f64 / 2.));
    Ok(Sources { x, y, plane })
}

/// scroll_augment.py:61-62 and 71-75 of `warp`: the CT `[n,1,depth,h,w]` read bilinearly
/// over (x, y, z) and the label `[n,1,h,w]` by its nearest pixel over (x, y), from the same
/// coordinates, both with `border` padding and pixel centres at half-integers.
///
/// The reference makes one `F.grid_sample` call over (x, y, z) on the bare context. This is
/// the same map, written so that an unwarped example comes out equal to its input on the CPU
/// and on the Apple GPU:
/// - the context is widened to the next power of two (224 to 256) by repeating its edge,
///   which is what `border` padding reads there. `grid_sample` turns a grid value back into a
///   pixel as `((g + 1) * side - 1) / 2` in float32, which lands on whole pixels exactly only
///   when `side` is a power of two: on the bare context an unwarped example comes out up to
///   3.5e-3 grey levels from its input on white noise;
/// - every plane is read bilinearly over (x, y), then each voxel is mixed linearly from the
///   two planes around its depth, the depth held inside the stack as `border` padding holds
///   it. Bilinear sampling over three axes is the product of the three, so the value is the
///   same; LibTorch's 3-D sampler on the Apple GPU leaves an unwarped example up to 3.8e-3
///   grey levels from its input, and has no nearest mode.
///
/// The test `the_sampler_equals_the_reference_call_to_rounding` measures the difference.
fn sample(raw: &Tensor, label: &Tensor, s: &Sources) -> Result<(Tensor, Tensor)> {
    let size = raw.size();
    let (depth, h, w) = (size[2], size[3], size[4]);
    // Pixels added before and after each side of the context.
    let margins = |side: i64| {
        let extra = (side as u64).next_power_of_two() as i64 - side;
        [extra / 2, extra - extra / 2]
    };
    let ([left, right], [top, bottom]) = (margins(w), margins(h));
    // :61-62 the context's centre is the window's centre; both sides are even. With no
    // margins these are the reference's expressions.
    let grid_x =
        (&s.x + ((w - 1) as f64 / 2. + left as f64) + 0.5) * 2. / (left + w + right) as f64 - 1.;
    let grid_y =
        (&s.y + ((h - 1) as f64 / 2. + top as f64) + 0.5) * 2. / (top + h + bottom) as f64 - 1.;
    let grid = Tensor::f_stack(&[grid_x, grid_y], -1)?;
    let widen = |t: &Tensor| t.f_pad([left, right, top, bottom], "replicate", None);
    // :74 over (x, y): the planes are the channels of one 2-D sampling.
    let planes = widen(&raw.f_squeeze_dim(1)?)?.f_grid_sampler(&grid, BILINEAR, BORDER, false)?;
    // :74 over z.
    let at = s.plane.f_clamp(0., (depth - 1) as f64)?;
    let below = at.f_floor()?;
    let share = &at - &below;
    let below = below.f_to_kind(Kind::Int64)?;
    let above = (&below + 1).f_clamp_max(depth - 1)?;
    let lower = planes.f_gather(1, &below, false)?;
    let upper = planes.f_gather(1, &above, false)?;
    let x = (&lower + (upper - &lower) * share).f_unsqueeze(1)?;
    // :75
    let y = widen(label)?.f_grid_sampler(&grid, NEAREST, BORDER, false)?;
    Ok((x, y))
}

/// scroll_augment.py:119-120 `torch.randn(..., generator=generator)`: standard normal values
/// on `device` from LibTorch's global generator, which the caller has just reseeded.
///
/// `tch::manual_seed` reseeds the CPU's generator and CUDA's, but in LibTorch 2.11 not the
/// Apple GPU's: `randn` there does not repeat after it. For that device the values are drawn
/// on the CPU and moved, so the same seed gives the same noise there too.
fn randn(size: &[i64], device: Device) -> Result<Tensor> {
    let home = if device == Device::Mps {
        Device::Cpu
    } else {
        device
    };
    Ok(Tensor::f_randn(size, (Kind::Float, home))?.f_to_device(device)?)
}

/// scroll_augment.py:79-124 `augment(raw, label, window, rng, 'scroll-shift-v2')` with the
/// draws already made: the shared warp, then gamma, bias field, blur, low resolution, depth
/// smoothing and noise on the CT, then `appearance_v2`, then the clamp at 0.
///
/// Reference quirk kept: every transform is computed for every example and mixed in by its 0
/// or 1 selection, so an unselected example passes through `x + (changed - x) * 0`.
fn scroll_shift(
    raw: &Tensor,
    label: &Tensor,
    window: i64,
    d: &Draws,
    p: &Preset,
) -> Result<(Tensor, Tensor)> {
    let size = raw.size();
    let (n, depth) = (size[0], size[2]);
    let device = raw.device();
    let (x, y) = sample(
        raw,
        label,
        &sources(&geometry(d, window, device)?, depth, window)?,
    )?;
    // :102-103 gamma on the 0..1 scale.
    let gamma = (column(&d.gamma, device)? - 1.) * mask(&d.gamma_selected, device)? + 1.;
    let x = (x.f_clamp_min(0.)? / 255.).f_pow(&gamma)? * 255.;
    // :104-105 a smooth multiplicative field, the same in every plane.
    let field = spread(&d.bias_field, 1, window, device)?.f_unsqueeze(1)?;
    let x = x * (field * mask(&d.bias_field_selected, device)?).f_exp()?;
    // :106-111 separable 5-tap Gaussian with replicated edges. Quirk: one sigma per update.
    let taps = Tensor::f_arange_start(-2, 3, (Kind::Float, device))?;
    let kernel = (-taps.f_square()? / (2. * d.blur_sigma * d.blur_sigma)).f_exp()?;
    let kernel = &kernel / kernel.f_sum(Kind::Float)?;
    let blurred = x
        .f_reshape([-1, 1, window, window])?
        .f_pad([2, 2, 0, 0], "replicate", None)?
        .f_conv2d::<Tensor>(
            &kernel.f_view([1, 1, 1, 5])?,
            None,
            [1, 1],
            [0, 0],
            [1, 1],
            1,
        )?
        .f_pad([0, 0, 2, 2], "replicate", None)?
        .f_conv2d::<Tensor>(
            &kernel.f_view([1, 1, 5, 1])?,
            None,
            [1, 1],
            [0, 0],
            [1, 1],
            1,
        )?
        .f_reshape_as(&x)?;
    let x = &x + (blurred - &x) * mask(&d.blur_selected, device)?;
    // :112-115 down with antialiasing, back up without; the planes are the channels. Quirk:
    // one reduced size per update; Python's `round` sends halves to the even integer.
    let low = ((window as f64 * d.low_resolution_scale).round_ties_even() as i64).max(2);
    let reduced = x
        .f_select(1, 0)?
        .f_internal_upsample_bilinear2d_aa([low, low], false, None, None)?
        .f_upsample_bilinear2d([window, window], false, None, None)?
        .f_unsqueeze(1)?;
    let x = &x + (reduced - &x) * mask(&d.low_resolution_selected, device)?;
    // :116-117 mean of each plane with its neighbours; the end planes have one. Quirk: one
    // mix per update.
    let smooth = x.f_avg_pool3d([3, 1, 1], [1, 1, 1], [1, 0, 0], false, false, None)?;
    let x = &x + (smooth - &x) * mask(&d.depth_blur_selected, device)? * d.depth_blur_mix;
    // :118-122 white noise plus one plane of noise shared through depth, each half the
    // variance. Both are drawn for every example, selected or not.
    tch::manual_seed(d.noise_seed);
    let noise = randn(&x.size(), device)?;
    let correlated = randn(&[n, 1, 1, window, window], device)?;
    let amplitude = column(&d.noise_amplitude, device)? * mask(&d.noise_selected, device)?;
    let x = &x + (noise + correlated) * 0.5f64.sqrt() * amplitude;
    // :123-124
    Ok((appearance_v2(x, d, p)?.f_clamp_min(0.)?, y))
}

/// scroll_augment.py:141-145 `depth_curve`: knots `[n,1,knots]` spread linearly over the
/// planes, made zero-mean, then scaled down where they pass `bound`. Returns `[n,1,depth,1,1]`.
fn depth_curve(knots: &[f64], n: i64, depth: i64, bound: f64, device: Device) -> Result<Tensor> {
    if bound == 0. {
        // Port only: the reference's formula is 0/0 here. `Preset::identity` sets this bound.
        return Ok(Tensor::f_zeros([n, 1, depth, 1, 1], (Kind::Float, device))?);
    }
    let curve = tensor(knots, &[n, 1, knots.len() as i64 / n], device)?.f_upsample_linear1d(
        [depth],
        false,
        None,
    )?;
    let curve = &curve - curve.f_mean_dim(-1i64, true, Kind::Float)?;
    let scale = (curve.f_abs()?.f_amax(-1i64, true)? / bound).f_clamp_min(1.)?;
    Ok((curve / scale).f_view([n, 1, depth, 1, 1])?)
}

/// scroll_augment.py:127-156 `appearance_v2`, CT only: local contrast about a box-mean
/// background, a gain and a bias curve through depth, and one rotated anisotropic blur.
fn appearance_v2(x: Tensor, d: &Draws, p: &Preset) -> Result<Tensor> {
    let size = x.size();
    let (n, depth, h, w) = (size[0], size[2], size[3], size[4]);
    let device = x.device();
    // :133-138 fine structure about the local background, scaled by a smooth gain.
    let k = p.local_background_kernel;
    let pad = k / 2;
    let background = x
        .f_reshape([-1, 1, h, w])?
        .f_pad([pad, pad, 0, 0], "replicate", None)?
        .f_avg_pool2d([1, k], [1, 1], [0, 0], false, true, None)?
        .f_pad([0, 0, pad, pad], "replicate", None)?
        .f_avg_pool2d([k, 1], [1, 1], [0, 0], false, true, None)?
        .f_reshape_as(&x)?;
    let gain = tensor(&d.local_gain, &[n, 1, CONTROL, CONTROL], device)?
        .f_upsample_bilinear2d([h, w], false, None, None)?
        .f_unsqueeze(1)?;
    let x = &x + (&x - background) * (gain - 1.) * mask(&d.local_contrast_selected, device)?;
    // :141-147
    let gain_z = depth_curve(&d.depth_gain_knots, n, depth, p.depth_gain_bound, device)?;
    let bias_z = depth_curve(
        &d.depth_bias_knots,
        n,
        depth,
        p.depth_bias_gray8_bound,
        device,
    )?;
    let x = &x + (&x * gain_z + bias_z) * mask(&d.depth_response_selected, device)?;
    // :148-156 one 7x7 kernel for every plane and example. Quirk: its sigmas and direction
    // are one draw per update; only the mix is per example.
    let (major, minor) = (d.anisotropic_major, d.anisotropic_minor);
    let (sin, cos) = d.anisotropic_angle_degrees.to_radians().sin_cos();
    let axis = Tensor::f_arange_start(-3, 4, (Kind::Float, device))?;
    let yy = axis.f_view([7, 1])?.f_expand([7, 7], false)?;
    let xx = axis.f_view([1, 7])?.f_expand([7, 7], false)?;
    let u = &xx * cos + &yy * sin;
    let v = xx.f_neg()? * sin + &yy * cos;
    let kernel = (((u / major).f_square()? + (v / minor).f_square()?) * -0.5).f_exp()?;
    let kernel = &kernel / kernel.f_sum(Kind::Float)?;
    let blurred = x
        .f_reshape([-1, 1, h, w])?
        .f_pad([3, 3, 3, 3], "replicate", None)?
        .f_conv2d::<Tensor>(
            &kernel.f_view([1, 1, 7, 7])?,
            None,
            [1, 1],
            [0, 0],
            [1, 1],
            1,
        )?
        .f_reshape_as(&x)?;
    let mix = column(&d.anisotropic_mix, device)?;
    Ok(&x + (blurred - &x) * mix * mask(&d.anisotropic_selected, device)?)
}

/// sparse_data.py:27-42 `augment` with the `scroll-shift-v2` draws given: `raw` uint8
/// `[n,224,224,16]` (y, x, plane) and `state` uint8 `[n,224,224]` to `x` float32
/// `[n,1,16,128,128]` in `[0, 200/255]` and `state` float32 `[n,1,128,128]` holding 0, 1 or 2,
/// on the inputs' device.
///
/// The order is the reference's: gain and bias, clamp at 0, quarter turns, flip, plane drop
/// (:33-38), `scroll-shift-v2` on the central 128 px (:41, scroll_augment.py:79-124), clamp at
/// 200, division by 255 (:42). The result is a function of its arguments alone: the noise is
/// drawn from LibTorch's global generator after reseeding it with `draws.noise_seed`, which
/// also means every later draw from that generator (the model's dropout) follows this seed.
pub fn augment_with(
    raw: &Tensor,
    state: &Tensor,
    legacy: &Legacy,
    draws: &Draws,
    preset: &Preset,
) -> Result<(Tensor, Tensor)> {
    let size = raw.size();
    ensure!(
        raw.kind() == Kind::Uint8
            && size.len() == 4
            && size[0] > 0
            && size[1..] == [CONTEXT, CONTEXT, PLANES],
        "Expected uint8 CT n,{CONTEXT},{CONTEXT},{PLANES}, got {:?} {size:?}",
        raw.kind()
    );
    ensure!(
        state.kind() == Kind::Uint8
            && state.size() == [size[0], CONTEXT, CONTEXT]
            && state.device() == raw.device(),
        "Expected uint8 state {},{CONTEXT},{CONTEXT} on the CT's device, got {:?} {:?}",
        size[0],
        state.kind(),
        state.size()
    );
    let n = size[0] as usize;
    ensure!(
        legacy.gain.len() == n
            && legacy.bias.len() == n
            && (0..4).contains(&legacy.turns)
            && legacy.drop.is_none_or(|plane| (0..PLANES).contains(&plane)),
        "Legacy parameters do not fit {n} examples of {PLANES} planes: {legacy:?}"
    );
    draws.check(n, preset)?;
    let (x, state) = legacy_step(raw, state, legacy)?;
    let (x, state) = scroll_shift(&x, &state, WINDOW, draws, preset)?;
    Ok((
        x.f_clamp_max(200.)?.f_div_scalar(255.)?.f_contiguous()?,
        state.f_contiguous()?,
    ))
}

/// sparse_data.py:27-42 `augment(raw, state, parameters, augmentation_rng)`, also returning
/// the draws scroll_augment.py:84-156 made from `rng`, so the caller can count which examples
/// received each optional transform. See `augment_with` for shapes and order.
pub fn augment_traced(
    raw: &Tensor,
    state: &Tensor,
    legacy: &Legacy,
    rng: &mut StdRng,
    preset: &Preset,
) -> Result<(Tensor, Tensor, Draws)> {
    let size = raw.size();
    ensure!(!size.is_empty() && size[0] > 0, "Expected a batch of CT");
    let draws = Draws::new(rng, size[0] as usize, preset);
    let (x, state) = augment_with(raw, state, legacy, &draws, preset)?;
    Ok((x, state, draws))
}

/// sparse_data.py:27-42 `augment(raw, state, parameters, augmentation_rng)`: `raw` uint8
/// `[n,224,224,16]` (y, x, plane) and `state` uint8 `[n,224,224]` to `x` float32
/// `[n,1,16,128,128]` in `[0, 200/255]` and `state` float32 `[n,1,128,128]` holding 0, 1 or 2.
/// `legacy` comes from `draw` (one per update, train_softloss.py:296) and `rng` is the
/// augmentation generator (train_softloss.py:367). See `augment_with` for the order.
pub fn augment(
    raw: &Tensor,
    state: &Tensor,
    legacy: &Legacy,
    rng: &mut StdRng,
    preset: &Preset,
) -> Result<(Tensor, Tensor)> {
    let (x, state, _) = augment_traced(raw, state, legacy, rng, preset)?;
    Ok((x, state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    const SEED: u64 = 20261117;
    const C: usize = CONTEXT as usize;
    const W: usize = WINDOW as usize;
    const P: usize = PLANES as usize;
    /// First row and column of the central window in the context: 48.
    const MARGIN: usize = (C - W) / 2;

    fn seeded(seed: u64) -> StdRng {
        StdRng::seed_from_u64(seed)
    }

    /// Any tensor as float32 on the host, row-major.
    fn host(t: &Tensor) -> Vec<f32> {
        let flat = t
            .to_device(Device::Cpu)
            .to_kind(Kind::Float)
            .contiguous()
            .view(-1);
        Vec::<f32>::try_from(flat).unwrap()
    }

    /// A batch on the host: CT bytes `[n,h,w,16]` and state bytes `[n,h,w]`, row-major.
    struct Batch {
        n: usize,
        h: usize,
        w: usize,
        raw: Vec<u8>,
        state: Vec<u8>,
    }
    impl Batch {
        /// CT from `ct(i, y, x, plane)` and state from `state(i, y, x)`.
        fn filled(
            [n, h, w]: [usize; 3],
            mut ct: impl FnMut(usize, usize, usize, usize) -> u8,
            mut state: impl FnMut(usize, usize, usize) -> u8,
        ) -> Self {
            let pixels = || (0..n * h * w).map(|k| (k / (h * w), k / w % h, k % w));
            Self {
                n,
                h,
                w,
                raw: pixels()
                    .flat_map(|(i, y, x)| (0..P).map(move |p| (i, y, x, p)))
                    .map(|(i, y, x, p)| ct(i, y, x, p))
                    .collect(),
                state: pixels().map(|(i, y, x)| state(i, y, x)).collect(),
            }
        }
        /// CT uniform in 0..=255, so some of it lies above the clamp at 200, and state
        /// uniform in 0..=2.
        fn random(rng: &mut StdRng, shape: [usize; 3]) -> Self {
            let raw = (0..shape.iter().product::<usize>() * P)
                .map(|_| rng.gen_range(0..=255))
                .collect::<Vec<u8>>();
            let mut raw = raw.into_iter();
            let mut batch = Self::filled(shape, |_, _, _, _| raw.next().unwrap(), |_, _, _| 0);
            batch.state.fill_with(|| rng.gen_range(0..=2));
            batch
        }
        fn ct(&self, i: usize, y: usize, x: usize, p: usize) -> u8 {
            self.raw[((i * self.h + y) * self.w + x) * P + p]
        }
        fn label(&self, i: usize, y: usize, x: usize) -> u8 {
            self.state[(i * self.h + y) * self.w + x]
        }
        fn tensors(&self, device: Device) -> (Tensor, Tensor) {
            let [n, h, w] = [self.n, self.h, self.w].map(|v| v as i64);
            (
                Tensor::from_slice(&self.raw)
                    .view([n, h, w, PLANES])
                    .to_device(device),
                Tensor::from_slice(&self.state)
                    .view([n, h, w])
                    .to_device(device),
            )
        }
    }

    /// Place of example `i`, plane `p`, window pixel (y, x) in a hosted `[n,1,16,128,128]`.
    fn at(i: usize, p: usize, y: usize, x: usize) -> usize {
        ((i * P + p) * W + y) * W + x
    }

    /// The reference's ranges with every probability at zero.
    fn unselected() -> Preset {
        Preset {
            spatial_probability: 0.,
            depth_probability: 0.,
            surface_curvature_probability: 0.,
            gamma_probability: 0.,
            bias_field_probability: 0.,
            xy_blur_probability: 0.,
            low_resolution_probability: 0.,
            depth_blur_probability: 0.,
            noise_probability: 0.,
            local_contrast_probability: 0.,
            depth_response_probability: 0.,
            anisotropic_blur_probability: 0.,
            ..Preset::scroll_shift_v2()
        }
    }

    /// Draws that change nothing, for tests to switch single transforms on by hand.
    fn still(n: usize) -> Draws {
        Draws::new(&mut seeded(0), n, &Preset::identity())
    }

    /// `augment_with` under neutral legacy parameters, as grey levels of `[n,1,16,128,128]`.
    fn grey(batch: &Batch, draws: &Draws, preset: &Preset) -> Result<Vec<f64>> {
        let (raw, state) = batch.tensors(Device::Cpu);
        let (x, _) = augment_with(&raw, &state, &Legacy::neutral(batch.n), draws, preset)?;
        Ok(host(&x).into_iter().map(|v| f64::from(v) * 255.).collect())
    }

    /// Greatest `|x * 255 - min(wanted, 200)|` in grey levels, where `wanted(i, p, y, x)` is
    /// the value expected at window pixel (y, x) before the clamp at 200.
    fn greatest_difference(x: &Tensor, wanted: impl Fn(usize, usize, usize, usize) -> f32) -> f64 {
        let n = x.size()[0] as usize;
        assert_eq!(x.size(), [n as i64, 1, PLANES, WINDOW, WINDOW]);
        assert_eq!(x.kind(), Kind::Float);
        let got = host(x);
        let mut worst = 0f64;
        for (i, p, y, xx) in
            (0..n * P * W * W).map(|k| (k / (P * W * W), k / (W * W) % P, k / W % W, k % W))
        {
            let want = f64::from(wanted(i, p, y, xx).min(200.));
            worst = worst.max((f64::from(got[at(i, p, y, xx)]) * 255. - want).abs());
        }
        worst
    }

    /// `F.interpolate(mode='bilinear', align_corners=False)` of a 3x3 grid (rows along y) at
    /// window pixel (y, x), built on the host: the source coordinate is
    /// `(j + 0.5) * 3 / 128 - 0.5`, held at 0 from below, and the upper neighbour stops at
    /// the last control point.
    fn spread3(control: &[f64], y: usize, x: usize) -> f64 {
        let axis = |j: usize| {
            let s = ((j as f64 + 0.5) * 3. / W as f64 - 0.5).max(0.);
            let i = s.floor() as usize;
            (i, (i + 1).min(2), s - s.floor())
        };
        let ((y0, y1, fy), (x0, x1, fx)) = (axis(y), axis(x));
        let row = |r: usize| control[r * 3 + x0] * (1. - fx) + control[r * 3 + x1] * fx;
        row(y0) * (1. - fy) + row(y1) * fy
    }

    // Gate 1.
    #[test]
    fn the_identity_preset_returns_the_central_window() -> Result<()> {
        let rng = &mut seeded(SEED);
        let batch = Batch::random(rng, [3, C, C]);
        let (raw, state) = batch.tensors(Device::Cpu);
        // The second preset keeps the reference's amplitudes: probability alone gates them.
        for (name, preset) in [
            ("identity", Preset::identity()),
            ("unselected", unselected()),
        ] {
            let (x, s, draws) = augment_traced(&raw, &state, &Legacy::neutral(3), rng, &preset)?;
            let worst = greatest_difference(&x, |i, p, y, xx| {
                f32::from(batch.ct(i, MARGIN + y, MARGIN + xx, p))
            });
            println!("gate 1, {name}: greatest difference {worst:.3e} grey levels");
            assert!(worst <= 1e-3, "{name}: {worst} grey levels");
            assert_eq!(s.size(), [3, 1, WINDOW, WINDOW]);
            assert_eq!(s.kind(), Kind::Float);
            let wanted: Vec<f32> = (0..3 * W * W)
                .map(|k| f32::from(batch.label(k / (W * W), MARGIN + k / W % W, MARGIN + k % W)))
                .collect();
            assert!(
                host(&s) == wanted,
                "{name}: state is not the central window"
            );
            if name == "identity" {
                assert!(draws.scales.iter().all(|s| *s == [1., 1.]));
                assert!(draws.gamma.iter().all(|&g| g == 1.));
                assert!(draws.displacement.iter().all(|&d| d == 0.));
            }
        }
        Ok(())
    }

    /// One quarter turn built pixel by pixel: the top right corner goes to the top left, so
    /// `out[y][x] = in[x][w - 1 - y]` and the image becomes `w` rows of `h` columns.
    fn quarter(image: &[f32], h: usize, w: usize) -> Vec<f32> {
        let mut out = vec![0.; h * w];
        for (y, x) in (0..h * w).map(|k| (k / h, k % h)) {
            out[y * h + x] = image[x * w + (w - 1 - y)];
        }
        out
    }

    /// sparse_data.py:33-38 built pixel by pixel on the host: CT planes `[n][16]` and states
    /// `[n]` as row-major images of `h` rows by `w` columns after the turns.
    struct Direct {
        ct: Vec<Vec<Vec<f32>>>,
        state: Vec<Vec<f32>>,
        h: usize,
        w: usize,
    }
    fn direct(batch: &Batch, legacy: &Legacy) -> Direct {
        let turned = |mut image: Vec<f32>| {
            let (mut h, mut w) = (batch.h, batch.w);
            for _ in 0..legacy.turns {
                image = quarter(&image, h, w);
                (h, w) = (w, h);
            }
            if legacy.flip {
                image = (0..h * w)
                    .map(|k| image[k / w * w + (w - 1 - k % w)])
                    .collect();
            }
            (image, h, w)
        };
        let area = batch.h * batch.w;
        let (mut ct, mut state, mut shape) = (Vec::new(), Vec::new(), (0, 0));
        for i in 0..batch.n {
            let (gain, bias) = (legacy.gain[i] as f32, legacy.bias[i] as f32);
            let mut planes: Vec<Vec<f32>> = (0..P)
                .map(|p| {
                    let image = (0..area)
                        .map(|k| f32::from(batch.ct(i, k / batch.w, k % batch.w, p)))
                        .map(|v| (v * gain + bias).max(0.))
                        .collect();
                    turned(image).0
                })
                .collect();
            if let Some(dropped) = legacy.drop {
                planes[dropped as usize] = (0..area)
                    .map(|k| planes.iter().map(|plane| f64::from(plane[k])).sum::<f64>())
                    .map(|sum| (sum / P as f64) as f32)
                    .collect();
            }
            ct.push(planes);
            let (image, h, w) = turned(
                (0..area)
                    .map(|k| f32::from(batch.label(i, k / batch.w, k % batch.w)))
                    .collect(),
            );
            state.push(image);
            shape = (h, w);
        }
        Direct {
            ct,
            state,
            h: shape.0,
            w: shape.1,
        }
    }

    // Gate 2, each step alone on a small input that is not square.
    #[test]
    fn each_legacy_step_equals_a_direct_construction() -> Result<()> {
        let batch = Batch::random(&mut seeded(SEED), [3, 5, 7]);
        let (raw, state) = batch.tensors(Device::Cpu);
        let neutral = Legacy::neutral(3);
        let scaled = Legacy {
            gain: vec![0.8, 1.2, 1.07],
            bias: vec![-15., 15., -3.5],
            ..neutral.clone()
        };
        let turn = |turns| Legacy {
            turns,
            ..neutral.clone()
        };
        let cases = [
            neutral.clone(),
            scaled.clone(),
            turn(1),
            turn(2),
            turn(3),
            Legacy {
                flip: true,
                ..neutral.clone()
            },
            Legacy {
                drop: Some(5),
                ..neutral.clone()
            },
            // The reference's order: the flip follows the turn, the drop follows both.
            Legacy {
                flip: true,
                ..turn(1)
            },
            Legacy {
                turns: 3,
                flip: true,
                drop: Some(11),
                ..scaled.clone()
            },
        ];
        for legacy in &cases {
            let (x, s) = legacy_step(&raw, &state, legacy)?;
            let want = direct(&batch, legacy);
            let [h, w] = [want.h, want.w].map(|v| v as i64);
            assert_eq!(x.size(), [3, 1, PLANES, h, w], "{legacy:?}");
            assert_eq!(s.size(), [3, 1, h, w], "{legacy:?}");
            let (x, s) = (host(&x), host(&s));
            let area = want.h * want.w;
            for i in 0..3 {
                assert!(s[i * area..(i + 1) * area] == want.state[i], "{legacy:?}");
                for p in 0..P {
                    let got = &x[(i * P + p) * area..(i * P + p + 1) * area];
                    if legacy.drop == Some(p as i64) {
                        // The mean of 16 planes: the order of the float32 sum is LibTorch's.
                        let worst = got
                            .iter()
                            .zip(&want.ct[i][p])
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max);
                        assert!(worst <= 1e-4, "{legacy:?}: dropped plane off by {worst}");
                    } else {
                        assert!(got == want.ct[i][p], "{legacy:?}: example {i} plane {p}");
                    }
                }
            }
        }
        // The clamp at 0 is met: gain 0.8 and bias -15 send bytes under 19 below zero.
        let clamped = direct(&batch, &scaled).ct[0]
            .iter()
            .flatten()
            .filter(|&&v| v == 0.)
            .count();
        assert!(clamped > 10, "only {clamped} values met the clamp at 0");

        // Which way one turn goes, on a hand-written 2 by 3 image: [[1,2,3],[4,5,6]] becomes
        // [[3,6],[2,5],[1,4]], the top right corner now top left: anticlockwise.
        let tiny = Batch::filled(
            [1, 2, 3],
            |_, y, x, _| (y * 3 + x + 1) as u8,
            |_, y, x| (y * 3 + x + 1) as u8,
        );
        let (raw, state) = tiny.tensors(Device::Cpu);
        let (x, s) = legacy_step(
            &raw,
            &state,
            &Legacy {
                turns: 1,
                ..Legacy::neutral(1)
            },
        )?;
        assert_eq!(s.size(), [1, 1, 3, 2]);
        assert_eq!(host(&s), [3., 6., 2., 5., 1., 4.]);
        assert_eq!(host(&x.select(2, 7)), [3., 6., 2., 5., 1., 4.]);
        Ok(())
    }

    // Gate 2, through the whole function: the steps reach the output in the reference's order.
    #[test]
    fn the_legacy_steps_reach_the_output_in_order() -> Result<()> {
        let rng = &mut seeded(SEED + 1);
        let batch = Batch::random(rng, [2, C, C]);
        let (raw, state) = batch.tensors(Device::Cpu);
        for turns in 0..4 {
            let legacy = Legacy {
                gain: vec![0.8, 1.2],
                bias: vec![-15., 15.],
                turns,
                flip: turns % 2 == 0,
                drop: Some(3 + turns),
            };
            let want = direct(&batch, &legacy);
            let (x, s) = augment(&raw, &state, &legacy, rng, &Preset::identity())?;
            let worst = greatest_difference(&x, |i, p, y, xx| {
                want.ct[i][p][(MARGIN + y) * C + MARGIN + xx]
            });
            println!("gate 2, {turns} turns: greatest difference {worst:.3e} grey levels");
            assert!(worst <= 1e-3, "{turns} turns: {worst} grey levels");
            let wanted: Vec<f32> = (0..2 * W * W)
                .map(|k| want.state[k / (W * W)][(MARGIN + k / W % W) * C + MARGIN + k % W])
                .collect();
            assert!(host(&s) == wanted, "{turns} turns: state");
        }
        Ok(())
    }

    /// Centre of mass (y, x) of `weight` over the window pixels of `rows` by `columns`.
    fn centre(
        rows: std::ops::Range<usize>,
        columns: std::ops::Range<usize>,
        weight: impl Fn(usize, usize) -> f64,
    ) -> [f64; 2] {
        let (mut mass, mut my, mut mx) = (0., 0., 0.);
        for y in rows {
            for x in columns.clone() {
                let m = weight(y, x);
                mass += m;
                my += m * y as f64;
                mx += m * x as f64;
            }
        }
        assert!(mass > 0., "nothing to weigh");
        [my / mass, mx / mass]
    }

    // Gate 3.
    #[test]
    fn labels_move_with_the_ct() -> Result<()> {
        let n = 8;
        // Four 10 px blocks per example, centred 24 px from the context's centre on each
        // axis: 200 on 0 in every plane of the CT, ink on background in the state.
        let inside = |v: usize| (83..93).contains(&v) || (131..141).contains(&v);
        let batch = Batch::filled(
            [n, C, C],
            |_, y, x, _| if inside(y) && inside(x) { 200 } else { 0 },
            |_, y, x| if inside(y) && inside(x) { 2 } else { 1 },
        );
        let preset = Preset {
            spatial_probability: 1.,
            ..unselected()
        };
        let (raw, state) = batch.tensors(Device::Cpu);
        let rng = &mut seeded(SEED);
        let (x, s, draws) = augment_traced(&raw, &state, &Legacy::neutral(n), rng, &preset)?;
        assert!(draws.spatial.iter().all(|&on| on));
        let (x, s) = (host(&x), host(&s));
        let (mut worst, mut moved, mut furthest) = (0f64, 0, 0f64);
        for (i, qy, qx) in (0..n * 4).map(|k| (k / 4, k / 2 % 2, k % 2)) {
            // Each block stays in its quarter of the window: the warp moves it under 11 px.
            let (rows, columns) = (qy * W / 2..(qy + 1) * W / 2, qx * W / 2..(qx + 1) * W / 2);
            let ct = centre(rows.clone(), columns.clone(), |y, xx| {
                f64::from(x[at(i, 0, y, xx)])
            });
            let label = centre(rows, columns, |y, xx| {
                f64::from(u8::from(s[(i * W + y) * W + xx] == 2.))
            });
            worst = worst.max((ct[0] - label[0]).hypot(ct[1] - label[1]));
            // Unwarped, the block's centre is at 39.5 or 87.5 in the window.
            let home = [39.5 + 48. * qy as f64, 39.5 + 48. * qx as f64];
            let shift = (label[0] - home[0]).hypot(label[1] - home[1]);
            furthest = furthest.max(shift);
            moved += usize::from(shift > 1.);
        }
        println!(
            "gate 3: greatest distance between CT and label centres {worst:.3} px over {} \
             blocks; {moved} moved more than 1 px from home, the furthest {furthest:.2} px",
            n * 4
        );
        assert!(worst <= 1., "label and CT centres {worst} px apart");
        // The comparison has teeth: most blocks left their unwarped place by more than 1 px.
        assert!(moved >= n * 2, "only {moved} blocks moved");
        assert!(s.iter().all(|&v| v == 1. || v == 2.));
        Ok(())
    }

    /// Least and greatest value seen of one kind of draw.
    #[derive(Clone, Copy)]
    struct Span {
        low: f64,
        high: f64,
    }
    impl Span {
        const EMPTY: Self = Self {
            low: f64::INFINITY,
            high: f64::NEG_INFINITY,
        };
        fn add(&mut self, values: &[f64]) {
            for &v in values {
                self.low = self.low.min(v);
                self.high = self.high.max(v);
            }
        }
        /// Inside the reference's range (to the rounding of `low + (high - low) * u`), and
        /// reaching within 2% of both of its ends, so a narrower range would also fail.
        fn check(&self, name: &str, low: f64, high: f64) {
            let reach = 0.02 * (high - low);
            assert!(
                self.low >= low - 1e-12 && self.high <= high + 1e-12,
                "{name}: {} .. {} leaves {low} .. {high}",
                self.low,
                self.high
            );
            assert!(
                self.low <= low + reach && self.high >= high - reach,
                "{name}: {} .. {} does not span {low} .. {high}",
                self.low,
                self.high
            );
        }
    }

    /// Asserts a share of `total` within three standard errors of probability `p`.
    fn within_three_errors(name: &str, count: usize, total: usize, p: f64) {
        let share = count as f64 / total as f64;
        let error = (p * (1. - p) / total as f64).sqrt();
        println!(
            "gate 4, {name}: {count} of {total} = {share:.4}, expected {p} +/- {:.4}",
            3. * error
        );
        assert!(
            (share - p).abs() <= 3. * error,
            "{name}: {share} against {p}"
        );
    }

    // Gate 4. Probabilities and ranges below are written out from scroll_augment.py:12-28 and
    // sparse_data.py:46-50, not read from the preset under test.
    #[test]
    fn a_thousand_draws_stay_in_range_and_select_at_the_reference_rates() -> Result<()> {
        const CALLS: usize = 1000;
        const N: usize = 2;
        let rng = &mut seeded(SEED);
        let batch = Batch::random(rng, [N, C, C]);
        let (raw, state) = batch.tensors(Device::Cpu);
        let preset = Preset::scroll_shift_v2();
        let mut spans = std::collections::BTreeMap::<&str, Span>::new();
        let mut see = |name: &'static str, values: &[f64]| {
            spans.entry(name).or_insert(Span::EMPTY).add(values)
        };
        let mut selected = [0usize; 12];
        let (mut flips, mut drops, mut turns) = (0, 0, [0usize; 4]);
        let (mut field_squares, mut field_count) = (0., 0);
        let (mut greatest, mut least) = (f32::MIN, f32::MAX);
        for _ in 0..CALLS {
            let (offsets, legacy) = draw(rng, N);
            let (x, s, d) = augment_traced(&raw, &state, &legacy, rng, &preset)?;
            assert_eq!(x.size(), [N as i64, 1, PLANES, WINDOW, WINDOW]);
            assert!(
                bool::try_from(x.f_isfinite()?.f_all()?)?,
                "output not finite"
            );
            least = least.min(f32::try_from(x.f_min()?)?);
            greatest = greatest.max(f32::try_from(x.f_max()?)?);
            let known = s
                .f_eq(0.)?
                .f_logical_or(&s.f_eq(1.)?)?
                .f_logical_or(&s.f_eq(2.)?)?;
            assert!(bool::try_from(known.f_all()?)?, "state holds another value");

            let axes: Vec<f64> = offsets.iter().flatten().map(|&v| v as f64).collect();
            assert!(axes.iter().all(|v| v.fract() == 0.));
            see("offset", &axes);
            see("gain", &legacy.gain);
            see("bias", &legacy.bias);
            turns[legacy.turns as usize] += 1;
            flips += usize::from(legacy.flip);
            drops += usize::from(legacy.drop.is_some());
            see(
                "dropped plane",
                &legacy
                    .drop
                    .map(|p| p as f64)
                    .into_iter()
                    .collect::<Vec<_>>(),
            );

            see("rotation", &d.angle_degrees);
            see("scale", d.scales.as_flattened());
            see("shear", &d.shear);
            see("displacement", &d.displacement);
            let column = |k: usize| {
                d.depth_parameters
                    .iter()
                    .map(|row| row[k])
                    .collect::<Vec<_>>()
            };
            see("depth shift", &column(0));
            see("depth tilt x", &column(1));
            see("depth tilt y", &column(2));
            see("depth scale", &column(3));
            see("curvature", &d.curvature_field);
            see("gamma", &d.gamma);
            see("blur sigma", &[d.blur_sigma]);
            see("low resolution", &[d.low_resolution_scale]);
            see("depth blur mix", &[d.depth_blur_mix]);
            assert!(d.noise_seed >= 0);
            see("noise sigma", &d.noise_amplitude);
            see("local gain", &d.local_gain);
            see("depth gain", &d.depth_gain_knots);
            see("depth bias", &d.depth_bias_knots);
            see("major sigma", &[d.anisotropic_major]);
            see("minor sigma", &[d.anisotropic_minor]);
            see("orientation", &[d.anisotropic_angle_degrees]);
            see("anisotropic mix", &d.anisotropic_mix);
            field_squares += d.bias_field.iter().map(|v| v * v).sum::<f64>();
            field_count += d.bias_field.len();
            assert!(d.bias_field.iter().all(|v| v.abs() < 8. * 0.05));
            for (count, flags) in selected.iter_mut().zip([
                &d.spatial,
                &d.depth,
                &d.curvature,
                &d.gamma_selected,
                &d.bias_field_selected,
                &d.blur_selected,
                &d.low_resolution_selected,
                &d.depth_blur_selected,
                &d.noise_selected,
                &d.local_contrast_selected,
                &d.depth_response_selected,
                &d.anisotropic_selected,
            ]) {
                assert_eq!(flags.len(), N);
                *count += flags.iter().filter(|&&on| on).count();
            }
        }
        println!("gate 4: output in {least} ..= {greatest} over {CALLS} calls of {N} examples");
        assert!(least >= 0. && greatest <= 200f32 / 255f32);

        for (name, low, high) in [
            ("offset", 0., 128.),
            ("gain", 0.8, 1.2),
            ("bias", -15., 15.),
            ("dropped plane", 0., 15.),
            ("rotation", -8., 8.),
            ("scale", 0.9, 1.1),
            ("shear", -0.05, 0.05),
            ("displacement", -0.8, 0.8),
            ("depth shift", -1., 1.),
            ("depth tilt x", -0.4, 0.4),
            ("depth tilt y", -0.4, 0.4),
            ("depth scale", -0.1, 0.1),
            ("curvature", -0.6, 0.6),
            ("gamma", 0.85, 1.18),
            ("blur sigma", 0.4, 0.9),
            ("low resolution", 0.8, 1.),
            ("depth blur mix", 0.1, 0.3),
            ("noise sigma", 0., 3.),
            ("local gain", 0.8, 1.2),
            ("depth gain", -0.06, 0.06),
            ("depth bias", -3., 3.),
            ("major sigma", 0.6, 1.1),
            ("minor sigma", 0.3, 0.6),
            ("orientation", 0., 180.),
            ("anisotropic mix", 0.25, 0.65),
        ] {
            spans[name].check(name, low, high);
        }
        assert_eq!((spans["offset"].low, spans["offset"].high), (0., 128.));
        assert_eq!(
            (spans["dropped plane"].low, spans["dropped plane"].high),
            (0., 15.)
        );
        let field_sigma = (field_squares / field_count as f64).sqrt();
        println!("gate 4, bias field: sigma {field_sigma:.5} over {field_count} draws");
        assert!((field_sigma - 0.05).abs() <= 0.03 * 0.05);

        let names = [
            ("in-plane warp", 0.5),
            ("depth warp", 0.5),
            ("surface curvature", 0.35),
            ("gamma", 0.35),
            ("bias field", 0.3),
            ("in-plane blur", 0.25),
            ("low resolution", 0.2),
            ("depth smoothing", 0.2),
            ("noise", 0.35),
            ("local contrast", 0.35),
            ("depth response", 0.25),
            ("anisotropic blur", 0.25),
        ];
        for ((name, p), count) in names.into_iter().zip(selected) {
            within_three_errors(name, count, CALLS * N, p);
        }
        within_three_errors("flip", flips, CALLS, 0.5);
        within_three_errors("plane drop", drops, CALLS, 0.2);
        for (k, count) in turns.into_iter().enumerate() {
            within_three_errors(&format!("{k} quarter turns"), count, CALLS, 0.25);
        }
        Ok(())
    }

    // Gate 4, the fade: no depth displacement at planes 0 and 15.
    #[test]
    fn the_depth_warp_leaves_the_end_planes_in_place() -> Result<()> {
        let n = 4;
        let batch = Batch::filled([n, C, C], |_, _, _, p| p as u8, |_, _, _| 1);
        let preset = Preset {
            depth_probability: 1.,
            surface_curvature_probability: 1.,
            ..unselected()
        };
        let (raw, state) = batch.tensors(Device::Cpu);
        let rng = &mut seeded(SEED);
        let (x, _, draws) = augment_traced(&raw, &state, &Legacy::neutral(n), rng, &preset)?;
        assert!(draws.depth.iter().chain(&draws.curvature).all(|&on| on));
        let x = host(&x);
        // Greatest |x * 255 - plane| over one plane of one example.
        let shift = |i: usize, p: usize| {
            x[at(i, p, 0, 0)..at(i, p, 0, 0) + W * W]
                .iter()
                .map(|&v| (f64::from(v) * 255. - p as f64).abs())
                .fold(0., f64::max)
        };
        let (mut ends, mut middle) = (0f64, 0f64);
        for i in 0..n {
            ends = ends.max(shift(i, 0)).max(shift(i, P - 1));
            middle = (1..P - 1).map(|p| shift(i, p)).fold(middle, f64::max);
        }
        println!(
            "gate 4, fade: planes 0 and 15 displaced by at most {ends:.2e} planes, the planes \
             between by up to {middle:.3}"
        );
        // Float32 only: 15 / 255 * 255 is 5.6e-8 above 15.
        assert!(ends <= 1e-6, "end planes displaced by {ends}");
        assert!(middle > 0.2, "the depth warp was not on: {middle}");
        Ok(())
    }

    // Gate 5.
    #[test]
    fn the_same_seed_repeats_and_another_seed_differs() -> Result<()> {
        let batch = Batch::random(&mut seeded(SEED), [2, C, C]);
        let (raw, state) = batch.tensors(Device::Cpu);
        let run = |seed: u64| -> Result<(Vec<f32>, Vec<f32>)> {
            let rng = &mut seeded(seed);
            let (_, legacy) = draw(rng, 2);
            let (x, s) = augment(&raw, &state, &legacy, rng, &Preset::scroll_shift_v2())?;
            Ok((host(&x), host(&s)))
        };
        let first = run(7)?;
        // Another user of LibTorch's global generator between two calls changes nothing.
        let _ = Tensor::randn([5], (Kind::Float, Device::Cpu));
        let again = run(7)?;
        assert!(first == again, "the same seed gave another output");
        let other = run(8)?;
        let differing = first.0.iter().zip(&other.0).filter(|(a, b)| a != b).count();
        println!(
            "gate 5: seeds 7 and 8 differ in {differing} of {} values",
            first.0.len()
        );
        assert!(differing > first.0.len() / 2);

        // The draws are made whether or not anything is selected: the generator is left in
        // the same place by the reference's probabilities and by none.
        let (mut a, mut b) = (seeded(9), seeded(9));
        let _ = Draws::new(&mut a, 3, &Preset::scroll_shift_v2());
        let _ = Draws::new(&mut b, 3, &unselected());
        assert_eq!(unit(&mut a), unit(&mut b));
        Ok(())
    }

    /// The Apple GPU, or CUDA where the crate runs on a rented machine.
    fn gpu() -> Option<Device> {
        if tch::utils::has_mps() {
            Some(Device::Mps)
        } else if tch::Cuda::is_available() {
            Some(Device::Cuda(0))
        } else {
            None
        }
    }

    // Gate 6.
    #[test]
    #[ignore = "needs the Apple GPU (or CUDA): run with --ignored"]
    fn the_identity_preset_agrees_between_cpu_and_gpu() -> Result<()> {
        let device = gpu().expect("LibTorch sees neither an Apple GPU (MPS) nor CUDA here");
        let rng = &mut seeded(SEED);
        let batch = Batch::random(rng, [2, C, C]);
        let legacy = Legacy::neutral(2);
        let run = |device: Device, draws: &Draws, preset: &Preset| -> Result<_> {
            let (raw, state) = batch.tensors(device);
            let (x, s) = augment_with(&raw, &state, &legacy, draws, preset)?;
            assert_eq!((x.device(), s.device()), (device, device));
            Ok((host(&x), host(&s)))
        };
        let apart = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(a, b)| f64::from((a - b).abs()) * 255.)
                .fold(0., f64::max)
        };
        let identity = Preset::identity();
        let draws = Draws::new(rng, 2, &identity);
        let (cpu, other) = (
            run(Device::Cpu, &draws, &identity)?,
            run(device, &draws, &identity)?,
        );
        let worst = apart(&cpu.0, &other.0);
        println!("gate 6: identity on {device:?} against the CPU: {worst:.3e} grey levels");
        assert!(
            worst <= 1e-3,
            "{device:?} and CPU {worst} grey levels apart"
        );
        assert!(
            cpu.1 == other.1,
            "state differs between {device:?} and the CPU"
        );

        // Every transform selected, the noise aside (each device has its own generator):
        // the whole module runs on the GPU. Reported, not gated: how far the devices part.
        let every = Preset {
            spatial_probability: 1.,
            depth_probability: 1.,
            surface_curvature_probability: 1.,
            gamma_probability: 1.,
            bias_field_probability: 1.,
            xy_blur_probability: 1.,
            low_resolution_probability: 1.,
            depth_blur_probability: 1.,
            local_contrast_probability: 1.,
            depth_response_probability: 1.,
            anisotropic_blur_probability: 1.,
            ..unselected()
        };
        let draws = Draws::new(rng, 2, &every);
        let (cpu, other) = (
            run(Device::Cpu, &draws, &every)?,
            run(device, &draws, &every)?,
        );
        let moved = cpu.1.iter().zip(&other.1).filter(|(a, b)| a != b).count();
        println!(
            "gate 6: every transform but noise on {device:?} against the CPU: {:.3e} grey \
             levels, {moved} of {} state pixels differ",
            apart(&cpu.0, &other.0),
            cpu.1.len()
        );
        // With the noise too, on the GPU: finite, in range, and the same again from the same
        // draws (the seed of the noise is one of them).
        let noisy = Preset {
            noise_probability: 1.,
            ..every
        };
        let draws = Draws::new(rng, 2, &noisy);
        let (x, s) = run(device, &draws, &noisy)?;
        assert!(
            x.iter()
                .all(|v| v.is_finite() && (0. ..=200. / 255.).contains(v))
        );
        assert!(s.iter().all(|&v| v == 0. || v == 1. || v == 2.));
        let again = run(device, &draws, &noisy)?;
        assert!(
            (x, s) == again,
            "{device:?} gave another output from the same draws"
        );
        Ok(())
    }

    /// scroll_augment.py:61-62 and 71-75 as written: the bare context through one call of
    /// LibTorch's sampler over (x, y, z), and the label through the same (x, y) grid.
    fn sample_as_the_reference(
        raw: &Tensor,
        label: &Tensor,
        s: &Sources,
    ) -> Result<(Tensor, Tensor)> {
        let size = raw.size();
        let (depth, h, w) = (size[2], size[3], size[4]);
        let grid_x = (&s.x + (w - 1) as f64 / 2. + 0.5) * 2. / w as f64 - 1.;
        let grid_y = (&s.y + (h - 1) as f64 / 2. + 0.5) * 2. / h as f64 - 1.;
        let grid_xy = Tensor::f_stack(&[grid_x, grid_y], -1)?;
        let grid_z = ((&s.plane + 0.5) * 2. / depth as f64 - 1.).f_unsqueeze(-1)?;
        let across = grid_xy
            .f_unsqueeze(1)?
            .f_expand([-1, depth, -1, -1, -1], false)?;
        let grid = Tensor::f_cat(&[across, grid_z], -1)?;
        Ok((
            raw.f_grid_sampler(&grid, BILINEAR, BORDER, false)?,
            label.f_grid_sampler(&grid_xy, NEAREST, BORDER, false)?,
        ))
    }

    // The departure in the warp, measured: this crate's sampler (widened context, planes
    // then depth) against the reference's own call on the bare 224 px context.
    #[test]
    fn the_sampler_equals_the_reference_call_to_rounding() -> Result<()> {
        let rng = &mut seeded(SEED + 2);
        let batch = Batch::random(rng, [4, C, C]);
        let (raw, state) = batch.tensors(Device::Cpu);
        let (x, s) = legacy_step(&raw, &state, &Legacy::neutral(4))?;
        // Three examples under the whole warp of the reference's ranges, the last unwarped.
        let preset = Preset {
            spatial_probability: 1.,
            depth_probability: 1.,
            surface_curvature_probability: 1.,
            ..unselected()
        };
        let mut draws = Draws::new(rng, 4, &preset);
        (draws.spatial[3], draws.depth[3], draws.curvature[3]) = (false, false, false);
        let from = sources(&geometry(&draws, WINDOW, Device::Cpu)?, PLANES, WINDOW)?;
        let ours = sample(&x, &s, &from)?;
        let theirs = sample_as_the_reference(&x, &s, &from)?;
        assert_eq!(ours.0.size(), [4, 1, PLANES, WINDOW, WINDOW]);
        assert_eq!(ours.0.size(), theirs.0.size());
        assert_eq!(ours.1.size(), theirs.1.size());
        // Greatest difference in grey levels over `count` examples from `first`.
        let apart = |a: &Tensor, b: &Tensor, first: i64, count: i64| -> Result<f64> {
            let (a, b) = (a.f_reshape([4, -1])?, b.f_reshape([4, -1])?);
            let gap = (a.f_narrow(0, first, count)? - b.f_narrow(0, first, count)?).f_abs()?;
            Ok(f64::try_from(gap.f_max()?)?)
        };
        let window = x
            .f_narrow(3, MARGIN as i64, WINDOW)?
            .f_narrow(4, MARGIN as i64, WINDOW)?;
        let warped = apart(&ours.0, &theirs.0, 0, 3)?;
        let moved = apart(&ours.0, &window, 0, 3)?;
        let unwarped_theirs = apart(&theirs.0, &window, 3, 1)?;
        let unwarped_ours = apart(&ours.0, &window, 3, 1)?;
        let flips = f64::try_from(ours.1.f_ne_tensor(&theirs.1)?.f_sum(Kind::Float)?)?;
        println!(
            "sampler: on white noise the warped examples differ from the reference's call by \
             at most {warped:.3e} grey levels (the warp itself moves them by up to \
             {moved:.0}) and {flips} of {} state pixels; unwarped, the reference's call is \
             {unwarped_theirs:.3e} from its input and this sampler {unwarped_ours:.3e}",
            4 * W * W
        );
        assert!(moved > 100., "the warp was not on");
        // A float32 pixel coordinate near 200 moves in steps of 1.5e-5; a few such steps on
        // each axis, times up to 255 grey levels a pixel in white noise.
        assert!(warped <= 0.02, "{warped} grey levels");
        // A nearest pixel can change only where a coordinate sits within that rounding of
        // the midpoint between two pixels.
        assert!(flips <= 4., "{flips} state pixels");
        assert_eq!(unwarped_ours, 0.);
        assert!(unwarped_theirs > 1e-3);
        Ok(())
    }

    // The matrix of scroll_augment.py:88-90 and the displacement channels of :59, on a block.
    #[test]
    fn the_in_plane_warp_follows_the_reference_matrix() -> Result<()> {
        // One 10 px block centred 30 px right of and 20 px above the context's centre.
        let block = |y: usize, x: usize| (87..97).contains(&y) && (137..147).contains(&x);
        let batch = Batch::filled(
            [3, C, C],
            |_, y, x, _| if block(y, x) { 200 } else { 0 },
            |_, y, x| if block(y, x) { 2 } else { 1 },
        );
        // Example 0: rotation, both scales and shear at the reference's bounds, and 3 px of
        // x and -2 px of y displacement. Example 1: a rotation alone, the other way.
        // Example 2: example 0's draws, not selected.
        let mut draws = still(3);
        draws.spatial = vec![true, true, false];
        draws.angle_degrees = vec![8., -5., 8.];
        draws.scales = vec![[1.1, 0.9], [1., 1.], [1.1, 0.9]];
        draws.shear = vec![0.05, 0., 0.05];
        let pushed = [[3.; 9], [-2.; 9]].concat();
        draws.displacement = [pushed.clone(), vec![0.; 18], pushed].concat();
        let (raw, state) = batch.tensors(Device::Cpu);
        let (x, s) = augment_with(&raw, &state, &Legacy::neutral(3), &draws, &unselected())?;
        let (x, s) = (host(&x), host(&s));
        // An output pixel o (from the window's centre) reads the context at theta o + d, so
        // the block at p = (30, -20) shows at o = inverse(theta) (p - d).
        let shown = |degrees: f64, [sx, sy]: [f64; 2], shear: f64, [dx, dy]: [f64; 2]| {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let [[a, b], [c, d]] = [[cos * sx, -sin * sy + shear], [sin * sx, cos * sy]];
            let (px, py, det) = (30. - dx, -20. - dy, a * d - b * c);
            [
                63.5 + (-c * px + a * py) / det,
                63.5 + (d * px - b * py) / det,
            ]
        };
        let wanted = [
            shown(8., [1.1, 0.9], 0.05, [3., -2.]),
            shown(-5., [1., 1.], 0., [0., 0.]),
            [43.5, 93.5],
        ];
        for (i, want) in wanted.into_iter().enumerate() {
            let ct = centre(0..W, 0..W, |y, xx| f64::from(x[at(i, 0, y, xx)]));
            let label = centre(0..W, 0..W, |y, xx| {
                f64::from(u8::from(s[(i * W + y) * W + xx] == 2.))
            });
            println!("warp, example {i}: wanted {want:.3?}, CT {ct:.3?}, label {label:.3?}");
            for got in [ct, label] {
                let off = (got[0] - want[0]).hypot(got[1] - want[1]);
                assert!(off <= 0.25, "example {i}: {got:?} against {want:?}");
            }
        }
        // The first two blocks did move, by more than the tolerance.
        assert!((wanted[0][1] - 93.5).abs() > 5. && (wanted[1][0] - 43.5).abs() > 2.);
        Ok(())
    }

    // scroll_augment.py:63-70 on a stack whose value is ten times its plane.
    #[test]
    fn the_depth_warp_follows_the_reference_formula() -> Result<()> {
        let batch = Batch::filled([2, C, C], |_, _, _, p| 10 * p as u8, |_, _, _| 1);
        // Example 0: shift, both tilts, scale and a flat curvature. Example 1: its depth
        // draws are not selected; its curvature is a ramp of control points.
        let mut draws = still(2);
        draws.depth = vec![true, false];
        draws.depth_parameters = vec![[0.7, 0.4, -0.3, 0.1], [1., 0.4, 0.4, 0.1]];
        draws.curvature = vec![true, true];
        let ramp: Vec<f64> = (0..9).map(|k| 0.15 * k as f64 - 0.6).collect();
        draws.curvature_field = [vec![0.5; 9], ramp].concat();
        let got = grey(&batch, &draws, &unselected())?;
        let mut worst = 0f64;
        for (i, p, y, x) in
            (0..2 * P * W * W).map(|k| (k / (P * W * W), k / (W * W) % P, k / W % W, k % W))
        {
            let [shift, tilt_x, tilt_y, stretch] = if draws.depth[i] {
                draws.depth_parameters[i]
            } else {
                [0.; 4]
            };
            let offset = shift
                + tilt_x * (x as f64 - 63.5) / 64.
                + tilt_y * (y as f64 - 63.5) / 64.
                + spread3(&draws.curvature_field[i * 9..(i + 1) * 9], y, x);
            let fade = (std::f64::consts::PI * p as f64 / 15.).sin();
            let plane = p as f64 + fade * (offset + stretch * (p as f64 - 7.5));
            worst = worst.max((got[at(i, p, y, x)] - 10. * plane.clamp(0., 15.)).abs());
        }
        println!("depth warp: greatest difference {worst:.3e} grey levels (10 a plane)");
        assert!(worst <= 1e-2, "{worst} grey levels");
        Ok(())
    }

    /// scroll_augment.py:141-145 for one example on the host: the knots spread linearly over
    /// the 16 planes (source coordinate `(p + 0.5) * knots / 16 - 0.5`, held at 0 from below,
    /// the upper neighbour stopping at the last knot), made zero-mean, and scaled down if
    /// they pass `bound`.
    fn curve16(knots: &[f64], bound: f64) -> Vec<f64> {
        let spread: Vec<f64> = (0..P)
            .map(|p| {
                let s = ((p as f64 + 0.5) * knots.len() as f64 / P as f64 - 0.5).max(0.);
                let (i, f) = (s.floor() as usize, s - s.floor());
                knots[i] * (1. - f) + knots[(i + 1).min(knots.len() - 1)] * f
            })
            .collect();
        let mean = spread.iter().sum::<f64>() / P as f64;
        let peak = spread.iter().map(|v| (v - mean).abs()).fold(0., f64::max);
        spread
            .iter()
            .map(|v| (v - mean) / (peak / bound).max(1.))
            .collect()
    }

    // scroll_augment.py:102-105, :112-117 and :141-147 on flat and ramped stacks.
    #[test]
    fn the_intensity_steps_equal_hand_worked_values() -> Result<()> {
        let preset = unselected();
        let flat = Batch::filled([6, C, C], |_, _, _, _| 100, |_, _, _| 1);
        let field: Vec<f64> = (0..9).map(|k| 0.02 * k as f64 - 0.08).collect();
        let (gain_knots, bias_knots) = ([0.06, 0.06, 0.06, -0.06], [1., -0.5, 0.5, -1.]);
        let mut draws = still(6);
        // Example 0: gamma. Example 1: bias field. Example 2: depth response. Example 3: the
        // blurs, the low-resolution round trip and the local contrast, which leave a flat
        // stack as it is. Example 4: every amplitude drawn, nothing selected. Example 5:
        // gamma, bias field, depth smoothing and depth response together: the expected value
        // holds only for gamma, then field, then response, with the smoothing before the
        // response (any other order of those moves some value by 0.05 grey levels or more).
        draws.gamma = vec![1.18; 6];
        draws.gamma_selected[0] = true;
        draws.bias_field = field.repeat(6);
        draws.bias_field_selected[1] = true;
        draws.depth_gain_knots = gain_knots.repeat(6);
        draws.depth_bias_knots = bias_knots.repeat(6);
        draws.depth_response_selected[2] = true;
        draws.low_resolution_scale = 0.8;
        draws.local_gain = vec![1.2; 54];
        draws.anisotropic_mix = vec![0.65; 6];
        draws.noise_amplitude = vec![3.; 6];
        draws.blur_selected[3] = true;
        draws.low_resolution_selected[3] = true;
        draws.local_contrast_selected[3] = true;
        draws.anisotropic_selected[3] = true;
        draws.gamma_selected[5] = true;
        draws.bias_field_selected[5] = true;
        draws.depth_blur_selected[5] = true;
        draws.depth_blur_mix = 0.3;
        draws.depth_response_selected[5] = true;
        let got = grey(&flat, &draws, &preset)?;
        let gain_z = curve16(&gain_knots, 0.06);
        let bias_z = curve16(&bias_knots, 3.);
        // The gain curve passes its bound and is scaled down to it; the bias curve is not.
        let peak = |curve: &[f64]| curve.iter().map(|v| v.abs()).fold(0., f64::max);
        assert!((peak(&gain_z) - 0.06).abs() < 1e-12 && peak(&bias_z) < 2.);
        let bent = 255. * (100f64 / 255.).powf(1.18);
        let mut worst = [0f64; 6];
        for (i, p, y, x) in
            (0..6 * P * W * W).map(|k| (k / (P * W * W), k / (W * W) % P, k / W % W, k % W))
        {
            let want = match i {
                0 => bent,
                1 => 100. * spread3(&field, y, x).exp(),
                2 => 100. + 100. * gain_z[p] + bias_z[p],
                // Flat through depth until the response, so the smoothing changes nothing.
                5 => bent * spread3(&field, y, x).exp() * (1. + gain_z[p]) + bias_z[p],
                _ => 100.,
            };
            worst[i] = worst[i].max((got[at(i, p, y, x)] - want).abs());
        }
        println!(
            "intensity steps on a flat stack: greatest differences {:?}",
            worst.map(|w| format!("{w:.2e}"))
        );
        assert!(worst.iter().all(|&w| w <= 1e-3), "{worst:?} grey levels");
        assert!(
            (got[at(0, 0, 0, 0)] - 84.5).abs() < 0.1,
            "gamma 1.18 takes 100 to 84.5"
        );

        // Smoothing through depth, on a stack that is ten times its plane: the end planes
        // have one neighbour, the others are their neighbours' mean already.
        let ramp = Batch::filled([2, C, C], |_, _, _, p| 10 * p as u8, |_, _, _| 1);
        let mut draws = still(2);
        draws.depth_blur_selected[0] = true;
        draws.depth_blur_mix = 0.3;
        let got = grey(&ramp, &draws, &preset)?;
        let mut worst = 0f64;
        for (i, p) in (0..2 * P).map(|k| (k / P, k % P)) {
            let want = match (i, p) {
                (0, 0) => 0.3 * 5.,
                (0, 15) => 150. - 0.3 * 5.,
                _ => 10. * p as f64,
            };
            worst = worst.max((got[at(i, p, 31, 97)] - want).abs());
        }
        println!("depth smoothing: greatest difference {worst:.3e} grey levels");
        assert!(worst <= 1e-3, "{worst} grey levels");
        Ok(())
    }

    // scroll_augment.py:106-111, :133-138 and :148-156 on one bright pixel.
    #[test]
    fn the_kernels_spread_one_pixel_as_the_reference_formulas_say() -> Result<()> {
        // 200 at window pixel (60, 70) of every plane, 0 elsewhere.
        let (y0, x0) = (60, 70);
        let lit = |y: usize, x: usize| (y, x) == (MARGIN + y0, MARGIN + x0);
        let batch = Batch::filled(
            [3, C, C],
            |_, y, x, _| if lit(y, x) { 200 } else { 0 },
            |_, _, _| 1,
        );
        // Example 0: in-plane blur. Example 1: anisotropic blur. Example 2: local contrast.
        let (sigma, major, minor, degrees, mix) = (0.9, 1.1, 0.3, 30f64, 0.65);
        let mut draws = still(3);
        draws.blur_sigma = sigma;
        draws.blur_selected[0] = true;
        draws.anisotropic_major = major;
        draws.anisotropic_minor = minor;
        draws.anisotropic_angle_degrees = degrees;
        draws.anisotropic_mix = vec![mix; 3];
        draws.anisotropic_selected[1] = true;
        draws.local_gain = vec![0.8; 27];
        draws.local_contrast_selected[2] = true;
        let got = grey(&batch, &draws, &unselected())?;

        let reach = |r: i64| (-r..=r).flat_map(move |dy| (-r..=r).map(move |dx| (dy, dx)));
        let tap = |a: i64| (-((a * a) as f64) / (2. * sigma * sigma)).exp();
        let taps: f64 = (-2..=2).map(tap).sum();
        let (sin, cos) = degrees.to_radians().sin_cos();
        let lobe = |dy: i64, dx: i64| {
            let (u, v) = (
                dx as f64 * cos + dy as f64 * sin,
                -dx as f64 * sin + dy as f64 * cos,
            );
            (-0.5 * ((u / major).powi(2) + (v / minor).powi(2))).exp()
        };
        let lobes: f64 = reach(3).map(|(dy, dx)| lobe(dy, dx)).sum();
        let mut worst = [0f64; 3];
        for (dy, dx) in reach(6) {
            let (far, here) = (dy.abs().max(dx.abs()), (dy, dx) == (0, 0));
            let wanted = [
                // Separable 5-tap Gaussian, normalised.
                if far <= 2 {
                    200. * tap(dy) * tap(dx) / (taps * taps)
                } else {
                    0.
                },
                // The pixel keeps 1 - mix of itself; the 7x7 kernel spreads the rest.
                200. * (if here { 1. - mix } else { 0. })
                    + if far <= 3 {
                        200. * mix * lobe(dy, dx) / lobes
                    } else {
                        0.
                    },
                // The 9x9 box mean is 200/81 around the pixel; gain 0.8 takes a fifth of the
                // difference from it away from the pixel and adds it to the dark pixels.
                if here {
                    200. - 0.2 * (200. - 200. / 81.)
                } else if far <= 4 {
                    0.2 * 200. / 81.
                } else {
                    0.
                },
            ];
            let (y, x) = ((y0 as i64 + dy) as usize, (x0 as i64 + dx) as usize);
            for (i, want) in wanted.into_iter().enumerate() {
                for p in [0, P - 1] {
                    worst[i] = worst[i].max((got[at(i, p, y, x)] - want).abs());
                }
            }
        }
        println!(
            "kernels on one pixel: greatest differences {:?} grey levels",
            worst.map(|w| format!("{w:.2e}"))
        );
        assert!(worst.iter().all(|&w| w <= 2e-3), "{worst:?} grey levels");
        // The long axis points 30 degrees from x towards y: more light lands down-right at
        // (+1, +2) than up-right at (-1, +2).
        assert!(got[at(1, 0, y0 + 1, x0 + 2)] > 4. * got[at(1, 0, y0 - 1, x0 + 2)]);
        Ok(())
    }

    // scroll_augment.py:118-122: the drawn amplitude, half of it shared through depth.
    #[test]
    fn the_noise_has_the_drawn_amplitude_and_a_part_shared_through_depth() -> Result<()> {
        let batch = Batch::filled([2, C, C], |_, _, _, _| 100, |_, _, _| 1);
        let mut draws = still(2);
        draws.noise_amplitude = vec![3., 3.];
        draws.noise_selected[0] = true;
        draws.noise_seed = 12345;
        let got = grey(&batch, &draws, &unselected())?;
        let plane = |i: usize, p: usize| got[at(i, p, 0, 0)..at(i, p, 0, 0) + W * W].iter();
        let count = (P * W * W) as f64;
        let mean = (0..P)
            .flat_map(|p| plane(0, p))
            .map(|v| v - 100.)
            .sum::<f64>()
            / count;
        let variance = (0..P)
            .flat_map(|p| plane(0, p))
            .map(|v| (v - 100.).powi(2))
            .sum::<f64>()
            / count;
        let shared = plane(0, 2)
            .zip(plane(0, 11))
            .map(|(a, b)| (a - 100.) * (b - 100.))
            .sum::<f64>()
            / (W * W) as f64;
        let still_flat = (0..P)
            .flat_map(|p| plane(1, p))
            .map(|v| (v - 100.).abs())
            .fold(0., f64::max);
        println!(
            "noise of sigma 3: mean {mean:.4}, variance {variance:.3} (9), covariance of two \
             planes {shared:.3} (4.5); the unselected example moved {still_flat:.2e}"
        );
        // Sampling errors: 0.017 on the mean, 0.05 on the variance, 0.08 on the covariance.
        assert!(mean.abs() < 0.07 && (variance - 9.).abs() < 0.45 && (shared - 4.5).abs() < 0.45);
        assert!(still_flat <= 1e-4);
        Ok(())
    }

    // scroll_augment.py:112-115: the round trip through a smaller size removes fine detail.
    #[test]
    fn the_low_resolution_round_trip_flattens_a_checkerboard() -> Result<()> {
        let batch = Batch::filled(
            [2, C, C],
            |_, y, x, _| if (y + x) % 2 == 0 { 200 } else { 0 },
            |_, _, _| 1,
        );
        let mut draws = still(2);
        draws.low_resolution_scale = 0.8;
        draws.low_resolution_selected[0] = true;
        let got = grey(&batch, &draws, &unselected())?;
        let spread = |i: usize| {
            let plane = &got[at(i, 4, 0, 0)..at(i, 4, 0, 0) + W * W];
            let mean = plane.iter().sum::<f64>() / plane.len() as f64;
            let variance = plane.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
            (mean, (variance / plane.len() as f64).sqrt())
        };
        let ((mean, deviation), kept) = (spread(0), spread(1));
        println!(
            "low resolution (102 of 128 px): mean {mean:.2}, deviation {deviation:.2}; \
             unselected: mean {:.2}, deviation {:.2}",
            kept.0, kept.1
        );
        // 200 / 255 * 255 in float32 is 3e-6 above 200.
        assert!((kept.0 - 100.).abs() < 1e-4 && (kept.1 - 100.).abs() < 1e-4);
        assert!((mean - 100.).abs() < 2. && deviation < 50.);
        Ok(())
    }

    #[test]
    fn inputs_of_the_wrong_shape_kind_or_count_are_refused() -> Result<()> {
        let batch = Batch::random(&mut seeded(SEED), [2, C, C]);
        let (raw, state) = batch.tensors(Device::Cpu);
        let (legacy, preset) = (Legacy::neutral(2), Preset::identity());
        let draws = still(2);
        assert!(augment_with(&raw, &state, &legacy, &draws, &preset).is_ok());
        let float = raw.to_kind(Kind::Float);
        assert!(augment_with(&float, &state, &legacy, &draws, &preset).is_err());
        let narrow = raw.narrow(2, 0, 128);
        assert!(augment_with(&narrow, &state, &legacy, &draws, &preset).is_err());
        let fewer = state.narrow(0, 0, 1);
        assert!(augment_with(&raw, &fewer, &legacy, &draws, &preset).is_err());
        assert!(augment_with(&raw, &state, &Legacy::neutral(3), &draws, &preset).is_err());
        assert!(augment_with(&raw, &state, &legacy, &still(3), &preset).is_err());
        let turned = Legacy {
            turns: 4,
            ..legacy.clone()
        };
        assert!(augment_with(&raw, &state, &turned, &draws, &preset).is_err());
        let dropped = Legacy {
            drop: Some(PLANES),
            ..legacy.clone()
        };
        assert!(augment_with(&raw, &state, &dropped, &draws, &preset).is_err());
        Ok(())
    }
}
