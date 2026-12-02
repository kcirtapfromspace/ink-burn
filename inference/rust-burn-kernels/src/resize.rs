//! Trilinear upsampling of a channels-last tensor to twice the length along some of its
//! axes, in one kernel launch and one pass, written in CubeCL for Burn's GPU backends.
//!
//! `ops::upsample_to_last` computes the same thing from Burn's tensor operations, one axis
//! after another: about ten launches an axis, most of them a pass over the growing tensor.
//! Here every output value is mixed from its (up to eight) sources at once, in the order
//! the separable form mixes them: along the depth, then the height, then the width, each
//! as three quarters of the nearer source plus a quarter of the further one, the border
//! value standing in for a neighbour outside (`align_corners=false`). The products and sums
//! are the separable form's; a compiler may contract a product and a sum where the separate
//! launches could not, so the two agree to float32's last bit, not always bit for bit.
use crate::norm::{address, launch_size, row_step};
use anyhow::{Result, bail, ensure};
use burn_cubecl::{
    CubeRuntime,
    cubecl::{self, prelude::*, std::FastDivmod},
    ops::numeric::empty_device_dtype,
    tensor::CubeTensor,
};
use burn_tensor::DType;

/// The source index further from output index `at` along a doubled axis of `length`
/// sources, the nearer one being `at / 2`: the one before for an even index, the one after
/// for an odd one, the border's own where there is none.
#[cube]
fn further(at: usize, length: usize) -> usize {
    let nearer = at / 2;
    let mut index = nearer;
    if at % 2 == 1 {
        if nearer + 1 < length {
            index = nearer + 1;
        }
    } else if nearer > 0 {
        index = nearer - 1;
    }
    index
}

/// The input mixed along the depth at source row `row` (height and width fixed).
#[cube]
fn mixed_depth<F: Float>(
    input: &Tensor<F>,
    nearer: usize,
    further: usize,
    plane: usize,
    rest: usize,
    #[comptime] doubled: bool,
) -> F {
    let mut value = input[nearer * plane + rest];
    if comptime!(doubled) {
        value = value * F::new(0.75_f32) + input[further * plane + rest] * F::new(0.25_f32);
    }
    value
}

/// `output[sample, d, h, w, c]` from `input` of half the length along the axes `doubled`
/// names and the same length along the others. Rows of `[C]` are `step` places apart in
/// `input` and `output_step` in `output`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn upsample_kernel<F: Float>(
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    channels: FastDivmod<usize>,
    out_width: FastDivmod<usize>,
    out_height: FastDivmod<usize>,
    out_depth: FastDivmod<usize>,
    in_depth: usize,
    in_height: usize,
    in_width: usize,
    positions: usize,
    step: usize,
    output_step: usize,
    #[comptime] double_depth: bool,
    #[comptime] double_height: bool,
    #[comptime] double_width: bool,
    #[define(F)] _dtype: StorageType,
) {
    let (position, channel) = channels.div_mod(ABSOLUTE_POS);
    if position >= positions {
        terminate!();
    }
    let (rest, w) = out_width.div_mod(position);
    let (rest, h) = out_height.div_mod(rest);
    let (sample, d) = out_depth.div_mod(rest);
    // The nearer and the further source along each axis; the same one where the axis
    // keeps its length.
    let mut d_near = d;
    let mut d_far = d;
    if comptime!(double_depth) {
        d_near = d / 2;
        d_far = further(d, in_depth);
    }
    let mut h_near = h;
    let mut h_far = h;
    if comptime!(double_height) {
        h_near = h / 2;
        h_far = further(h, in_height);
    }
    let mut w_near = w;
    let mut w_far = w;
    if comptime!(double_width) {
        w_near = w / 2;
        w_far = further(w, in_width);
    }
    let plane = in_height * in_width * step;
    let d_near = sample * in_depth + d_near;
    let d_far = sample * in_depth + d_far;
    // Depth first, then height, then width, as the separable form.
    let at_near = (h_near * in_width + w_near) * step + channel;
    let mut value = mixed_depth::<F>(input, d_near, d_far, plane, at_near, double_depth);
    if comptime!(double_height) {
        let at = (h_far * in_width + w_near) * step + channel;
        value = value * F::new(0.75_f32)
            + mixed_depth::<F>(input, d_near, d_far, plane, at, double_depth) * F::new(0.25_f32);
    }
    if comptime!(double_width) {
        let at = (h_near * in_width + w_far) * step + channel;
        let mut other = mixed_depth::<F>(input, d_near, d_far, plane, at, double_depth);
        if comptime!(double_height) {
            let at = (h_far * in_width + w_far) * step + channel;
            other = other * F::new(0.75_f32)
                + mixed_depth::<F>(input, d_near, d_far, plane, at, double_depth)
                    * F::new(0.25_f32);
        }
        value = value * F::new(0.75_f32) + other * F::new(0.25_f32);
    }
    output[position * output_step + channel] = value;
}

/// Trilinear upsampling (`align_corners=false`) of a channels-last float32 tensor
/// `[B,D,H,W,C]` to `size` (depth, height, width), each axis keeping its length or
/// doubling it.
pub fn upsample<R: CubeRuntime>(x: CubeTensor<R>, size: [usize; 3]) -> Result<CubeTensor<R>> {
    let shape = x.meta.shape().clone();
    ensure!(
        shape.len() == 5,
        "fused upsampling: a [B,D,H,W,C] tensor expected"
    );
    ensure!(
        x.dtype == DType::F32,
        "fused upsampling: a float32 tensor expected"
    );
    let [samples, depth, height, width, channels] =
        [shape[0], shape[1], shape[2], shape[3], shape[4]];
    let mut doubled = [false; 3];
    for (axis, (&from, &to)) in [depth, height, width].iter().zip(&size).enumerate() {
        if to == 2 * from {
            doubled[axis] = true;
        } else if to != from {
            bail!("Upsampling {from} to {to}: only the same or twice the size is built");
        }
    }
    if doubled == [false; 3] {
        return Ok(x);
    }
    let step = row_step(&x, "fused upsampling's input")?;
    let output = empty_device_dtype(
        x.client.clone(),
        x.device.clone(),
        [samples, size[0], size[1], size[2], channels].into(),
        x.dtype,
    );
    let positions = samples * size[0] * size[1] * size[2];
    let (count, dim) = launch_size(&x.client, positions * channels);
    // SAFETY: every unit past the last value ends at once; the others read up to eight
    // values of `x` at indices clamped to its axes and write their own value of the output.
    unsafe {
        upsample_kernel::launch_unchecked(
            &x.client,
            count,
            dim,
            address(&[&x, &output]),
            x.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            channels,
            size[2],
            size[1],
            size[0],
            depth,
            height,
            width,
            positions,
            step,
            row_step(&output, "fused upsampling's result")?,
            doubled[0],
            doubled[1],
            doubled[2],
            x.dtype.into(),
        )
    };
    Ok(output)
}
