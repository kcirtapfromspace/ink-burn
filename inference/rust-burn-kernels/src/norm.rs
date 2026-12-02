//! GroupNorm followed by SiLU on a channels-last tensor in seven kernel launches and three
//! passes over the tensor, written in CubeCL for Burn's GPU backends (Metal, CUDA).
//!
//! `ops::group_norm_silu_last` computes the same thing from Burn's tensor operations:
//! about twenty launches, ten of them a pass over the whole tensor. Here:
//!
//! 1. the sum of every channel over the positions, in three steps (along the width, along
//!    the height, then along the depth and across the channels of a group), which gives
//!    each group's mean;
//! 2. the sum of the squared distances to that mean, the same three steps, which gives
//!    each channel's `weight / sqrt(variance + epsilon)`;
//! 3. one pass that writes `y / (1 + exp(-y))` for `y = (x - mean) * scale + bias`, in
//!    float32 or, for a convolution on the tensor cores that follows, already in float16.
//!
//! The numbers are GroupNorm's (population variance about the group's mean, epsilon 1e-5)
//! and SiLU's as `group_norm_silu_last` writes them; the sums are added up in another
//! order, and the last pass is one kernel where the compiler may contract a product and a
//! sum, so the results agree to float32's last bits, not bit for bit.
//!
//! A tensor made by CubeCL on CUDA is not always contiguous: a row of the last axis is
//! padded to a power of two of bytes up to 512 (`cubecl-runtime` `allocator.rs`,
//! `PitchedMemoryLayoutPolicy`), so 48 float32 channels take 64 places. The kernels index by
//! the tensors' strides.
use anyhow::{Result, bail, ensure};
use burn_cubecl::{
    CubeRuntime,
    cubecl::{self, calculate_cube_count_elemwise, prelude::*, std::FastDivmod},
    ops::numeric::empty_device_dtype,
    tensor::CubeTensor,
};
use burn_tensor::DType;

/// `output[row, channel]` = the sum of `input[row * run + i, channel]` over `i < run`:
/// rows are `[rows, C]` with `step` places from one row to the next.
#[cube(launch_unchecked, address_type = "dynamic")]
fn sum_runs_kernel<F: Float>(
    input: &Tensor<F>,
    output: &mut Tensor<F>,
    channels: FastDivmod<usize>,
    rows: usize,
    run: usize,
    step: usize,
    output_step: usize,
    #[define(F)] _dtype: StorageType,
) {
    let (row, channel) = channels.div_mod(ABSOLUTE_POS);
    if row >= rows {
        terminate!();
    }
    let first = row * run * step + channel;
    let mut sum = F::new(0.0_f32);
    for i in 0..run {
        sum += input[first + i * step];
    }
    output[row * output_step + channel] = sum;
}

/// As `sum_runs_kernel`, of the squared distances to `mean[sample * C + channel]`, where a
/// sample is `rows_a_sample` output rows.
#[cube(launch_unchecked, address_type = "dynamic")]
fn squared_distance_runs_kernel<F: Float>(
    input: &Tensor<F>,
    mean: &Tensor<F>,
    output: &mut Tensor<F>,
    channels: FastDivmod<usize>,
    rows_a_sample: FastDivmod<usize>,
    width: usize,
    rows: usize,
    run: usize,
    step: usize,
    output_step: usize,
    #[define(F)] _dtype: StorageType,
) {
    let (row, channel) = channels.div_mod(ABSOLUTE_POS);
    if row >= rows {
        terminate!();
    }
    let centre = mean[rows_a_sample.div(row) * width + channel];
    let first = row * run * step + channel;
    let mut sum = F::new(0.0_f32);
    for i in 0..run {
        let distance = input[first + i * step] - centre;
        sum += distance * distance;
    }
    output[row * output_step + channel] = sum;
}

/// For each sample and channel, from `partial` (`rows` rows of `[C]` a sample, `step`
/// places apart): the sum over the rows and over the `group_width` channels of the
/// channel's group, divided by `count`. Written as it is (a group's mean), or with
/// `scale` as `weight[channel] / sqrt(that + 1e-5)`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn group_statistic_kernel<F: Float>(
    partial: &Tensor<F>,
    weight: &Tensor<F>,
    output: &mut Tensor<F>,
    channels: FastDivmod<usize>,
    group: FastDivmod<usize>,
    group_width: usize,
    samples: usize,
    rows: usize,
    step: usize,
    count: usize,
    #[comptime] scale: bool,
    #[define(F)] _dtype: StorageType,
) {
    let (sample, channel) = channels.div_mod(ABSOLUTE_POS);
    if sample >= samples {
        terminate!();
    }
    let first = group.div(channel) * group_width;
    let mut sum = F::new(0.0_f32);
    for row in 0..rows {
        let start = (sample * rows + row) * step + first;
        for i in 0..group_width {
            sum += partial[start + i];
        }
    }
    let mean = sum / F::cast_from(count);
    if comptime!(scale) {
        output[ABSOLUTE_POS] = weight[channel] / F::sqrt(mean + F::new(1.0e-5_f32));
    } else {
        output[ABSOLUTE_POS] = mean;
    }
}

/// `output = y / (1 + exp(-y))` for `y = (input - mean) * scale + bias`, `mean` and `scale`
/// one value for each sample and channel, `bias` one for each channel; `output` may be of
/// another float type than `input`.
#[cube(launch_unchecked, address_type = "dynamic")]
fn normalise_silu_kernel<F: Float, O: Float>(
    input: &Tensor<F>,
    mean: &Tensor<F>,
    scale: &Tensor<F>,
    bias: &Tensor<F>,
    output: &mut Tensor<O>,
    channels: FastDivmod<usize>,
    positions_a_sample: FastDivmod<usize>,
    width: usize,
    positions: usize,
    step: usize,
    output_step: usize,
    #[define(F, O)] _dtypes: [StorageType; 2],
) {
    let (position, channel) = channels.div_mod(ABSOLUTE_POS);
    if position >= positions {
        terminate!();
    }
    let statistic = positions_a_sample.div(position) * width + channel;
    let y = (input[position * step + channel] - mean[statistic]) * scale[statistic] + bias[channel];
    let silu = y / (F::new(1.0_f32) + F::exp(F::new(0.0_f32) - y));
    output[position * output_step + channel] = O::cast_from(silu);
}

/// As `normalise_silu_kernel`, the float32 result written as the two float16 parts
/// `--precision split` multiplies (`split`): `head` is the result as float16 and `tail`
/// what is left of it, times 2^11, as float16.
#[cube(launch_unchecked, address_type = "dynamic")]
fn normalise_silu_parts_kernel<F: Float, O: Float>(
    input: &Tensor<F>,
    mean: &Tensor<F>,
    scale: &Tensor<F>,
    bias: &Tensor<F>,
    head: &mut Tensor<O>,
    tail: &mut Tensor<O>,
    channels: FastDivmod<usize>,
    positions_a_sample: FastDivmod<usize>,
    width: usize,
    positions: usize,
    step: usize,
    output_step: usize,
    #[define(F, O)] _dtypes: [StorageType; 2],
) {
    let (position, channel) = channels.div_mod(ABSOLUTE_POS);
    if position >= positions {
        terminate!();
    }
    let statistic = positions_a_sample.div(position) * width + channel;
    let y = (input[position * step + channel] - mean[statistic]) * scale[statistic] + bias[channel];
    let silu = y / (F::new(1.0_f32) + F::exp(F::new(0.0_f32) - y));
    let high = O::cast_from(silu);
    let at = position * output_step + channel;
    head[at] = high;
    // 2^11 (`split::TAIL_SCALE`).
    tail[at] = O::cast_from((silu - F::cast_from(high)) * F::new(2048.0_f32));
}

/// Places from one row of the last axis to the next, if the values lie row after row in
/// the order of the shape: contiguous, or padded at the end of each row as CubeCL's
/// allocator does on CUDA. An axis of length one may have any stride (Burn's reshape of a
/// padded tensor leaves such strides), every other axis must step by whole rows.
fn row_step_of(shape: &[usize], strides: &[usize]) -> Option<usize> {
    let rank = shape.len();
    if rank == 0 || strides.len() != rank {
        return None;
    }
    let width = shape[rank - 1];
    if width > 1 && strides[rank - 1] != 1 {
        return None;
    }
    // `rows` is how many rows one step along the axis passes over.
    let (mut step, mut rows) = (None, 1usize);
    for axis in (0..rank - 1).rev() {
        if shape[axis] > 1 {
            match step {
                None if strides[axis].is_multiple_of(rows) => step = Some(strides[axis] / rows),
                Some(step) if strides[axis] == step * rows => {}
                _ => return None,
            }
        }
        rows *= shape[axis];
    }
    let step = step.unwrap_or(width);
    (step >= width).then_some(step)
}
/// `row_step_of` for a tensor, or an error that names it.
pub(crate) fn row_step<R: CubeRuntime>(tensor: &CubeTensor<R>, what: &str) -> Result<usize> {
    let (shape, strides) = (tensor.meta.shape(), tensor.meta.strides());
    let step = row_step_of(shape, strides);
    step.ok_or_else(|| {
        anyhow::anyhow!(
            "{what}: the tensor does not lie row after row in memory (strides {strides:?} for \
             shape {shape:?})"
        )
    })
}
/// The widest address either tensor needs.
pub(crate) fn address<R: CubeRuntime>(tensors: &[&CubeTensor<R>]) -> AddressType {
    tensors
        .iter()
        .map(|t| t.required_address_type())
        .max()
        .unwrap_or_default()
}
pub(crate) fn launch_size<R: CubeRuntime>(
    client: &ComputeClient<R>,
    units: usize,
) -> (CubeCount, CubeDim) {
    let dim = CubeDim::new(client, units);
    (calculate_cube_count_elemwise(client, units, dim), dim)
}

/// The sums of `input`'s rows in runs of `run`: `[rows * run, C]` to `[rows, C]`, or with
/// `mean` (`[samples * C]`) the sums of the squared distances to it.
fn runs<R: CubeRuntime>(
    input: &CubeTensor<R>,
    mean: Option<&CubeTensor<R>>,
    [samples, rows_a_sample, run, channels]: [usize; 4],
    step: usize,
) -> CubeTensor<R> {
    let rows = samples * rows_a_sample;
    let output = empty_device_dtype(
        input.client.clone(),
        input.device.clone(),
        [rows, channels].into(),
        input.dtype,
    );
    let output_step = output.meta.strides()[0];
    let (count, dim) = launch_size(&input.client, rows * channels);
    // SAFETY: every unit past the output's last value ends at once; the others read
    // `run` values of their channel inside `input`, whose rows are `step` apart, and
    // write the one value of the output that is theirs.
    unsafe {
        match mean {
            None => sum_runs_kernel::launch_unchecked(
                &input.client,
                count,
                dim,
                address(&[input, &output]),
                input.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                channels,
                rows,
                run,
                step,
                output_step,
                input.dtype.into(),
            ),
            Some(mean) => squared_distance_runs_kernel::launch_unchecked(
                &input.client,
                count,
                dim,
                address(&[input, &output]),
                input.clone().into_tensor_arg(),
                mean.clone().into_tensor_arg(),
                output.clone().into_tensor_arg(),
                channels,
                rows_a_sample,
                channels,
                rows,
                run,
                step,
                output_step,
                input.dtype.into(),
            ),
        }
    };
    output
}

/// One value for each sample and channel from `partial` (`[samples * rows, C]`): the
/// group's mean of what `partial` holds sums of, or `weight / sqrt(that + epsilon)`.
fn statistic<R: CubeRuntime>(
    partial: &CubeTensor<R>,
    weight: &CubeTensor<R>,
    [samples, rows, channels, group_width]: [usize; 4],
    values_a_group: usize,
    scale: bool,
) -> CubeTensor<R> {
    let output = empty_device_dtype(
        partial.client.clone(),
        partial.device.clone(),
        [samples * channels].into(),
        partial.dtype,
    );
    let (count, dim) = launch_size(&partial.client, samples * channels);
    // SAFETY: as in `runs`; a unit reads its group's channels in `rows` rows of its
    // sample, and `weight` at its channel.
    unsafe {
        group_statistic_kernel::launch_unchecked(
            &partial.client,
            count,
            dim,
            address(&[partial, &output]),
            partial.clone().into_tensor_arg(),
            weight.clone().into_tensor_arg(),
            output.clone().into_tensor_arg(),
            channels,
            group_width,
            group_width,
            samples,
            rows,
            partial.meta.strides()[0],
            values_a_group,
            scale,
            partial.dtype.into(),
        )
    };
    output
}

/// GroupNorm (population variance, epsilon 1e-5, `weight` and `bias` of `[C]`) followed by
/// SiLU for a channels-last tensor `[B,D,H,W,C]`, the result in `output` type.
pub fn group_norm_silu<R: CubeRuntime>(
    x: CubeTensor<R>,
    groups: usize,
    weight: CubeTensor<R>,
    bias: CubeTensor<R>,
    output: DType,
) -> Result<CubeTensor<R>> {
    Ok(normalised(x, groups, weight, bias, output, false)?.0)
}

/// The same, the float32 result handed on as the two float16 parts `--precision split`
/// multiplies (`split`): its head, and its remainder times 2^11. The statistics are
/// `group_norm_silu`'s, by the same launches; only the last pass writes two tensors.
pub fn group_norm_silu_parts<R: CubeRuntime>(
    x: CubeTensor<R>,
    groups: usize,
    weight: CubeTensor<R>,
    bias: CubeTensor<R>,
) -> Result<(CubeTensor<R>, CubeTensor<R>)> {
    let (head, tail) = normalised(x, groups, weight, bias, DType::F16, true)?;
    Ok((head, tail.expect("the parts kernel writes two tensors")))
}

/// `group_norm_silu`, or with `parts` `group_norm_silu_parts` (`output` is then float16
/// and the second tensor is the remainder).
fn normalised<R: CubeRuntime>(
    x: CubeTensor<R>,
    groups: usize,
    weight: CubeTensor<R>,
    bias: CubeTensor<R>,
    output: DType,
    parts: bool,
) -> Result<(CubeTensor<R>, Option<CubeTensor<R>>)> {
    let shape = x.meta.shape().clone();
    ensure!(
        shape.len() == 5,
        "fused GroupNorm: a [B,D,H,W,C] tensor expected"
    );
    let [samples, depth, height, width, channels] =
        [shape[0], shape[1], shape[2], shape[3], shape[4]];
    if groups == 0 || !channels.is_multiple_of(groups) {
        bail!("fused GroupNorm: {groups} groups do not divide {channels} channels");
    }
    ensure!(
        x.dtype == DType::F32 && weight.dtype == DType::F32 && bias.dtype == DType::F32,
        "fused GroupNorm: float32 operands expected, got {:?}, {:?} and {:?}",
        x.dtype,
        weight.dtype,
        bias.dtype
    );
    ensure!(
        matches!(output, DType::F32 | DType::F16),
        "fused GroupNorm: the result is float32 or float16"
    );
    for (name, parameter) in [("weight", &weight), ("bias", &bias)] {
        ensure!(
            parameter.meta.shape().len() == 1 && row_step(parameter, name)? == channels,
            "fused GroupNorm: {name} must be [{channels}]"
        );
    }
    let step = row_step(&x, "fused GroupNorm's input")?;
    let group_width = channels / groups;
    let values_a_group = depth * height * width * group_width;
    // Sums along the width, then the height, then depth and group: the group's mean.
    let along_width = runs(&x, None, [samples, depth * height, width, channels], step);
    let along_height = runs(
        &along_width,
        None,
        [samples, depth, height, channels],
        along_width.meta.strides()[0],
    );
    let layout = [samples, depth, channels, group_width];
    let mean = statistic(&along_height, &weight, layout, values_a_group, false);
    // The same of the squared distances to it: weight / sqrt(variance + epsilon).
    let along_width = runs(
        &x,
        Some(&mean),
        [samples, depth * height, width, channels],
        step,
    );
    let along_height = runs(
        &along_width,
        None,
        [samples, depth, height, channels],
        along_width.meta.strides()[0],
    );
    let scale = statistic(&along_height, &weight, layout, values_a_group, true);
    let result = empty_device_dtype(x.client.clone(), x.device.clone(), shape.clone(), output);
    let positions = samples * depth * height * width;
    let (count, dim) = launch_size(&x.client, positions * channels);
    if parts {
        let tail = empty_device_dtype(x.client.clone(), x.device.clone(), shape, output);
        let output_step = row_step(&result, "fused GroupNorm's head")?;
        ensure!(
            row_step(&tail, "fused GroupNorm's remainder")? == output_step,
            "fused GroupNorm: the two parts were laid out differently"
        );
        // SAFETY: as below; a unit writes its own value of each of the two parts.
        unsafe {
            normalise_silu_parts_kernel::launch_unchecked(
                &x.client,
                count,
                dim,
                address(&[&x, &result, &tail]),
                x.clone().into_tensor_arg(),
                mean.into_tensor_arg(),
                scale.into_tensor_arg(),
                bias.into_tensor_arg(),
                result.clone().into_tensor_arg(),
                tail.clone().into_tensor_arg(),
                channels,
                depth * height * width,
                channels,
                positions,
                step,
                output_step,
                [x.dtype.into(), output.into()],
            )
        };
        return Ok((result, Some(tail)));
    }
    // SAFETY: every unit past the last value ends at once; the others read their own
    // value of `x`, their sample's and channel's of `mean`, `scale` and `bias`, and write
    // their own value of the result.
    unsafe {
        normalise_silu_kernel::launch_unchecked(
            &x.client,
            count,
            dim,
            address(&[&x, &result]),
            x.clone().into_tensor_arg(),
            mean.into_tensor_arg(),
            scale.into_tensor_arg(),
            bias.into_tensor_arg(),
            result.clone().into_tensor_arg(),
            channels,
            depth * height * width,
            channels,
            positions,
            step,
            row_step(&result, "fused GroupNorm's result")?,
            [x.dtype.into(), output.into()],
        )
    };
    Ok((result, None))
}

#[cfg(test)]
mod tests {
    use super::row_step_of;

    #[test]
    fn rows_lie_one_after_another_or_not() {
        // Contiguous, and one value a row.
        assert_eq!(row_step_of(&[2, 3, 4], &[12, 4, 1]), Some(4));
        assert_eq!(row_step_of(&[5], &[1]), Some(5));
        assert_eq!(row_step_of(&[6, 1], &[1, 1]), Some(1));
        // As CubeCL's allocator pads on CUDA: 192 float32 channels take 256 places.
        let shape = [1, 8, 32, 32, 192];
        assert_eq!(
            row_step_of(&shape, &[2_097_152, 262_144, 8192, 256, 1]),
            Some(256)
        );
        // As Burn's reshape leaves the batch axis of such a tensor (seen on a T4 in the
        // fourth stage's second job): an axis of length one has no say.
        assert_eq!(
            row_step_of(&shape, &[256, 262_144, 8192, 256, 1]),
            Some(256)
        );
        assert_eq!(row_step_of(&[1, 2, 1, 1, 40], &[9, 64, 7, 3, 1]), Some(64));
        assert_eq!(row_step_of(&[1, 1, 1, 1, 40], &[9, 64, 7, 3, 1]), Some(40));
        // Two samples must be a whole sample apart.
        assert_eq!(
            row_step_of(&[2, 8, 32, 32, 192], &[256, 262_144, 8192, 256, 1]),
            None
        );
        // A permuted view, overlapping rows, a last axis that is not the fastest, and
        // shapes and strides of different lengths.
        assert_eq!(row_step_of(&[2, 3, 4], &[4, 8, 1]), None);
        assert_eq!(row_step_of(&[2, 4], &[2, 1]), None);
        assert_eq!(row_step_of(&[2, 4], &[8, 2]), None);
        assert_eq!(row_step_of(&[2, 4], &[4]), None);
        assert_eq!(row_step_of(&[], &[]), None);
    }
}
