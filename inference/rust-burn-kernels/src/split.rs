//! `--precision split`: a float32 operand of a 3x3x3 convolution as two float16 parts, so
//! that the convolution can run on the tensor cores and still multiply (nearly) the
//! float32 values.
//!
//! A float32 value `v` is taken apart as `v = head + tail * 2^-11 + (what float16 cannot
//! hold)`:
//!
//! - `head` is `v` as float16: its first 11 significant bits;
//! - `tail` is `(v - head) * 2^11` as float16. The difference is exact in float32. It is
//!   at most half a float16 step of `v`, so without the factor it would be a float16
//!   subnormal for every `v` below 0.125 and lose bits; with it, it is about the size of
//!   `v`. The factor is a power of two and is undone in float32, so it changes no bit.
//!
//! The difference is a whole number of at most 2^12 units of `v`'s last float32 place,
//! and float16 holds 11 significant bits of it: `head + tail * 2^-11` is `v` or one unit
//! of its last place beside it. For `v` below float16's normal range (6.1e-5) both parts
//! are subnormal with a step of 2^-24, and the two together are within 2^-36 of `v`. So
//! for every `v` float16 can hold at all: `|v - (head + tail * 2^-11)| <= max(2^-23 |v|,
//! 2^-36)`, where float16 alone gives `2^-11 |v|`.
//!
//! A convolution of `x` with `w` is then three convolutions of float16 tensors, added in
//! float32 (`ops::Conv::forward_parts`):
//!
//! ```text
//! conv(x, w) ~ conv(xh, wh) + (conv(xt, wh) + conv(xh, wt)) * 2^-11
//! ```
//!
//! which leaves out the product of the two remainders, at most 2^-22 of a product.
//!
//! The weights are taken apart once, on the host (`host_parts`), and sent to the device
//! as values float16 holds exactly; the input is taken apart on the device, by the kernel
//! here or by the last pass of the fused GroupNorm (`norm`). Nothing depends on how the
//! device rounds a float32 to float16: the remainder is taken from the head it made.

use anyhow::{Result, ensure};

/// What a remainder is multiplied by before it becomes a float16: 2^11.
pub const TAIL_SCALE: f32 = 2048.0;
/// What the convolutions of a remainder are multiplied by: 2^-11.
pub const TAIL_SCALE_BACK: f32 = 1.0 / 2048.0;
/// The greatest finite float16.
pub const FLOAT16_MAX: f32 = 65504.0;

/// The float16 value nearest to `v`, ties to the even one, as a float32: 11 significant
/// bits from 2^-14 up, a step of 2^-24 below, infinite from 65520 up (half a step past
/// the greatest float16).
pub fn nearest_float16(v: f32) -> f32 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    let size = v.abs();
    // floor(log2(size)) from the float32 exponent; a float32 subnormal is far below
    // float16's and takes the smallest step like everything under 2^-14.
    let exponent = ((size.to_bits() >> 23) as i32 - 127).max(-14);
    let step = 2f32.powi(exponent - 10);
    // Both the division and the product are by a power of two, and the quotient is
    // below 2^12: all exact.
    let rounded = (size / step).round_ties_even() * step;
    if rounded >= 65520.0 {
        f32::INFINITY.copysign(v)
    } else {
        rounded.copysign(v)
    }
}

/// The two float16 parts of each value, as float32 values float16 holds exactly: the
/// head, and the remainder times 2^11. A value float16 cannot hold (65520 or more, or not
/// a number) is an error.
pub fn host_parts(values: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut head = Vec::with_capacity(values.len());
    let mut tail = Vec::with_capacity(values.len());
    for &v in values {
        let high = nearest_float16(v);
        ensure!(
            high.is_finite(),
            "split: the value {v} is outside float16's range (greatest {FLOAT16_MAX})"
        );
        head.push(high);
        tail.push(nearest_float16((v - high) * TAIL_SCALE));
    }
    Ok((head, tail))
}

/// `head + tail * 2^-11` in float64: the value the two parts stand for.
pub fn joined(head: f32, tail: f32) -> f64 {
    f64::from(head) + f64::from(tail) * f64::from(TAIL_SCALE_BACK)
}

/// How far the two parts of `v` may be from it: one unit of `v`'s last float32 place
/// (2^-23 of it at most), or 2^-36 where float16 is subnormal.
pub fn parts_bound(v: f32) -> f64 {
    (f64::from(v.abs()) * 2f64.powi(-23)).max(2f64.powi(-36))
}

#[cfg(any(feature = "metal", feature = "cuda"))]
pub(crate) use device::{parts, sum};

/// The two kernels of `split` that are not a convolution, in CubeCL for Burn's GPU
/// backends. They index by the tensors' strides, as `norm`'s do.
#[cfg(any(feature = "metal", feature = "cuda"))]
mod device {
    use crate::norm::{address, launch_size, row_step};
    use anyhow::{Result, ensure};
    use burn_cubecl::{
        CubeRuntime,
        cubecl::{self, prelude::*, std::FastDivmod},
        ops::numeric::empty_device_dtype,
        tensor::CubeTensor,
    };
    use burn_tensor::DType;

    /// `head = O(input)` and `tail = O((input - F(head)) * 2^11)`, `O` float16 and `F`
    /// float32. Rows of `[C]` are `step` places apart in `input` and `output_step` in the
    /// two results.
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn parts_kernel<F: Float, O: Float>(
        input: &Tensor<F>,
        head: &mut Tensor<O>,
        tail: &mut Tensor<O>,
        channels: FastDivmod<usize>,
        positions: usize,
        step: usize,
        output_step: usize,
        #[define(F, O)] _dtypes: [StorageType; 2],
    ) {
        let (position, channel) = channels.div_mod(ABSOLUTE_POS);
        if position >= positions {
            terminate!();
        }
        let value = input[position * step + channel];
        let high = O::cast_from(value);
        let at = position * output_step + channel;
        head[at] = high;
        // 2^11 (`TAIL_SCALE`).
        tail[at] = O::cast_from((value - F::cast_from(high)) * F::new(2048.0_f32));
    }

    /// `output = main + (first + second) * 2^-11`, all float32 and all of one layout.
    #[cube(launch_unchecked, address_type = "dynamic")]
    fn sum_kernel<F: Float>(
        main: &Tensor<F>,
        first: &Tensor<F>,
        second: &Tensor<F>,
        output: &mut Tensor<F>,
        channels: FastDivmod<usize>,
        positions: usize,
        step: usize,
        output_step: usize,
        #[define(F)] _dtype: StorageType,
    ) {
        let (position, channel) = channels.div_mod(ABSOLUTE_POS);
        if position >= positions {
            terminate!();
        }
        let at = position * step + channel;
        // 2^-11 (`TAIL_SCALE_BACK`): a power of two, so the product is exact, alone or
        // contracted with the sum that follows.
        output[position * output_step + channel] =
            main[at] + (first[at] + second[at]) * F::new(0.00048828125_f32);
    }

    /// The two float16 parts of a float32 channels-last tensor `[B,D,H,W,C]`: its head
    /// and its remainder times 2^11, each of the same shape.
    pub(crate) fn parts<R: CubeRuntime>(
        x: CubeTensor<R>,
    ) -> Result<(CubeTensor<R>, CubeTensor<R>)> {
        let shape = x.meta.shape().clone();
        ensure!(
            shape.len() == 5,
            "split: a [B,D,H,W,C] tensor expected to take apart"
        );
        ensure!(
            x.dtype == DType::F32,
            "split: a float32 tensor expected to take apart, got {:?}",
            x.dtype
        );
        let channels = shape[4];
        let positions = shape[0] * shape[1] * shape[2] * shape[3];
        let step = row_step(&x, "the tensor split takes apart")?;
        let head = empty_device_dtype(
            x.client.clone(),
            x.device.clone(),
            shape.clone(),
            DType::F16,
        );
        let tail = empty_device_dtype(x.client.clone(), x.device.clone(), shape, DType::F16);
        let output_step = row_step(&head, "split's head")?;
        ensure!(
            row_step(&tail, "split's remainder")? == output_step,
            "split: the two parts were laid out differently"
        );
        let (count, dim) = launch_size(&x.client, positions * channels);
        // SAFETY: every unit past the last value ends at once; the others read their own
        // value of `x`, whose rows are `step` apart, and write their own value of each
        // part, whose rows are `output_step` apart.
        unsafe {
            parts_kernel::launch_unchecked(
                &x.client,
                count,
                dim,
                address(&[&x, &head, &tail]),
                x.clone().into_tensor_arg(),
                head.clone().into_tensor_arg(),
                tail.clone().into_tensor_arg(),
                channels,
                positions,
                step,
                output_step,
                [x.dtype.into(), DType::F16.into()],
            )
        };
        Ok((head, tail))
    }

    /// `main + (first + second) * 2^-11` for three float32 channels-last tensors of one
    /// shape and layout: the three convolutions of `split`, added up.
    pub(crate) fn sum<R: CubeRuntime>(
        main: CubeTensor<R>,
        first: CubeTensor<R>,
        second: CubeTensor<R>,
    ) -> Result<CubeTensor<R>> {
        let shape = main.meta.shape().clone();
        ensure!(
            shape.len() == 5,
            "split: [B,D,H,W,C] tensors expected to add"
        );
        let step = row_step(&main, "split's main convolution")?;
        for (name, part) in [("first", &first), ("second", &second)] {
            ensure!(
                part.meta.shape() == &shape
                    && row_step(part, "one of split's low convolutions")? == step,
                "split: the {name} low convolution has another shape or layout than the main one"
            );
        }
        ensure!(
            main.dtype == DType::F32 && first.dtype == DType::F32 && second.dtype == DType::F32,
            "split: float32 convolutions expected to add, got {:?}, {:?} and {:?}",
            main.dtype,
            first.dtype,
            second.dtype
        );
        let channels = shape[4];
        let positions = shape[0] * shape[1] * shape[2] * shape[3];
        let output =
            empty_device_dtype(main.client.clone(), main.device.clone(), shape, DType::F32);
        let output_step = row_step(&output, "split's sum")?;
        let (count, dim) = launch_size(&main.client, positions * channels);
        // SAFETY: as in `parts`; a unit reads its own value of each of the three tensors,
        // which share a layout, and writes its own value of the result.
        unsafe {
            sum_kernel::launch_unchecked(
                &main.client,
                count,
                dim,
                address(&[&main, &first, &second, &output]),
                main.clone().into_tensor_arg(),
                first.into_tensor_arg(),
                second.into_tensor_arg(),
                output.clone().into_tensor_arg(),
                channels,
                positions,
                step,
                output_step,
                main.dtype.into(),
            )
        };
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_float16_hand_worked() {
        // Values float16 holds stay.
        for v in [0.0, 1.0, -1.0, 0.5, 1.0 + 1.0 / 1024.0, 65504.0, -65504.0] {
            assert_eq!(nearest_float16(v), v);
        }
        // Between 1 and 2 the step is 2^-10. A tie goes to the even neighbour: 1 + 2^-11
        // to 1, and 1 + 3 * 2^-11 to 1 + 2^-9.
        assert_eq!(nearest_float16(1.0 + 1.0 / 2048.0), 1.0);
        assert_eq!(nearest_float16(1.0 + 3.0 / 2048.0), 1.0 + 1.0 / 512.0);
        assert_eq!(nearest_float16(1.0 + 1.1 / 2048.0), 1.0 + 1.0 / 1024.0);
        assert_eq!(nearest_float16(-(1.0 + 0.9 / 2048.0)), -1.0);
        // Just under a power of two the step is half as wide: 1 - 2^-12 is a tie between
        // 1 - 2^-11 (odd) and 1.
        assert_eq!(nearest_float16(1.0 - 1.0 / 4096.0), 1.0);
        // The smallest normal float16 is 2^-14; below it the step stays 2^-24.
        let (normal, step) = (2f32.powi(-14), 2f32.powi(-24));
        assert_eq!(nearest_float16(normal), normal);
        assert_eq!(nearest_float16(normal - step), normal - step);
        assert_eq!(nearest_float16(3.4 * step), 3.0 * step);
        assert_eq!(nearest_float16(0.5 * step), 0.0);
        assert_eq!(nearest_float16(0.51 * step), step);
        assert_eq!(nearest_float16(1.5 * step), 2.0 * step);
        assert_eq!(nearest_float16(1e-40), 0.0);
        // The greatest float16 is 65504, with a step of 32 below it; from 65520 on a
        // value rounds to infinity.
        assert_eq!(nearest_float16(65519.0), 65504.0);
        assert_eq!(nearest_float16(65520.0), f32::INFINITY);
        assert_eq!(nearest_float16(-1e9), f32::NEG_INFINITY);
        assert!(nearest_float16(f32::NAN).is_nan());
    }

    #[test]
    fn host_parts_hold_a_float32_to_its_last_place() -> Result<()> {
        // 1 + 2^-12 + 2^-23: the head is 1; the remainder (2^11 + 1) * 2^-23 has twelve
        // bits, one more than float16 holds, and the tie goes to the even 2^11: one unit
        // of the last place is lost.
        let v = 1.0 + 2f32.powi(-12) + 2f32.powi(-23);
        let (head, tail) = host_parts(&[v, 0.1, -3.0e-6, 0.0, 60000.5])?;
        assert_eq!((head[0], tail[0]), (1.0, 0.5));
        assert_eq!(f64::from(v) - joined(head[0], tail[0]), 2f64.powi(-23));
        assert_eq!((head[3], tail[3]), (0.0, 0.0));
        // Over the whole range, signs and sizes: the bound of this module, and each part
        // a float16.
        let mut state = 11u64;
        let mut worst = 0f64;
        for index in 0..200_000 {
            let bits = crate::split_mix(&mut state);
            let fraction = (bits >> 40) as f32 / (1u64 << 24) as f32;
            // From 2^-30 to just under 2^15.9 (61,000), either sign.
            let size = 2f32.powf(-30.0 + 44.9 * (index % 1000) as f32 / 999.0) * (1.0 + fraction);
            let v = if bits & 1 == 0 { size } else { -size };
            let (head, tail) = host_parts(&[v])?;
            for part in [head[0], tail[0]] {
                assert_eq!(nearest_float16(part), part, "{v}: {part} is no float16");
            }
            let error = (f64::from(v) - joined(head[0], tail[0])).abs();
            assert!(error <= parts_bound(v), "{v}: {error:e}");
            worst = worst.max(error / f64::from(v.abs()));
            // Float16 alone is 2^-11 of the value off at worst, 2^-25 where subnormal.
            assert!(
                f64::from((v - head[0]).abs())
                    <= f64::from(v.abs()) * 2f64.powi(-11) + 2f64.powi(-25)
            );
        }
        assert!(worst > 0.0);
        // What float16 cannot hold is refused.
        for bad in [65520.0, -1e6, f32::INFINITY, f32::NAN] {
            assert!(host_parts(&[1.0, bad]).is_err(), "{bad}");
        }
        Ok(())
    }
}
