//! The operations a model's forward pass is built from, on Burn tensors, inference only:
//! the convolution with its weights in the form its precision needs (`Conv`), GroupNorm
//! with SiLU (`Norm`), the two together (`normed`), and the upsampling. How they compute is
//! one value of `Convolution`, which a model keeps beside its layers.
//!
//! A model has two forward passes. In float32 (`Precision::Float32`) the tensors are
//! `[B,C,D,H,W]` and the convolutions go by the kernel `--conv` names (`Conv::forward`,
//! `Norm::forward`, `upsample_to`). In half (`Precision::Half`) the tensors are kept
//! channels last, `[B,D,H,W,C]`, the layout Burn's convolution kernels read and write, so
//! that nothing is copied between layouts (`Conv::forward_last`, `normed`,
//! `ConvBackend::upsample_fused` or `upsample_to_last`); the input of each 3x3x3
//! convolution is cast to float16 just before it and its weights were cast once when the
//! model was built; GroupNorm, SiLU, sums, the upsampling and the 1x1x1 convolutions are
//! float32.
//!
//! Split (`Precision::Split`) is the half pass with another 3x3x3 convolution: the float32
//! input and the float32 weights are each two float16 tensors, a head and a remainder
//! (`split`), and the convolution is three of half's, added in float32
//! (`Conv::forward_parts`). The weights are taken apart once when the model is built.
use crate::conv::{
    ConvBackend, ConvChoice, Gathers, IM2COL_LIMIT, Precision, SPLIT_DESCRIPTION, conv1x1_last,
    conv3d_matmul, weight_channels_last, weight_matrix,
};
use crate::layers::{HalfPlan, NormKind};
use crate::product::ProductKernel;
use anyhow::{Context, Result, bail, ensure};
use burn_tensor::{FloatDType, Tensor, TensorData, backend::Backend, ops::ConvOptions};
use serde_json::Value;

const NORM_EPSILON: f64 = 1e-5;

/// Where a model's weights come from: a checkpoint, or values made in the code.
pub trait WeightSource {
    /// Hands out one tensor's values, row-major, exactly once per name.
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>>;
}

/// A tensor on `device` from the host's values, row-major.
pub fn tensor<B: Backend, const D: usize>(
    values: Vec<f32>,
    shape: [usize; D],
    device: &B::Device,
) -> Tensor<B, D> {
    Tensor::from_data(TensorData::new(values, shape), device)
}

/// GroupNorm (population variance, epsilon 1e-5, per-channel scale and shift) followed by
/// SiLU. `weight` and `bias` are `[1,C,1,1,1]`. A group is `C/groups` neighbouring channels.
pub fn group_norm_silu<B: Backend>(
    x: Tensor<B, 5>,
    groups: usize,
    weight: Tensor<B, 5>,
    bias: Tensor<B, 5>,
) -> Tensor<B, 5> {
    let [batch, channels, depth, height, width] = x.dims();
    assert!(
        groups > 0 && channels % groups == 0,
        "groups must divide channels"
    );
    let per_group = channels / groups;
    let grouped = x.reshape([batch, groups, per_group * depth * height * width]);
    let centred = grouped.clone().sub(grouped.mean_dim(2));
    let variance = centred.clone().square().mean_dim(2);
    // weight / sqrt(variance + epsilon), once for each channel of each sample: [B,C,1,1,1].
    // A true division: `recip()` on Burn 0.21's ndarray backend is an eight-bit estimate
    // on ARM (macerator's `vrecpeq`), 0.2% off.
    let deviation = variance
        .add_scalar(NORM_EPSILON)
        .sqrt()
        .repeat_dim(2, per_group)
        .reshape([batch, channels, 1, 1, 1]);
    let scale = weight.div(deviation);
    let normal = centred
        .reshape([batch, channels, depth, height, width])
        .mul(scale)
        .add(bias);
    // SiLU, y * sigmoid(y), written y / (1 + exp(-y)): four passes over the tensor, where
    // Burn's own sigmoid (exp(-ln(1 + exp(-y)))) takes six before the product.
    normal.clone().div(normal.neg().exp().add_scalar(1.0))
}

/// Linear interpolation to twice the length along one axis, `align_corners=false`:
/// output `2k` is `0.25*x[k-1] + 0.75*x[k]`, output `2k+1` is `0.75*x[k] + 0.25*x[k+1]`,
/// with the border value standing in for the neighbour outside.
fn double_axis<B: Backend>(x: Tensor<B, 5>, axis: usize) -> Tensor<B, 5> {
    let mut dims = x.dims();
    let n = dims[axis];
    // A quarter of each value, moved one place either way with the border value repeated.
    let quarter = x.clone().mul_scalar(0.25);
    let (before, after) = if n == 1 {
        (quarter.clone(), quarter)
    } else {
        (
            Tensor::cat(
                vec![
                    quarter.clone().narrow(axis, 0, 1),
                    quarter.clone().narrow(axis, 0, n - 1),
                ],
                axis,
            ),
            Tensor::cat(
                vec![
                    quarter.clone().narrow(axis, 1, n - 1),
                    quarter.narrow(axis, n - 1, 1),
                ],
                axis,
            ),
        )
    };
    let three_quarters = x.mul_scalar(0.75);
    let even = three_quarters.clone().add(before);
    let odd = three_quarters.add(after);
    // Interleave the two: lay them end to end along the axis (a fresh tensor), read that
    // as (2, n), swap to (n, 2) and merge to 2n. Not `Tensor::stack`: it raises the rank
    // of `even` and `odd`, and on Burn 0.21's CubeCL backends (Metal, CUDA) raising the
    // rank of a permuted tensor that has an axis of length one gets the strides wrong
    // (burn-std `split_strides`). A convolution's output is such a permuted tensor.
    let mut paired = [0; 6];
    paired[..axis].copy_from_slice(&dims[..axis]);
    paired[axis] = 2;
    paired[axis + 1] = n;
    paired[axis + 2..].copy_from_slice(&dims[axis + 1..]);
    dims[axis] = 2 * n;
    Tensor::cat(vec![even, odd], axis)
        .reshape(paired)
        .swap_dims(axis, axis + 1)
        .reshape(dims)
}

/// Trilinear upsampling with `align_corners=false` to `size` (depth, height, width), where
/// every axis keeps its length or doubles it: the only cases built. Trilinear
/// interpolation is separable, so each doubled axis is interpolated in turn.
pub fn upsample_to<B: Backend>(x: Tensor<B, 5>, size: [usize; 3]) -> Result<Tensor<B, 5>> {
    let dims = x.dims();
    let mut x = x;
    for (axis, &target) in size.iter().enumerate() {
        let current = dims[axis + 2];
        if target == 2 * current {
            x = double_axis(x, axis + 2);
        } else if target != current {
            bail!("Upsampling {current} to {target}: only the same or twice the size is built");
        }
    }
    Ok(x)
}

/// `group_norm_silu` for a channels-last tensor `[B,D,H,W,C]`; `weight` and `bias` are
/// `[1,1,1,1,C]`. The statistics of a group are the same numbers: the mean over the
/// positions of each channel and then over the group's channels (every channel has as many
/// positions), and the variance likewise from the squared distances to the group's mean.
/// The positions are averaged one axis after another, depth first, so that each pass reads
/// the tensor in the order it is stored.
pub fn group_norm_silu_last<B: Backend>(
    x: Tensor<B, 5>,
    groups: usize,
    weight: Tensor<B, 5>,
    bias: Tensor<B, 5>,
) -> Tensor<B, 5> {
    let [batch, _, _, _, channels] = x.dims();
    assert!(
        groups > 0 && channels % groups == 0,
        "groups must divide channels"
    );
    let per_group = channels / groups;
    // [B,1,1,1,C] of one value a channel to [B,1,1,1,C] of one value a group, repeated.
    let over_groups = |per_channel: Tensor<B, 5>| -> Tensor<B, 3> {
        per_channel.reshape([batch, groups, per_group]).mean_dim(2)
    };
    let per_channel = |per_group_values: Tensor<B, 3>| -> Tensor<B, 5> {
        per_group_values
            .repeat_dim(2, per_group)
            .reshape([batch, 1, 1, 1, channels])
    };
    let over_positions = |t: Tensor<B, 5>| t.mean_dim(1).mean_dim(2).mean_dim(3);
    let mean = per_channel(over_groups(over_positions(x.clone())));
    let centred = x.sub(mean);
    let variance = over_groups(over_positions(centred.clone().square()));
    // As in `group_norm_silu`: a true division, and SiLU as y / (1 + exp(-y)).
    let deviation = per_channel(variance.add_scalar(NORM_EPSILON).sqrt());
    let normal = centred.mul(weight.div(deviation)).add(bias);
    normal.clone().div(normal.neg().exp().add_scalar(1.0))
}

/// `upsample_to` for a channels-last tensor `[B,D,H,W,C]`.
pub fn upsample_to_last<B: Backend>(x: Tensor<B, 5>, size: [usize; 3]) -> Result<Tensor<B, 5>> {
    let dims = x.dims();
    let mut x = x;
    for (axis, &target) in size.iter().enumerate() {
        let current = dims[axis + 1];
        if target == 2 * current {
            x = double_axis(x, axis + 1);
        } else if target != current {
            bail!("Upsampling {current} to {target}: only the same or twice the size is built");
        }
    }
    Ok(x)
}

/// What building a convolution needs besides its weights.
pub struct Maker<'a, B: Backend> {
    pub device: &'a B::Device,
    pub conv: ConvChoice,
    pub precision: Precision,
}
/// How the network's convolutions are computed: the kernel asked for, the precision, and
/// the index tensors the `matmul` kernel keeps.
pub struct Convolution<B: Backend> {
    pub choice: ConvChoice,
    pub precision: Precision,
    gathers: Gathers<B>,
    /// What the half network may choose (`layers::HalfPlan`).
    pub plan: HalfPlan,
    /// The kernel of the float32 matrix products (`product::ProductKernel`), and the
    /// environment variable that set it, if a program's test hook did
    /// (`with_product_hook`).
    pub product: ProductKernel,
    pub product_hook: Option<&'static str>,
}
impl<B: ConvBackend> Convolution<B> {
    /// How a network on `device` computes with `conv` and `precision`: the kernel the
    /// precision has (`conv::resolve`), the default half plan (no layer named: every
    /// 3x3x3 convolution by the default kernel), and for the float32 matrix products the
    /// kernel the device needs (`ConvBackend::product_kernel`).
    pub fn new(device: &B::Device, conv: ConvChoice, precision: Precision) -> Result<Self> {
        Ok(Self {
            choice: crate::conv::resolve(precision, conv)?,
            precision,
            gathers: Gathers::new(IM2COL_LIMIT),
            plan: HalfPlan::default(),
            product: B::product_kernel(device),
            product_hook: None,
        })
    }
    /// The same with its float32 matrix products by the kernel the environment variable
    /// `variable` names, if it is set (`ProductKernel::from_hook`): a program's hook for
    /// tests of the self-check. A record made with it says so.
    pub fn with_product_hook(mut self, variable: &'static str) -> Self {
        if let Some(kernel) = ProductKernel::from_hook(variable) {
            self.product = kernel;
            self.product_hook = Some(variable);
        }
        self
    }
    /// The same computing its half pass by `plan` (split's pass is half's and takes the
    /// same plans). Float32 has nothing to choose there and refuses any plan but the
    /// default.
    pub fn with_plan(mut self, plan: HalfPlan) -> Result<Self> {
        ensure!(
            self.precision != Precision::Float32 || plan.is_default(),
            "--norm and --kernel belong to --precision half"
        );
        self.plan = plan;
        Ok(self)
    }
    /// What a record of a `split` run says besides its precision's name: the arithmetic
    /// in words, and the plan under the key half's records use for it. Nothing for the
    /// other precisions, whose records are made where they were.
    pub fn record_split(&self, record: &mut Value) {
        if self.precision == Precision::Split {
            record["split_precision"] = SPLIT_DESCRIPTION.into();
            record["half_plan"] = self.plan.record();
        }
    }
}
/// Whether a float32 convolution of kernel `k` is computed as this port's matrix product
/// (`conv3d_matmul`) and not by one of Burn's convolutions: every one with `matmul`; the
/// 1x1x1 ones with `implicit-gemm` (Burn's implicit GEMM is asked for the 3x3x3 only, see
/// `ConvChoice`); and the 1x1x1 ones with `auto` on a device whose tensor cores take TF32.
/// There Burn's convolution autotuner would hand a 1x1x1 convolution to its matmul
/// autotuner (`burn-cubecl/src/kernel/conv/im2col.rs`), and that one may keep a kernel that
/// reads memory it did not fill and returns wrong values (`product`), which no check
/// before the run can rule out.
pub fn by_matrix_product<B: ConvBackend>(conv: ConvChoice, k: usize, device: &B::Device) -> bool {
    match conv {
        ConvChoice::Matmul => true,
        ConvChoice::ImplicitGemm => k == 1,
        ConvChoice::Auto => k == 1 && B::tensor_cores_take_tf32(device),
        ConvChoice::Direct => false,
    }
}
enum Weight<B: Backend> {
    /// `[O,C,k,k,k]`, for Burn's convolutions.
    Burn(Tensor<B, 5>),
    /// `[k*k*k*C, O]`, for `conv3d_matmul`; in half, the 1x1x1 convolutions' `[C, O]`.
    Matrix(Tensor<B, 2>),
    /// `[O,3,3,3,C]` in float16, for `tensor_core_conv3d`: cast once, here.
    Half(Tensor<B, 5>),
    /// `[O,3,3,3,C]` twice in float16, for `--precision split`: the weights' float16 head
    /// and their remainder times 2^11 (`split::host_parts`), taken apart once, here.
    Split {
        head: Tensor<B, 5>,
        tail: Tensor<B, 5>,
    },
}
/// One convolution of a model, 3x3x3 (padding 1) or 1x1x1, with its weights on the device
/// in the form its precision and kernel read them.
pub struct Conv<B: Backend> {
    weight: Weight<B>,
    b: Option<Tensor<B, 1>>,
    stride: [usize; 3],
    k: usize,
}
impl<B: ConvBackend> Conv<B> {
    /// A convolution of kernel `k` (3 with padding 1, or 1) from `input` to `out`
    /// channels, its weights `[out, input, k, k, k]` taken from `s` as `NAME.weight` (and
    /// `NAME.bias` with `bias`), laid out for the precision and kernel `maker` names.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        s: &mut impl WeightSource,
        maker: &Maker<B>,
        name: &str,
        input: usize,
        out: usize,
        k: usize,
        stride: [usize; 3],
        bias: bool,
    ) -> Result<Self> {
        let shape = [out, input, k, k, k];
        let values = s.take(&format!("{name}.weight"), &shape)?;
        let as_matrix = by_matrix_product::<B>(maker.conv, k, maker.device);
        let weight = if maker.precision == Precision::Half && k == 3 {
            Weight::Half(
                tensor(
                    weight_channels_last(&values, out, input, k),
                    [out, k, k, k, input],
                    maker.device,
                )
                .cast(FloatDType::F16),
            )
        } else if maker.precision == Precision::Split && k == 3 {
            // Each part is a float32 value float16 holds exactly, so the cast changes
            // nothing however the device rounds.
            let (head, tail) =
                crate::split::host_parts(&weight_channels_last(&values, out, input, k))
                    .with_context(|| format!("the weights {name}.weight"))?;
            let part = |values: Vec<f32>| {
                tensor(values, [out, k, k, k, input], maker.device).cast(FloatDType::F16)
            };
            Weight::Split {
                head: part(head),
                tail: part(tail),
            }
        } else if as_matrix || maker.precision != Precision::Float32 {
            Weight::Matrix(tensor(
                weight_matrix(&values, out, input, k),
                [k * k * k * input, out],
                maker.device,
            ))
        } else {
            Weight::Burn(tensor(values, shape, maker.device))
        };
        Ok(Self {
            weight,
            b: if bias {
                Some(tensor(
                    s.take(&format!("{name}.bias"), &[out])?,
                    [out],
                    maker.device,
                ))
            } else {
                None
            },
            stride,
            k,
        })
    }
    pub fn forward(&self, x: Tensor<B, 5>, convolution: &Convolution<B>) -> Result<Tensor<B, 5>> {
        match &self.weight {
            Weight::Burn(weight) => B::burn_conv3d(
                convolution.choice,
                x,
                weight.clone(),
                self.b.clone(),
                ConvOptions::new(self.stride, [self.k / 2; 3], [1; 3], 1),
            ),
            Weight::Matrix(matrix) => conv3d_matmul(
                x,
                matrix.clone(),
                self.b.clone(),
                self.k,
                self.stride,
                &convolution.gathers,
                &convolution.product,
            ),
            Weight::Half(_) | Weight::Split { .. } => {
                bail!("a float16 convolution in the float32 network")
            }
        }
    }
    /// The convolution of the half network: `x` is `[B,D,H,W,C]` and the result is
    /// float32. A 3x3x3 convolution casts `x` to float16, unless the fused GroupNorm has
    /// already written it so, and runs on the tensor cores as the kernel the plan names for
    /// its layer; a 1x1x1 convolution is Burn's float32 matrix product, one row a position.
    pub fn forward_last(
        &self,
        x: Tensor<B, 5>,
        convolution: &Convolution<B>,
    ) -> Result<Tensor<B, 5>> {
        let plan = &convolution.plan;
        match &self.weight {
            // No 3x3x3 convolution of the model has a bias.
            Weight::Half(weight) if self.b.is_none() => {
                let [out, _, _, _, channels] = weight.dims();
                let [_, d, h, w, _] = x.dims();
                let spec = plan
                    .kernel(channels, out, self.stride, [d, h, w])
                    .copied()
                    .unwrap_or_default();
                B::tensor_core_conv3d_as(
                    x.cast(FloatDType::F16),
                    weight.clone(),
                    self.stride,
                    &spec,
                )
            }
            // Split, from a float32 tensor: taken apart here (a model's own input, and any
            // input GroupNorm's kernels did not take apart themselves).
            Weight::Split { .. } if self.b.is_none() => {
                let (head, tail) = B::split_parts(x)?;
                self.forward_parts(head, tail, convolution)
            }
            Weight::Matrix(matrix) if self.k == 1 && self.stride == [1; 3] => {
                conv1x1_last(x, matrix.clone(), self.b.clone(), &convolution.product)
            }
            _ => bail!("the half network has 3x3x3 convolutions without bias and 1x1x1 ones"),
        }
    }
    /// The 3x3x3 convolution of the split network, from the input's two float16 parts
    /// `[B,D,H,W,C]` (`head`, and `tail`: the remainder times 2^11): three launches of the
    /// tensor-core convolution, each as the kernel the plan names for the layer, and one
    /// float32 pass that adds them,
    /// `conv(xh, wh) + (conv(xt, wh) + conv(xh, wt)) * 2^-11`. The product of the two
    /// remainders is left out. The result is float32.
    pub fn forward_parts(
        &self,
        head: Tensor<B, 5>,
        tail: Tensor<B, 5>,
        convolution: &Convolution<B>,
    ) -> Result<Tensor<B, 5>> {
        let Weight::Split {
            head: weight_head,
            tail: weight_tail,
        } = &self.weight
        else {
            bail!("a convolution of float16 parts outside the split network");
        };
        ensure!(
            self.b.is_none(),
            "no 3x3x3 convolution of the model has a bias"
        );
        let [out, _, _, _, channels] = weight_head.dims();
        let [_, d, h, w, _] = head.dims();
        let spec = convolution
            .plan
            .kernel(channels, out, self.stride, [d, h, w])
            .copied()
            .unwrap_or_default();
        let launch = |x: Tensor<B, 5>, w: &Tensor<B, 5>| {
            B::tensor_core_conv3d_as(x, w.clone(), self.stride, &spec)
        };
        let main = launch(head.clone(), weight_head)?;
        let first = launch(tail, weight_head)?;
        let second = launch(head, weight_tail)?;
        B::split_sum(main, first, second)
    }
}
/// One GroupNorm of a model, followed by SiLU.
pub struct Norm<B: Backend> {
    w: Tensor<B, 5>,
    b: Tensor<B, 5>,
    groups: usize,
}
impl<B: ConvBackend> Norm<B> {
    /// A GroupNorm of `groups` groups over `channels` channels, its scale and shift
    /// taken from `s` as `NAME.weight` and `NAME.bias`.
    pub fn new(
        s: &mut impl WeightSource,
        device: &B::Device,
        name: &str,
        channels: usize,
        groups: usize,
    ) -> Result<Self> {
        ensure!(
            groups > 0 && channels.is_multiple_of(groups),
            "GroupNorm {name}: {groups} groups do not divide {channels} channels"
        );
        let shape = [1, channels, 1, 1, 1];
        Ok(Self {
            w: tensor(
                s.take(&format!("{name}.weight"), &[channels])?,
                shape,
                device,
            ),
            b: tensor(s.take(&format!("{name}.bias"), &[channels])?, shape, device),
            groups,
        })
    }
    pub fn forward(&self, x: Tensor<B, 5>) -> Tensor<B, 5> {
        group_norm_silu(x, self.groups, self.w.clone(), self.b.clone())
    }
    /// GroupNorm with SiLU of the half network, by the kernels the plan names. `half` says
    /// that a 3x3x3 convolution follows: the fused kernels then write float16; Burn's
    /// operations write float32 and leave the cast to the convolution.
    pub fn forward_last(
        &self,
        x: Tensor<B, 5>,
        plan: &HalfPlan,
        half: bool,
    ) -> Result<Tensor<B, 5>> {
        let channels = x.dims()[4];
        match plan.norm {
            NormKind::Operations => {
                let shape = [1, 1, 1, 1, channels];
                Ok(group_norm_silu_last(
                    x,
                    self.groups,
                    self.w.clone().reshape(shape),
                    self.b.clone().reshape(shape),
                ))
            }
            NormKind::Fused => B::group_norm_silu_fused(
                x,
                self.groups,
                self.w.clone().reshape([channels]),
                self.b.clone().reshape([channels]),
                half,
            ),
        }
    }
    /// GroupNorm with SiLU of the split network before a 3x3x3 convolution: the float32
    /// result as its two float16 parts (`split`). The fused kernels write them in their
    /// last pass; Burn's operations give the float32 tensor, which is then taken apart.
    pub fn forward_parts(
        &self,
        x: Tensor<B, 5>,
        plan: &HalfPlan,
    ) -> Result<(Tensor<B, 5>, Tensor<B, 5>)> {
        let channels = x.dims()[4];
        match plan.norm {
            NormKind::Operations => B::split_parts(self.forward_last(x, plan, false)?),
            NormKind::Fused => B::group_norm_silu_split(
                x,
                self.groups,
                self.w.clone().reshape([channels]),
                self.b.clone().reshape([channels]),
            ),
        }
    }
}
/// GroupNorm with SiLU and the convolution after it, in the half and the split network.
/// Before a 3x3x3 convolution the norm hands on what the convolution multiplies: in half
/// a float16 tensor (the fused kernels) or a float32 one the convolution casts; in split
/// the two float16 parts. Before a 1x1x1 convolution it hands on float32.
pub fn normed<B: ConvBackend>(
    norm: &Norm<B>,
    conv: &Conv<B>,
    x: Tensor<B, 5>,
    convolution: &Convolution<B>,
) -> Result<Tensor<B, 5>> {
    let plan = &convolution.plan;
    if convolution.precision == Precision::Split && conv.k == 3 {
        let (head, tail) = norm.forward_parts(x, plan)?;
        return conv.forward_parts(head, tail, convolution);
    }
    conv.forward_last(norm.forward_last(x, plan, conv.k == 3)?, convolution)
}
