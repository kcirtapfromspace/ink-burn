# burn-kernels

Kernels for models of 3D convolutions on Burn 0.21.0 (CubeCL 0.10.0, cubek 0.2.0), inference
only. They were written for the ink model, where stock Burn on CUDA ran 18 times slower than
LibTorch, and are that model's code moved here, the kernels unchanged: another model of ours
declares its layers and builds its forward pass from the same pieces.

Backends, one cargo feature each: `cpu` (Burn's ndarray backend), `metal` (wgpu on Metal),
`cuda` (CubeCL's CUDA backend; `CUDARC_CUDA_VERSION=12080` or `12060` picks the bindings).

## What it gives

| Module | What |
|---|---|
| `backend` | The backends by name, their devices, the tune cache: `backend::run(name, tune_cache, job)` runs a `Job` generic over the backend. |
| `conv` | `ConvBackend` (what a backend must have), `Precision` (`float32`, `half`, `split`), `ConvChoice` (`auto`, `direct`, `implicit-gemm`, `matmul`), `KernelSpec` and `Tiling` (the kernel a 3x3x3 convolution is launched as on the tensor cores), `conv3d_matmul`, `conv1x1_last`. |
| `ops` | What a forward pass calls: `Conv`, `Norm`, `normed`, `upsample_to`, `upsample_to_last`, `group_norm_silu`, `group_norm_silu_last`; `Convolution` (how a network computes: kernel, precision, plan, product kernel); `WeightSource` (where weights come from). |
| `product` | The float32 matrix product behind `matmul` and the 1x1x1 convolutions: Burn's own choice where that is a float32 product, one float32 kernel by name on cards whose tensor cores take TF32 (SM 8.0 and later). |
| `norm`, `resize`, `split` | The CubeCL kernels: GroupNorm with SiLU fused, trilinear upsampling in one launch, the two float16 parts of a float32 tensor and their sum. Reached through `ConvBackend`. |
| `layers` | `Model` (what a model declares), `Layer`, `Norm`, `HalfPlan` (which kernel each layer runs as; read from and written to a plan file), `search` (times kernels on each layer and searches tilings), `norms`. |
| `plan` | `plan(model, options)`: a plan file for a model on the device at hand. |
| `selfcheck` | `run(settings, device, batch, model)`: before the first forward pass, every path the model will use, at the model's shapes, against a result computed another way. An error names the kernel that computes wrong values. |

## The interface, with the small model as the example

`examples/small_net.rs` is a whole model in one file: four 3x3x3 convolutions (one strided,
one called twice), GroupNorm with SiLU, one upsampling, a 1x1x1 head, a sigmoid;
`[B,3,12,40,40]` in, `[B,12,40,40]` out. What it writes is what any model writes.

**1. The declaration.** For each 3x3x3 convolution a name, channels in and out, stride, the
input's depth, height and width, and how many times a forward pass calls it; for each
GroupNorm its channels, groups, size, and how many times it runs before a 3x3x3
convolution and before a 1x1x1 one; the 1x1x1 convolutions and the upsamplings.

```rust
const LAYERS: [Layer; 4] = [
    layer("first", 3, 40, [1, 1, 1], [12, 40, 40], 1),
    layer("down", 40, 72, [2, 2, 2], [12, 40, 40], 1),
    layer("deep", 72, 72, [1, 1, 1], [6, 20, 20], 2),
    layer("last", 72, 40, [1, 1, 1], [12, 40, 40], 1),
];
const NORMS: [Norm; 3] = [
    norm("full", 40, 5, [12, 40, 40], 1, 1),
    norm("small", 72, 9, [6, 20, 20], 2, 0),
    norm("up", 72, 9, [12, 40, 40], 1, 0),
];
fn declared() -> Model {
    Model {
        name: "small_net".into(),            // the `tool` of the records: "small_net plan"
        layers: LAYERS.to_vec(),
        norms: NORMS.to_vec(),
        others: vec![
            Other::Upsampling(Upsampling { channels: 72, from: [6, 20, 20], to: [12, 40, 40] }),
            Other::Pointwise(Pointwise { name: "head".into(), channels: 40, out: 1,
                                         input: [12, 40, 40], bias: true }),
        ],
    }
}
```

**2. The weights.** `impl WeightSource` hands out each tensor once by name and shape
(`NAME.weight` `[out, in, k, k, k]`, `NAME.bias`; a norm's `NAME.weight` and `NAME.bias`
of `[channels]`). The example makes them from a pseudo-random stream; the ink program reads
a checkpoint.

**3. The layers and how they compute.**

```rust
let settings = Convolution::<B>::new(&device, ConvChoice::Auto, precision)?.with_plan(plan)?;
let maker = Maker { device: &device, conv: settings.choice, precision: settings.precision };
let first = Conv::new(&mut weights, &maker, "first", 3, 40, 3, [1; 3], false)?;
let norm = Norm::new(&mut weights, &device, "down.norm", 40, 5)?;
let down = Conv::new(&mut weights, &maker, "down.conv", 40, 72, 3, [2; 3], false)?;
```

**4. Two forward passes.** Float32 keeps tensors `[B,C,D,H,W]`; half and split keep them
channels last, `[B,D,H,W,C]`, and take their input so from the host (a permuted tensor is
refused by the split kernels).

```rust
// float32
let a = first.forward(x, &settings)?;
let y = down.forward(norm.forward(a.clone()), &settings)?;
let y = upsample_to(y, [12, 40, 40])?;
// half and split
let a = first.forward_last(x_last, &settings)?;
let y = normed(&norm, &down, a.clone(), &settings)?;   // float16, or two float16 parts
let y = match settings.plan.upsample {
    UpsampleKind::Operations => upsample_to_last(y, [12, 40, 40])?,
    _ => B::upsample_fused(y, [12, 40, 40])?,
};
```

**5. The check, the plan, the run.**

```rust
selfcheck::run(&settings, &device, batch, &declared())?;          // before the first pass
plan::plan(&declared(), &PlanOptions { backend: "cuda".into(), out: "plan.json".into(),
                                       ..PlanOptions::default() })?;
let (plan, file) = HalfPlan::from_file(&LAYERS, "plan.json")?;     // norm, upsample, kernels
```

The search runs each kernel in a process of its own, so that a kernel that brings the
device down costs one line: it starts the program itself again with `layers-eval` as its
first argument. A program that calls `plan::plan` or `layers::search` hands that call on:

```rust
if arguments.first().is_some_and(|a| a == "layers-eval") {
    return layers::evaluate_command(&declared(), &arguments[1..]);
}
```

Run the example: `cargo run --release --example small_net --features cpu,metal` (or
`cpu,cuda`), with `[--backend metal|cuda] [--out DIR] [--tune-cache DIR] [--budget-seconds 10]
[--passes 5] [--batch-size 1] [--conv auto|direct|implicit-gemm|matmul]`. It runs the model
in float32 on the CPU (the reference), then on the GPU backend in float32, split and half,
split and half once with cubek's own tilings and once by a plan the search writes; it
prints each run's difference from the reference and the seconds a pass takes, and exits 1
if a bound does not hold (float32 and split: greatest difference 0.002 after the sigmoid, r
0.9999; half: 0.02; the plan's output the default kernels' in every bit).
`tests/small_net.rs` is the same program as a test.

On a CUDA card whose tensor cores take TF32 (SM 8.0 and later) float32 by Burn's own choice
(`--conv auto`) multiplies the 3x3x3 convolutions in TF32; the self-check records it
(`float32_arithmetic`), and the float32 kernel there is `--conv matmul`.

## A plan file

JSON with `norm` (`ops` or `fused`), `upsample` (`ops`, `fused` or `up-first`) and `kernels`,
a kernel for each layer by name (`loading/kind` or `loading/kind/tMxNxK/pMxNxK/sMxN...`, see
`conv::KernelSpec`). It is what `HalfPlan::record()` writes and what stands as `half_plan`
in a run's record; other fields beside the three are ignored. A plan belongs to a model, a
device and a batch size: a kernel the device cannot launch is an error when the self-check
runs, never another kernel.

## What is supported, and what is not

Supported today:

- **3x3x3 convolution, padding 1, one group, dilation 1**, strides 1 and 2 along each
  axis tested (the code takes any), in three precisions: `float32` (Burn's autotuner, its
  direct loop, its implicit GEMM, or `matmul`: im2col and a float32 product; with or
  without a bias); `half` (float16 operands, float32 sums, on the tensor cores; no bias);
  `split` (three of half's on float16 parts of the float32 operands, about 22 bits; no
  bias). `half` and `split` need a GPU backend.
- **1x1x1 convolution, stride 1**, with or without a bias: a float32 matrix product.
- **GroupNorm (population variance, epsilon 1e-5) followed by SiLU**, any group count that
  divides the channels: Burn's operations, or fused kernels (GPU backends).
- **Trilinear upsampling, `align_corners=false`, each axis kept or doubled**: Burn's
  operations, or one fused kernel (GPU backends).
- 5-D tensors, `[B,C,D,H,W]` in float32 and `[B,D,H,W,C]` in half and split. Batch sizes
  from 1.

Not built (what can be asked for is refused, but for the first):

- any other kernel size (5x5x5, 3x3x1, 1x3x3): half, split and `matmul` refuse it; in
  float32 `Conv` would hand an odd size to Burn's own convolution with padding k/2, which
  nothing here checks or tests. Other padding, dilation, groups, transposed and 2D
  convolution have no way in;
- a 3x3x3 convolution with a bias in `half` or `split`; a strided 1x1x1 convolution;
- GroupNorm without SiLU, another epsilon, other norms (batch, layer, instance), other
  activations as fused kernels (Burn's own operations remain usable beside these);
- upsampling by any factor but two, nearest-neighbour or `align_corners=true`; pooling;
- a 3x3x3 convolution in float32 on channels-last tensors: a model has two passes;
- training: no gradients.

Limits that hold today and are not checked everywhere:

- On Metal Burn's implicit GEMM refuses a product of 32 or fewer rows or columns: a 3x3x3
  convolution in `half` or `split` needs more than 32 output channels and more than 32
  output positions there. Metal launches none of the fixed tilings (it has no 16-deep
  fragment), so a plan found there keeps cubek's own tiling for every layer.
- The search proposes tilings only for layers whose output channels are a multiple of 8
  (fragments 16, 8 or 32 wide); any other layer keeps the default kernel.
- A plan finds a layer's kernel by its channels, its stride and the size of its input, not
  by its name: two layers equal in all of these both run as the first one's kernel.
- Layer and norm names are `&'static str`.
- The self-check's exact test operands for `split` need 27 x channels x 64 below 2^24:
  at most 9,709 input channels.

## What is still the ink model's

- `conv::IM2COL_LIMIT` (2^26 values a piece of the `matmul` convolution) and the search's
  bounds (`layers`: the fragment sizes, at most 128 columns a cube and 16 results a plane)
  were chosen on the ink model's layers, the search's on a Tesla T4.
- The self-check's tolerances were measured on sums of up to 17,280 products.
- `UpsampleKind::UpFirst` is the order of the ink decoder's 1x1x1 convolution and its
  upsampling; a model without such a pair takes it as `fused`.
- Record keys say `window` (`calls_a_window`, `before_3x3x3_a_window`): they are the ink
  program's records and were not renamed.
- The tests run the operators at the ink model's channel counts and sizes.
