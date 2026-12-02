//! The float32 matrix product behind the `matmul` convolution and the 1x1x1 convolutions,
//! and the choice of the kernel that computes it.
//!
//! Burn 0.21's `Tensor::matmul` on its CubeCL backends hands the product to an autotuner
//! (`burn-cubecl/src/kernel/matmul/tune/base.rs`): it times cubek's kernels and keeps the
//! fastest for each class of shapes. Its candidates are a naive kernel, four "unit" kernels
//! that multiply and add in float32 registers, four matrix-vector kernels, and twenty
//! "accelerated" kernels built on the tensor cores (cooperative matrices, `cmma`, or the
//! hand-laid-out `mma.sync`, `mma`). For float32 operands cubek stages the accelerated
//! kernels' operands as TF32 wherever the device has that type
//! (`cubek-matmul/src/definition/blueprint.rs`, `adjust_dtypes`), and CubeCL lists
//! tensor-core instructions for TF32 from SM 8.0 (`cubecl-cpp/src/cuda/mma/`). On SM 7.5
//! (a Tesla T4) every accelerated kernel is refused before it is launched and the tuner is
//! left with the float32 ones. On a card of SM 8.0 or later the accelerated kernels are the
//! tuner's first batch, and two things follow, both measured on an A10G
//! (18 Nov 2026; `docs/results.md`, "The float32 product on TF32 cards"):
//!
//! - what the tuner keeps is not a float32 product: twelve of the fourteen kernels that
//!   launch there round the operands to TF32 (the product is then about 3e-4 of its
//!   greatest value off), two cut them to it (8e-4);
//! - those two, `matmul_specialized_cyclic_cmma` and `matmul_specialized_cyclic_mma`, read
//!   memory they did not fill, for some depths of the product (32, 96, 288, 352 and 2592
//!   values of those tried; the model the fault was met on has 96 and 2592). What they add
//!   to the product is whatever earlier kernels of the process left there: nothing in a
//!   fresh process, the remains of earlier operands in a running one. The tuner keeps them
//!   for many of that model's products (they are among the fastest), and at one 2592 values
//!   deep the `matmul` convolution then came out wrong by a third of its greatest value. No
//!   check made before a run can rule such a kernel out: it may be right when checked.
//!
//! So on a device whose tensor cores take TF32 this port does not ask Burn's tuner for a
//! float32 product at all: it launches one float32 unit kernel by name (`FLOAT32_KERNEL`),
//! the way round four forced the kernels of the half convolutions. Everywhere else Burn's
//! own choice stays (on Metal its cooperative matrices are float32 and the two kernels
//! above do not compile; on SM 7.5 they are refused).
//!
//! This module names every candidate so that a product can be asked for by kernel
//! (`ConvBackend::product_as`), says which kernel this port's products use on a device
//! (`ProductKernel`), and has the command that measures them (`products`).
use crate::{backend, conv::ConvBackend, split_mix};
use anyhow::{Result, anyhow, bail, ensure};
use burn_tensor::{Tensor, TensorData};
use serde_json::{Value, json};
use std::{io::Write, path::PathBuf, time::Instant};

/// The cubek kernel this port's float32 products are launched as where Burn's tuner cannot
/// be left to choose: a unit kernel, which multiplies and adds in float32 registers and
/// uses no tensor core. Of cubek's four unit kernels it is the fastest over a window on an A10G
/// (`burn-job-6/README.md`); the four give the same values to the bit.
pub const FLOAT32_KERNEL: &str = "matmul_simple_unit_max_tile_size";

/// Which kernel computes a float32 matrix product of this port.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProductKernel {
    /// Burn's own choice (`Tensor::matmul`): on the CPU backend its one product; on Metal
    /// and CUDA its autotuner among cubek's kernels.
    Tuned,
    /// One cubek kernel, named as cubek names it (`cubek::matmul::launch::Strategy`).
    Named(String),
}
impl ProductKernel {
    pub fn name(&self) -> &str {
        match self {
            Self::Tuned => "tuned",
            Self::Named(name) => name,
        }
    }
    /// The kernel the environment variable `variable` names, if it is set: a program's
    /// test hook. `tuned` hands the float32 products back to Burn's autotuner (as they
    /// were before the fault was found), any other value names the cubek kernel to use.
    /// For tests of the self-check only; a record made with it says so (`record`).
    pub fn from_hook(variable: &str) -> Option<Self> {
        let value = std::env::var(variable).ok()?;
        Some(match value.as_str() {
            "tuned" => Self::Tuned,
            name => Self::Named(name.to_string()),
        })
    }
    /// What a record says of it; `hook` is the environment variable that set it, if a
    /// test hook did.
    pub fn record(&self, hook: Option<&str>) -> Value {
        let text = match self {
            Self::Tuned => "Burn's matmul (its autotuner chooses the kernel)".to_string(),
            Self::Named(name) => format!("cubek {name}, forced"),
        };
        match hook {
            Some(hook) => format!("{text}; set by the test hook {hook}").into(),
            None => text.into(),
        }
    }
}

/// `lhs [M,K]` times `rhs [K,N]` by `kernel`.
pub fn product<B: ConvBackend>(
    lhs: Tensor<B, 2>,
    rhs: Tensor<B, 2>,
    kernel: &ProductKernel,
) -> Result<Tensor<B, 2>> {
    match kernel {
        ProductKernel::Tuned => Ok(lhs.matmul(rhs)),
        ProductKernel::Named(name) => B::product_as(name, lhs, rhs),
    }
}

/// Every candidate of Burn 0.21's matmul autotuner, in its order
/// (`burn-cubecl-0.21.0/src/kernel/matmul/tune/base.rs`), as cubek strategies. Their
/// `to_string()` is the name the tuner knows them by and the name they have here.
#[cfg(any(feature = "metal", feature = "cuda"))]
pub(crate) fn strategies() -> Vec<cubek::matmul::launch::Strategy> {
    use cubek::matmul::{
        components::tile::TileMatmulKind::{Cmma, Mma},
        launch::Strategy,
        routines::{
            BlueprintStrategy::Inferred, TileSizeSelection, double_buffering::DoubleBufferingArgs,
            double_unit::DoubleUnitSelectionArgs, ordered_double_buffering::OrderedSelectionArgs,
            simple::SimpleArgs, simple_unit::SimpleUnitSelectionArgs,
        },
    };
    let mut all = vec![
        Strategy::Naive,
        Strategy::DoubleVecMat(Inferred(().into())),
        Strategy::SimpleVecMat(Inferred(().into())),
        Strategy::GemvPlaneParallel(Inferred(Default::default())),
        Strategy::GemvUnitPerpendicular(Inferred(Default::default())),
    ];
    for tile_size in [
        TileSizeSelection::MaxTileSize,
        TileSizeSelection::MinTileSize,
    ] {
        all.push(Strategy::SimpleUnit(Inferred(SimpleUnitSelectionArgs {
            tile_size,
        })));
        all.push(Strategy::DoubleUnit(Inferred(DoubleUnitSelectionArgs {
            tile_size,
        })));
    }
    let simple = |tile_matmul, multi_rows| {
        Inferred(SimpleArgs {
            multi_rows,
            tile_matmul,
        })
    };
    let ordered = |tile_matmul, row_count| {
        Inferred(OrderedSelectionArgs {
            partition_k: Some(2),
            row_count: Some(row_count),
            rows_per_plane: Some(2),
            tile_matmul,
        })
    };
    let double = |tile_matmul, specialized| {
        Inferred(DoubleBufferingArgs {
            specialized,
            tile_matmul,
        })
    };
    all.extend([
        Strategy::SimpleCyclicCmma(simple(Cmma, false)),
        Strategy::SimpleCyclicMma(simple(Mma, false)),
        Strategy::SimpleCyclicCmma(simple(Cmma, true)),
        Strategy::SimpleCyclicMma(simple(Mma, true)),
        Strategy::OrderedDoubleCmma(ordered(Cmma, 4)),
        Strategy::OrderedDoubleMma(ordered(Mma, 4)),
        Strategy::OrderedDoubleCmma(ordered(Cmma, 8)),
        Strategy::OrderedDoubleMma(ordered(Mma, 8)),
        Strategy::DoubleCyclicCmma(double(Cmma, false)),
        Strategy::DoubleCyclicMma(double(Mma, false)),
        Strategy::DoubleCyclicCmma(double(Cmma, true)),
        Strategy::DoubleCyclicMma(double(Mma, true)),
        Strategy::SpecializedCyclicCmma(Inferred(().into())),
        Strategy::SpecializedCyclicMma(Inferred(().into())),
        Strategy::SimpleTmaCmma(Inferred(SimpleArgs {
            multi_rows: false,
            tile_matmul: Cmma,
        })),
        Strategy::SimpleTmaMma(Inferred(SimpleArgs {
            multi_rows: false,
            tile_matmul: Mma,
        })),
        Strategy::SimpleTmaCmma(Inferred(SimpleArgs {
            multi_rows: true,
            tile_matmul: Cmma,
        })),
        Strategy::SimpleTmaMma(Inferred(SimpleArgs {
            multi_rows: true,
            tile_matmul: Mma,
        })),
        Strategy::SpecializedTmaCmma(Inferred(().into())),
        Strategy::SpecializedTmaMma(Inferred(().into())),
    ]);
    all
}

/// The names of `strategies()`.
#[cfg(any(feature = "metal", feature = "cuda"))]
pub(crate) fn kernel_names() -> Vec<String> {
    strategies().iter().map(|s| s.to_string()).collect()
}

/// A float32 product launched as the cubek kernel `name`, the way `burn-cubecl` launches
/// its tuner's candidates (`kernel/matmul/base.rs`, `launch_matmul`). A kernel the device
/// cannot launch is an error, never another kernel.
#[cfg(any(feature = "metal", feature = "cuda"))]
pub(crate) fn launch<R: burn_cubecl::CubeRuntime>(
    name: &str,
    lhs: burn_cubecl::tensor::CubeTensor<R>,
    rhs: burn_cubecl::tensor::CubeTensor<R>,
) -> Result<burn_cubecl::tensor::CubeTensor<R>> {
    use burn_cubecl::kernel::matmul::init_matmul_output;
    use burn_tensor::DType;
    use cubek::{
        matmul::{
            definition::{MatmulElems, MatmulGlobalElems},
            launch::launch_ref,
        },
        std::InputBinding,
    };
    let Some(strategy) = strategies().into_iter().find(|s| s.to_string() == name) else {
        bail!("no matrix-product kernel is named {name}");
    };
    ensure!(
        lhs.dtype == DType::F32 && rhs.dtype == DType::F32,
        "matrix product by kernel: float32 operands expected, got {:?} and {:?}",
        lhs.dtype,
        rhs.dtype
    );
    let out = init_matmul_output(&lhs, &rhs, DType::F32);
    let client = lhs.client.clone();
    let mut dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
        lhs: lhs.dtype.into(),
        rhs: rhs.dtype.into(),
        out: DType::F32.into(),
    });
    let (lhs_type, rhs_type) = (lhs.dtype.into(), rhs.dtype.into());
    launch_ref(
        &strategy,
        &client,
        InputBinding::new(lhs.binding(), lhs_type),
        InputBinding::new(rhs.binding(), rhs_type),
        out.clone().binding(),
        &mut dtypes,
    )
    .map_err(|e| anyhow!("the matrix-product kernel {name} cannot run here: {e:?}"))?;
    Ok(out)
}

/// Whether cubek's tensor-core kernels would compute a float32 product of this device in
/// TF32: the device has the type (cubek then stages float32 operands as TF32) and lists a
/// tensor-core instruction for it.
#[cfg(any(feature = "metal", feature = "cuda"))]
pub(crate) fn tensor_cores_take_tf32<R: burn_cubecl::CubeRuntime>(device: &R::Device) -> bool {
    use burn_cubecl::cubecl::ir::{ElemType, FloatKind, StorageType};
    let client = R::client(device);
    let properties = client.properties();
    let tf32 = StorageType::Scalar(ElemType::Float(FloatKind::TF32));
    let listed = |set: &std::collections::BTreeSet<burn_cubecl::cubecl::features::MmaConfig>| {
        set.iter().any(|c| c.a_type == tf32 || c.b_type == tf32)
    };
    properties.supports_type(tf32)
        && (listed(&properties.features.matmul.cmma) || listed(&properties.features.matmul.mma))
}

/// The rows behind a guarded operand (`ProductOptions::guard`) and the value they hold.
pub const GUARD_ROWS: usize = 64;
pub const GUARD_VALUE: f32 = 1000.0;

/// Deterministic values in -1..1.
pub fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| (split_mix(&mut state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        .collect()
}

/// The operands of a test product: `lhs [M,K]` and `rhs [K,N]`, row-major.
pub(crate) fn operands(pattern: &str, [m, k, n]: [usize; 3], seed: u64) -> Result<[Vec<f32>; 2]> {
    Ok(match pattern {
        // Values of order one whose products add up to order one.
        "noise" => {
            let spread = 3.0 / (k as f32).sqrt();
            [
                noise(m * k, seed),
                noise(k * n, seed + 1).iter().map(|v| v * spread).collect(),
            ]
        }
        // Small whole numbers: every operand, product and sum is exact in float32 and in
        // TF32 alike (operands below 8, sums below 2^24 for K up to 340,000).
        "integers" => [
            (0..m * k)
                .map(|i| ((i / k + 3 * (i % k)) % 7) as f32)
                .collect(),
            (0..k * n)
                .map(|i| ((2 * (i / n) + i % n) % 5) as f32)
                .collect(),
        ],
        "ones" => [vec![1.0; m * k], vec![1.0; k * n]],
        _ => bail!("pattern must be noise, integers or ones"),
    })
}

/// Rows of the product computed on the host in float64, for the rows `rows`.
pub(crate) fn host_rows(
    lhs: &[f32],
    rhs: &[f32],
    [_, k, n]: [usize; 3],
    rows: &[usize],
) -> Vec<f64> {
    let mut out = vec![0f64; rows.len() * n];
    for (slot, &row) in rows.iter().enumerate() {
        let sums = &mut out[slot * n..][..n];
        for (j, &a) in lhs[row * k..][..k].iter().enumerate() {
            let a = f64::from(a);
            for (sum, &b) in sums.iter_mut().zip(&rhs[j * n..][..n]) {
                *sum += a * f64::from(b);
            }
        }
    }
    out
}

/// The rows a product is checked at on the host: all of them when the product is small,
/// else the first and last 64 and pseudo-random ones between.
pub(crate) fn sampled_rows([m, k, n]: [usize; 3], seed: u64) -> Vec<usize> {
    if m * k * n <= 1 << 27 || m <= 384 {
        return (0..m).collect();
    }
    let mut rows: Vec<usize> = (0..64).chain(m - 64..m).collect();
    let mut state = seed;
    while rows.len() < 384 {
        let row = (split_mix(&mut state) % m as u64) as usize;
        if !rows.contains(&row) {
            rows.push(row);
        }
    }
    rows.sort_unstable();
    rows
}

#[derive(Clone, Debug)]
pub struct ProductOptions {
    pub backend: String,
    pub tune_cache: Option<PathBuf>,
    /// Rows, depth, columns of each product to measure.
    pub shapes: Vec<(String, [usize; 3])>,
    /// `tuned`, or kernels by cubek's names; `all` for every candidate of Burn's tuner.
    pub kernels: Vec<String>,
    pub pattern: String,
    /// Timings of each kernel (each eight calls and a wait); 0 for none.
    pub repeat: usize,
    /// Also gather the left operand through `Tensor::select` from a shuffled copy, as the
    /// `matmul` convolution builds its matrix, and compare it with the host's gather.
    pub gather: bool,
    /// How many wrong values to print for each kernel.
    pub show: usize,
    /// With `all`: leave out the candidates up to and including this one (what a run that
    /// ended on a failing kernel has already measured).
    pub after: Option<String>,
    /// After each kernel, read both operands and a bystander tensor back and count the
    /// values that are no longer what the host sent.
    pub intact: bool,
    /// With `all`: candidates to leave out by name (those known to fail on the device).
    pub except: Vec<String>,
    /// Go on in the same process after a kernel that failed once launched (the default is
    /// to end with status 3).
    pub go_on: bool,
    /// Make each operand the first rows of a longer tensor whose further `GUARD_ROWS` rows
    /// hold `GUARD_VALUE`, so that reading past an operand's end shows in the product.
    pub guard: bool,
}
impl Default for ProductOptions {
    fn default() -> Self {
        Self {
            backend: "cuda".into(),
            tune_cache: None,
            shapes: Vec::new(),
            kernels: Vec::new(),
            pattern: "noise".into(),
            repeat: 0,
            gather: false,
            show: 4,
            after: None,
            intact: false,
            except: Vec::new(),
            go_on: false,
            guard: false,
        }
    }
}

fn read<B: ConvBackend>(t: Tensor<B, 2>) -> Result<Vec<f32>> {
    t.into_data()
        .convert::<f32>()
        .into_vec::<f32>()
        .map_err(|e| anyhow!("reading a product back: {e:?}"))
}

/// A product's values against the host's rows: the greatest difference, how many values
/// are further off than `tolerance`, where they lie, and the first few of them.
fn against_host(
    got: &[f32],
    expected: &[f64],
    rows: &[usize],
    n: usize,
    tolerance: f64,
    show: usize,
) -> Value {
    let (mut greatest, mut wrong) = (0f64, 0usize);
    let (mut wrong_rows, mut wrong_columns) = (Vec::new(), vec![false; n]);
    let mut examples = Vec::new();
    for (slot, &row) in rows.iter().enumerate() {
        let mut row_wrong = false;
        for column in 0..n {
            let (g, e) = (
                f64::from(got[row * n + column]),
                expected[slot * n + column],
            );
            let difference = if g.is_finite() {
                (g - e).abs()
            } else {
                f64::INFINITY
            };
            greatest = greatest.max(difference);
            if difference > tolerance {
                wrong += 1;
                row_wrong = true;
                wrong_columns[column] = true;
                if examples.len() < show {
                    examples.push(json!({"row": row, "column": column, "expected": e, "got": g}));
                }
            }
        }
        if row_wrong {
            wrong_rows.push(row);
        }
    }
    let columns: Vec<usize> = (0..n).filter(|&c| wrong_columns[c]).collect();
    json!({
        "rows_checked": rows.len(),
        "values_checked": rows.len() * n,
        "greatest_difference": if greatest.is_finite() { json!(greatest) } else { json!("not finite") },
        "tolerance": tolerance,
        "values_wrong": wrong,
        "rows_wrong": wrong_rows.len(),
        "first_rows_wrong": wrong_rows.iter().take(12).collect::<Vec<_>>(),
        "columns_wrong": columns.len(),
        "first_columns_wrong": columns.iter().take(12).collect::<Vec<_>>(),
        "examples": examples,
    })
}

struct Products<'a>(&'a ProductOptions);
impl backend::Job for Products<'_> {
    type Output = ();
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<()> {
        let o = self.0;
        let say = |word: &str, record: &Value| {
            println!("{word}\t{record}");
            let _ = std::io::stdout().flush();
        };
        say(
            "INFO",
            &json!({"backend_used": used, "hardware": B::hardware(&device),
                "kernels_named": B::product_kernels(),
                "float32_products_on_this_device": B::product_kernel(&device).name(),
                "pattern": o.pattern}),
        );
        let mut kernels = Vec::new();
        for name in &o.kernels {
            match name.as_str() {
                "all" => {
                    let all = B::product_kernels();
                    let from = match &o.after {
                        Some(after) => all.iter().position(|k| k == after).map_or(0, |p| p + 1),
                        None => 0,
                    };
                    for kernel in &all[from..] {
                        if !kernels.contains(kernel) && !o.except.contains(kernel) {
                            kernels.push(kernel.clone());
                        }
                    }
                }
                name => kernels.push(name.to_string()),
            }
        }
        for (index, (name, shape)) in o.shapes.iter().enumerate() {
            let [m, k, n] = *shape;
            let [lhs, rhs] = operands(&o.pattern, *shape, 700 + 10 * index as u64)?;
            let rows = sampled_rows(*shape, 77 + index as u64);
            let start = Instant::now();
            let expected = host_rows(&lhs, &rhs, *shape, &rows);
            let host_seconds = start.elapsed().as_secs_f64();
            let scale = expected.iter().fold(0f64, |a, v| a.max(v.abs()));
            // Float32 sums of K products of this size differ from the float64 sums by a
            // few times K * 2^-24 of the greatest sum at the very most; whole numbers are
            // exact.
            let tolerance = if o.pattern == "noise" {
                scale * 1e-4
            } else {
                0.0
            };
            let operand = |values: &[f32], [rows, columns]: [usize; 2]| -> Tensor<B, 2> {
                if !o.guard {
                    return Tensor::from_data(
                        TensorData::new(values.to_vec(), [rows, columns]),
                        &device,
                    );
                }
                // The operand as the first rows of a longer tensor whose further rows hold
                // GUARD_VALUE: Burn's slice shares the buffer, so a kernel that reads past
                // the operand's end reads those, whatever else the device's memory holds.
                let mut guarded = values.to_vec();
                guarded.resize((rows + GUARD_ROWS) * columns, GUARD_VALUE);
                Tensor::<B, 2>::from_data(
                    TensorData::new(guarded, [rows + GUARD_ROWS, columns]),
                    &device,
                )
                .slice([0..rows, 0..columns])
            };
            let (a, b) = (operand(&lhs, [m, k]), operand(&rhs, [k, n]));
            // A tensor nothing here writes to, made right after the operands.
            let canary_values = noise(1 << 20, 4000 + index as u64);
            let canary = Tensor::<B, 2>::from_data(
                TensorData::new(canary_values.clone(), [1 << 10, 1 << 10]),
                &device,
            );
            say(
                "SHAPE",
                &json!({"name": name, "rows_m": m, "depth_k": k, "columns_n": n,
                    "greatest_value": scale, "host_rows": rows.len(), "host_seconds": host_seconds}),
            );
            if o.gather && k.is_multiple_of(27) {
                say("GATHER", &gather_check::<B>(&device, &lhs, [m, k])?);
            }
            // The whole product from the naive kernel, to compare every value with, once
            // the host has confirmed it on its rows.
            let mut whole: Option<Vec<f32>> = None;
            for kernel in &kernels {
                println!("BEGIN\t{name}\t{kernel}");
                std::io::stdout().flush()?;
                let choice = match kernel.as_str() {
                    "tuned" => ProductKernel::Tuned,
                    other => ProductKernel::Named(other.to_string()),
                };
                let call = || product(a.clone(), b.clone(), &choice);
                let measured = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let start = Instant::now();
                    let first = call()?;
                    B::finish(&device)?;
                    let first_seconds = start.elapsed().as_secs_f64();
                    let got = read(first)?;
                    ensure!(got.len() == m * n, "the product has another size");
                    let mut record = against_host(&got, &expected, &rows, n, tolerance, o.show);
                    record["first_seconds"] = first_seconds.into();
                    if let Some(whole) = &whole {
                        let (mut greatest, mut differing, mut beyond) = (0f32, 0usize, 0usize);
                        for (x, y) in got.iter().zip(whole) {
                            let difference = (x - y).abs();
                            greatest = if difference.is_nan() {
                                f32::INFINITY
                            } else {
                                greatest.max(difference)
                            };
                            differing += usize::from(x.to_bits() != y.to_bits());
                            beyond += usize::from(
                                difference.is_nan() || f64::from(difference) > tolerance,
                            );
                        }
                        record["against_naive"] = json!({"values": got.len(),
                            "greatest_difference": if greatest.is_finite() { json!(greatest) } else { json!("not finite") },
                            "values_differing_in_a_bit": differing, "values_beyond_tolerance": beyond});
                    }
                    if o.intact {
                        // Whether the kernel left alone what it was only to read.
                        let changed = |t: &Tensor<B, 2>, host: &[f32]| -> Result<usize> {
                            Ok(read(t.clone())?
                                .iter()
                                .zip(host)
                                .filter(|(x, y)| x.to_bits() != y.to_bits())
                                .count())
                        };
                        record["values_changed_after_the_kernel"] = json!({
                            "lhs": changed(&a, &lhs)?, "rhs": changed(&b, &rhs)?,
                            "bystander": changed(&canary, &canary_values)?});
                    }
                    if o.repeat > 0 {
                        for _ in 0..2 {
                            drop(call()?);
                            B::finish(&device)?;
                        }
                        let mut seconds = Vec::new();
                        for _ in 0..o.repeat {
                            let start = Instant::now();
                            for _ in 0..crate::layers::BURST {
                                drop(call()?);
                            }
                            B::finish(&device)?;
                            seconds
                                .push(start.elapsed().as_secs_f64() / crate::layers::BURST as f64);
                        }
                        seconds.sort_by(f64::total_cmp);
                        record["median_seconds"] = crate::median(&seconds).into();
                        record["least_seconds"] = seconds[0].into();
                    }
                    Ok((record, got))
                }));
                let mut record = match measured {
                    Ok(Ok((record, got))) => {
                        if kernel == "matmul_naive" && record["values_wrong"] == 0 {
                            whole = Some(got);
                        }
                        record
                    }
                    Ok(Err(error)) => json!({"error": format!("{error:#}")}),
                    Err(panic) => {
                        let message = panic
                            .downcast_ref::<String>()
                            .cloned()
                            .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                            .unwrap_or_else(|| "no message".into());
                        json!({"error": format!("panicked: {message}")})
                    }
                };
                record["shape"] = name.clone().into();
                record["kernel"] = kernel.clone().into();
                say("RESULT", &record);
                // As in `layers`: after a kernel that failed once launched, nothing more
                // of this process is to be trusted. A kernel refused before its launch
                // ("cannot run here") leaves the device as it was.
                let error = record["error"].as_str().unwrap_or_default();
                if !error.is_empty() && !error.contains("cannot run here") {
                    if !o.go_on {
                        std::process::exit(3);
                    }
                    // Asked to go on, to see what such a failure leaves behind: take the
                    // error off the device's queue as Burn's tuner does (a wait), and note
                    // whether the operands are still what the host sent.
                    let _ = B::finish(&device);
                    let changed = |t: &Tensor<B, 2>, host: &[f32]| -> usize {
                        read(t.clone()).map_or(usize::MAX, |values| {
                            values
                                .iter()
                                .zip(host)
                                .filter(|(x, y)| x.to_bits() != y.to_bits())
                                .count()
                        })
                    };
                    say(
                        "AFTER-FAILURE",
                        &json!({"shape": name, "kernel": kernel, "values_changed": {
                            "lhs": changed(&a, &lhs), "rhs": changed(&b, &rhs),
                            "bystander": changed(&canary, &canary_values)}}),
                    );
                }
            }
        }
        Ok(())
    }
}

/// The gather of the `matmul` convolution on its own: values laid out as the `M` rows of a
/// `[1, M, C]` tensor (a position's channels) are picked by `Tensor::select` with `27 M`
/// pseudo-random row indices and reshaped to `[M, 27 C]`, as the convolution builds its
/// matrix, and the result is compared with the host's gather, bit for bit.
fn gather_check<B: ConvBackend>(
    device: &B::Device,
    values: &[f32],
    [m, k]: [usize; 2],
) -> Result<Value> {
    use burn_tensor::Int;
    ensure!(
        k.is_multiple_of(27),
        "the gather check wants a depth of 27 times the channels"
    );
    let channels = k / 27;
    let positions = m;
    let source = &values[..positions * channels];
    let mut state = 4242u64;
    let indices: Vec<i64> = (0..m * 27)
        .map(|_| (split_mix(&mut state) % positions as u64) as i64)
        .collect();
    let x = Tensor::<B, 3>::from_data(
        TensorData::new(source.to_vec(), [1, positions, channels]),
        device,
    );
    let count = indices.len();
    let index = Tensor::<B, 1, Int>::from_data(TensorData::new(indices.clone(), [count]), device);
    let got = read(x.select(1, index).reshape([m, k]))?;
    let mut differing = 0usize;
    for (row, chunk) in got.chunks(channels).enumerate() {
        let from = indices[row] as usize * channels;
        differing += chunk
            .iter()
            .zip(&source[from..][..channels])
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
    }
    Ok(json!({"gathered_values": got.len(), "values_differing_from_the_host": differing}))
}

/// `products`: the float32 matrix product by each kernel asked for, on each shape, against
/// the product computed on the host in float64, a line for each on standard output.
pub fn products(o: &ProductOptions) -> Result<()> {
    ensure!(
        !o.shapes.is_empty() && !o.kernels.is_empty(),
        "give at least one shape and one kernel"
    );
    backend::check(&o.backend, o.tune_cache.as_deref())?;
    backend::run(&o.backend, o.tune_cache.as_deref(), Products(o))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_rows_hand_worked() -> Result<()> {
        // [[1,2],[3,4],[5,6]] x [[1,0,2],[0,1,3]] = [[1,2,8],[3,4,18],[5,6,28]].
        let lhs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rhs = [1.0, 0.0, 2.0, 0.0, 1.0, 3.0];
        assert_eq!(
            host_rows(&lhs, &rhs, [3, 2, 3], &[0, 2]),
            [1.0, 2.0, 8.0, 5.0, 6.0, 28.0]
        );
        // Whole numbers below 7 and 5; ones.
        let [a, b] = operands("integers", [4, 3, 2], 0)?;
        assert!(a.iter().all(|v| v.fract() == 0.0 && (0.0..7.0).contains(v)));
        assert!(b.iter().all(|v| v.fract() == 0.0 && (0.0..5.0).contains(v)));
        assert_eq!(a[..4], [0.0, 3.0, 6.0, 1.0]);
        let [a, b] = operands("ones", [4, 3, 2], 0)?;
        assert_eq!(host_rows(&a, &b, [4, 3, 2], &[3]), [3.0, 3.0]);
        assert!(operands("zeros", [1, 1, 1], 0).is_err());
        // Small products are checked whole, large ones at 384 rows with both ends.
        assert_eq!(sampled_rows([100, 10, 10], 1).len(), 100);
        let rows = sampled_rows([262_144, 1296, 48], 1);
        assert_eq!(rows.len(), 384);
        assert!(rows.contains(&0) && rows.contains(&262_143));
        assert!(rows.windows(2).all(|pair| pair[0] < pair[1]));
        Ok(())
    }
}
