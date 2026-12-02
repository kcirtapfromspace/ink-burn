//! A model's 3D convolution, and the choice of the kernel that computes it.
//!
//! Burn 0.21 has three ways to run a convolution on its CubeCL backends (Metal, CUDA):
//! a direct loop, an implicit-GEMM kernel built on cooperative-matrix instructions, and an
//! autotuner that times whichever of them the device can run and keeps the fastest. The
//! implicit-GEMM kernel needs those instructions for the tensors' element type: Metal has
//! them for float32, CUDA only for float16, bfloat16 and 8-bit integers. So on CUDA with
//! float32 every implicit-GEMM candidate is refused and the autotuner is left with the
//! direct loop.
//!
//! `matmul` is this port's own kernel, written from tensor operations so that it runs on
//! every backend: gather the 27 neighbours of each output position into a matrix
//! (im2col) and multiply it by the weights with a float32 matrix product: Burn's own,
//! or, on a card where Burn's matmul autotuner may keep a kernel that is not float32 or
//! not right, one float32 kernel by name (`product`).
//!
//! `--precision half` is the one way to the tensor cores of an NVIDIA GPU in Burn 0.21: the
//! 3x3x3 convolutions run on the same implicit-GEMM kernel with float16 inputs and float16
//! weights, the products added up in float32 and written in float32 (`tensor_core_conv3d`).
//! Everything else of the network stays in float32 (`ops`).
use crate::product::{ProductKernel, product};
use anyhow::{Result, bail};
#[cfg(any(feature = "cpu", feature = "metal", feature = "cuda"))]
use burn_tensor::module::conv3d;
use burn_tensor::{Int, Tensor, TensorData, backend::Backend, ops::ConvOptions};
use std::{cell::RefCell, collections::HashMap, ops::Range, rc::Rc};

/// Which kernel computes the convolutions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvChoice {
    /// Burn's default: its autotuner on Metal and CUDA, its one direct loop on the CPU. On a
    /// CUDA card whose tensor cores take TF32 (SM 8.0 and later) the 1x1x1 convolutions are
    /// this port's matrix product instead, as with `ImplicitGemm`: Burn's autotuner would
    /// hand them to its matmul autotuner, which may keep a kernel that returns wrong values
    /// there (`ops::by_matrix_product`).
    Auto,
    /// Burn's direct convolution (`ConvStrategy::Direct`).
    Direct,
    /// Burn's implicit-GEMM convolution (`ConvStrategy::ImplicitGemm`) for the 3x3x3
    /// convolutions, and a plain matrix product (as `Matmul`) for the 1x1x1 ones. Burn's
    /// implicit GEMM refuses a product with few rows or columns (32 or fewer on Metal),
    /// and a model's last convolution often has one output channel.
    ImplicitGemm,
    /// This port's im2col followed by Burn's matrix product.
    Matmul,
}
impl ConvChoice {
    pub const NAMES: [&'static str; 4] = ["auto", "direct", "implicit-gemm", "matmul"];
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "auto" => Self::Auto,
            "direct" => Self::Direct,
            "implicit-gemm" => Self::ImplicitGemm,
            "matmul" => Self::Matmul,
            _ => bail!("conv must be auto, direct, implicit-gemm or matmul"),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Direct => "direct",
            Self::ImplicitGemm => "implicit-gemm",
            Self::Matmul => "matmul",
        }
    }
}

/// The precision the network computes in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Everything in float32, the convolutions by the kernel `--conv` names.
    Float32,
    /// The 3x3x3 convolutions multiply float16 inputs by float16 weights on Burn's
    /// implicit-GEMM kernel and add the products up in float32; everything else is float32.
    Half,
    /// The 3x3x3 convolutions are each three of `Half`'s, on float16 parts of the float32
    /// input and of the float32 weights, added in float32 (`split`): the operands carry
    /// about 22 bits where `Half`'s carry 11. Everything else is float32, as in `Half`.
    Split,
}
impl Precision {
    pub const NAMES: [&'static str; 3] = ["float32", "half", "split"];
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "float32" => Self::Float32,
            "half" => Self::Half,
            "split" => Self::Split,
            _ => bail!("precision must be float32, half or split"),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Half => "half",
            Self::Split => "split",
        }
    }
}

/// What `"half_precision"` says in a record made with `--precision half`.
pub const HALF_DESCRIPTION: &str = "3x3x3 convolutions: float16 inputs and float16 weights on Burn's implicit GEMM \
     (cubek simple_sync_cyclic, cooperative matrices), float32 accumulator, float32 result; \
     everything else float32, channels last";

/// What `"split_precision"` says in a record made with `--precision split`.
pub const SPLIT_DESCRIPTION: &str = "3x3x3 convolutions: the float32 input x and the float32 weights w each as two float16 \
     parts (head h = float16(v), remainder t = float16((v - h) * 2^11)); three launches of \
     half's kernel (Burn's implicit GEMM, cubek, cooperative matrices; float32 accumulator, \
     float32 result) added in float32: conv(xh, wh) + (conv(xt, wh) + conv(xh, wt)) * 2^-11; \
     the product of the two remainders is left out; everything else float32, channels last";

/// How cubek brings the operands of the tensor-core convolution from the device's memory
/// into a cube's shared memory: its `ConvAlgorithm`, under this port's names. What a device
/// can launch is for the device to say (the asynchronous ones copy with `cp.async`, the TMA
/// ones with the tensor memory accelerator; CubeCL 0.10 lists neither below SM 8.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Loading {
    SyncCyclic,
    SyncStrided,
    SyncTilewise,
    AsyncCyclic,
    AsyncStrided,
    AsyncTma,
    SpecializedAsyncCyclic,
    SpecializedAsyncStrided,
    SpecializedTma,
}
impl Loading {
    pub const ALL: [Self; 9] = [
        Self::SyncCyclic,
        Self::SyncStrided,
        Self::SyncTilewise,
        Self::AsyncCyclic,
        Self::AsyncStrided,
        Self::AsyncTma,
        Self::SpecializedAsyncCyclic,
        Self::SpecializedAsyncStrided,
        Self::SpecializedTma,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::SyncCyclic => "sync-cyclic",
            Self::SyncStrided => "sync-strided",
            Self::SyncTilewise => "sync-tilewise",
            Self::AsyncCyclic => "async-cyclic",
            Self::AsyncStrided => "async-strided",
            Self::AsyncTma => "async-tma",
            Self::SpecializedAsyncCyclic => "specialized-async-cyclic",
            Self::SpecializedAsyncStrided => "specialized-async-strided",
            Self::SpecializedTma => "specialized-tma",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|loading| loading.name() == name)
            .ok_or_else(|| anyhow::anyhow!("unknown loading strategy: {name}"))
    }
}

/// The instruction that multiplies one tile: cubek's `TileMatmulKind`. `Cmma` is the
/// cooperative-matrix instruction (`nvcuda::wmma` on CUDA) and `Mma` the hand-laid-out
/// `mma.sync`; both run on the tensor cores. The other three use no tensor core and can
/// only be asked for with a tiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TileKind {
    Cmma,
    Mma,
    Register,
    PlaneVec,
    Interleaved,
}
impl TileKind {
    pub const ALL: [Self; 5] = [
        Self::Cmma,
        Self::Mma,
        Self::Register,
        Self::PlaneVec,
        Self::Interleaved,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Cmma => "cmma",
            Self::Mma => "mma",
            Self::Register => "register",
            Self::PlaneVec => "plane-vec",
            Self::Interleaved => "interleaved",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.name() == name)
            .ok_or_else(|| anyhow::anyhow!("unknown tile kind: {name}"))
    }
}

/// The order in which the cubes of a launch walk the output (cubek's `GlobalOrder`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CubeOrder {
    RowMajor,
    ColMajor,
    SwizzleRow(u32),
    SwizzleCol(u32),
}
/// How the cubes are counted along the launch's axes (cubek's `CubeCountStrategy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CubeCount {
    FromProblem,
    /// One axis the streaming multiprocessors, the other the cubes of each; never more
    /// cubes than the problem has.
    SmExact,
    /// The same with every multiprocessor used, which may launch cubes with nothing to do.
    SmFull,
    Flattened,
    Spread,
}

/// A tiling of the convolution's matrix product, fixed by the caller instead of inferred by
/// cubek. In cubek's words: a *tile* is what one tensor-core instruction multiplies
/// (`tile` = rows, columns and depth in elements); a *partition* is the tiles one plane
/// (a warp of 32 threads) multiplies at each step along the depth (`partition` = tiles
/// along rows, columns, depth), its results kept in the plane's registers; a *stage* is
/// what one cube (thread block) holds in shared memory at each step (`stage` = partitions
/// along rows and along columns, so `stage[0] * stage[1]` planes a cube).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tiling {
    pub tile: [u32; 3],
    pub partition: [u32; 3],
    pub stage: [u32; 2],
    pub order: CubeOrder,
    pub count: CubeCount,
    /// Two register sets for the weights' tiles, loaded turn about (`PartitionBuffering`).
    pub double_buffering: bool,
    /// `LoadingPrecomputeStrategy::Always`.
    pub precompute: bool,
    /// `ReaderMode::Strict`.
    pub strict: bool,
}
impl Tiling {
    /// Rows, columns and depth of the product one cube computes at each step.
    pub fn stage_elements(&self) -> [u32; 3] {
        [
            self.stage[0] * self.partition[0] * self.tile[0],
            self.stage[1] * self.partition[1] * self.tile[1],
            self.partition[2] * self.tile[2],
        ]
    }
    pub fn planes(&self) -> u32 {
        self.stage[0] * self.stage[1]
    }
}

/// The kernel the tensor-core convolution is launched as: cubek's algorithm and tile
/// instruction, and either cubek's own inference of the tiling (`tiling` is `None`, what
/// Burn's `ConvStrategy::ImplicitGemm` does) or a tiling fixed here.
///
/// Written `loading/kind` or `loading/kind/tMxNxK/pMxNxK/sMxN` with optional further
/// words: `row`, `col`, `zrowW`, `zcolW` (the cubes' order; `zrow4` if left out, cubek's
/// own), `problem`, `sm`, `smfull`, `flat`, `spread` (the cubes' count; `sm` if left out),
/// `double`, `precompute`, `strict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelSpec {
    pub loading: Loading,
    pub kind: TileKind,
    pub tiling: Option<Tiling>,
}
impl Default for KernelSpec {
    /// What `ConvStrategy::ImplicitGemm` launches in Burn 0.21.
    fn default() -> Self {
        Self {
            loading: Loading::SyncCyclic,
            kind: TileKind::Cmma,
            tiling: None,
        }
    }
}
impl KernelSpec {
    pub fn parse(text: &str) -> Result<Self> {
        let mut words = text.split('/');
        let loading = Loading::parse(words.next().unwrap_or_default())?;
        let kind = TileKind::parse(words.next().unwrap_or("cmma"))?;
        let numbers = |word: &str, count: usize| -> Result<Vec<u32>> {
            let numbers: Vec<u32> = word
                .split('x')
                .map(|n| n.parse::<u32>())
                .collect::<Result<_, _>>()
                .map_err(|_| {
                    anyhow::anyhow!("kernel spec {text}: {word} is not {count} numbers")
                })?;
            if numbers.len() != count || numbers.contains(&0) {
                bail!("kernel spec {text}: {word} is not {count} positive numbers");
            }
            Ok(numbers)
        };
        let (mut tile, mut partition, mut stage) = (None, None, None);
        let (mut order, mut count) = (CubeOrder::SwizzleRow(4), CubeCount::SmExact);
        let (mut double_buffering, mut precompute, mut strict) = (false, false, false);
        for word in words {
            match word {
                "row" => order = CubeOrder::RowMajor,
                "col" => order = CubeOrder::ColMajor,
                "problem" => count = CubeCount::FromProblem,
                "sm" => count = CubeCount::SmExact,
                "smfull" => count = CubeCount::SmFull,
                "flat" => count = CubeCount::Flattened,
                "spread" => count = CubeCount::Spread,
                "double" => double_buffering = true,
                "precompute" => precompute = true,
                "strict" => strict = true,
                _ => {
                    if let Some(width) = word.strip_prefix("zrow") {
                        order = CubeOrder::SwizzleRow(numbers(width, 1)?[0]);
                    } else if let Some(width) = word.strip_prefix("zcol") {
                        order = CubeOrder::SwizzleCol(numbers(width, 1)?[0]);
                    } else if let Some(sizes) = word.strip_prefix('t') {
                        let n = numbers(sizes, 3)?;
                        tile = Some([n[0], n[1], n[2]]);
                    } else if let Some(sizes) = word.strip_prefix('p') {
                        let n = numbers(sizes, 3)?;
                        partition = Some([n[0], n[1], n[2]]);
                    } else if let Some(sizes) = word.strip_prefix('s') {
                        let n = numbers(sizes, 2)?;
                        stage = Some([n[0], n[1]]);
                    } else {
                        bail!("kernel spec {text}: unknown word {word}");
                    }
                }
            }
        }
        let tiling = match (tile, partition, stage) {
            (None, None, None) => None,
            (Some(tile), Some(partition), Some(stage)) => Some(Tiling {
                tile,
                partition,
                stage,
                order,
                count,
                double_buffering,
                precompute,
                strict,
            }),
            _ => bail!("kernel spec {text}: a tiling is tMxNxK, pMxNxK and sMxN together"),
        };
        if tiling.is_none() && !matches!(kind, TileKind::Cmma | TileKind::Mma) {
            bail!(
                "kernel spec {text}: cubek infers a tiling for cmma and mma only; {} needs one",
                kind.name()
            );
        }
        Ok(Self {
            loading,
            kind,
            tiling,
        })
    }
}
impl std::fmt::Display for KernelSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.loading.name(), self.kind.name())?;
        let Some(t) = &self.tiling else {
            return Ok(());
        };
        write!(
            f,
            "/t{}x{}x{}/p{}x{}x{}/s{}x{}",
            t.tile[0],
            t.tile[1],
            t.tile[2],
            t.partition[0],
            t.partition[1],
            t.partition[2],
            t.stage[0],
            t.stage[1]
        )?;
        match t.order {
            CubeOrder::SwizzleRow(4) => {}
            CubeOrder::RowMajor => f.write_str("/row")?,
            CubeOrder::ColMajor => f.write_str("/col")?,
            CubeOrder::SwizzleRow(w) => write!(f, "/zrow{w}")?,
            CubeOrder::SwizzleCol(w) => write!(f, "/zcol{w}")?,
        }
        match t.count {
            CubeCount::SmExact => {}
            CubeCount::FromProblem => f.write_str("/problem")?,
            CubeCount::SmFull => f.write_str("/smfull")?,
            CubeCount::Flattened => f.write_str("/flat")?,
            CubeCount::Spread => f.write_str("/spread")?,
        }
        for (set, word) in [
            (t.double_buffering, "/double"),
            (t.precompute, "/precompute"),
            (t.strict, "/strict"),
        ] {
            if set {
                f.write_str(word)?;
            }
        }
        Ok(())
    }
}

/// The kernel a run computes its 3x3x3 convolutions with: in float32 the one asked for; in
/// half and in split the one kernel they have, Burn's implicit GEMM, which `auto` then
/// means. A kernel that exists in float32 only is refused, never replaced.
pub fn resolve(precision: Precision, conv: ConvChoice) -> Result<ConvChoice> {
    match (precision, conv) {
        (Precision::Float32, conv) => Ok(conv),
        (Precision::Half | Precision::Split, ConvChoice::Auto | ConvChoice::ImplicitGemm) => {
            Ok(ConvChoice::ImplicitGemm)
        }
        (Precision::Half | Precision::Split, other) => bail!(
            "--precision {} computes the 3x3x3 convolutions with Burn's implicit GEMM on \
             float16 operands; --conv {} is a float32 kernel. Leave --conv out or give \
             implicit-gemm",
            precision.name(),
            other.name()
        ),
    }
}

/// A backend on which Burn's own 3D convolution can be asked for by kernel.
pub trait ConvBackend: Backend {
    /// Burn's convolution with the kernel `choice` names; `Matmul` is not Burn's and is
    /// refused here. A kernel the device cannot run is an error, never another kernel.
    fn burn_conv3d(
        choice: ConvChoice,
        x: Tensor<Self, 5>,
        weight: Tensor<Self, 5>,
        bias: Option<Tensor<Self, 1>>,
        options: ConvOptions<3>,
    ) -> Result<Tensor<Self, 5>>;

    /// A 3x3x3 convolution (padding 1) on the tensor cores, in mixed precision and channels
    /// last: `x` is `[B,D,H,W,C]` in float16 and `weight` is `[O,3,3,3,C]` in float16; the
    /// products are added up in float32 and the result, `[B,D',H',W',O]`, is float32. It is
    /// Burn's implicit-GEMM kernel with cooperative matrices, the one
    /// `ConvStrategy::ImplicitGemm` launches, asked for a float32 result. A device that
    /// cannot run it is an error, never another kernel.
    fn tensor_core_conv3d(
        x: Tensor<Self, 5>,
        weight: Tensor<Self, 5>,
        stride: [usize; 3],
    ) -> Result<Tensor<Self, 5>> {
        Self::tensor_core_conv3d_as(x, weight, stride, &KernelSpec::default())
    }

    /// `tensor_core_conv3d` launched as the kernel `spec` names. The default spec is the
    /// kernel above. A spec the device cannot launch is an error, never another kernel.
    fn tensor_core_conv3d_as(
        x: Tensor<Self, 5>,
        weight: Tensor<Self, 5>,
        stride: [usize; 3],
        spec: &KernelSpec,
    ) -> Result<Tensor<Self, 5>>;

    /// The names of the kernels a float32 matrix product can be asked for by on this
    /// backend (`product_as`): the candidates of Burn's matmul autotuner, under cubek's
    /// names. The CPU backend has one product and no names.
    fn product_kernels() -> Vec<String> {
        Vec::new()
    }

    /// `lhs [M,K]` times `rhs [K,N]`, both float32, by the kernel named. A kernel the
    /// device cannot launch is an error, never another kernel.
    fn product_as(
        kernel: &str,
        _lhs: Tensor<Self, 2>,
        _rhs: Tensor<Self, 2>,
    ) -> Result<Tensor<Self, 2>> {
        bail!("this backend has no matrix-product kernel named {kernel}")
    }

    /// The kernel this port's float32 matrix products are computed with on `device`
    /// (`product::ProductKernel`): Burn's own choice where every kernel its tuner can
    /// choose multiplies in float32, else a float32 kernel by name.
    fn product_kernel(_device: &Self::Device) -> ProductKernel {
        ProductKernel::Tuned
    }

    /// Whether a tensor-core kernel would multiply float32 operands of this device as
    /// TF32 (`product::tensor_cores_take_tf32`): cards of SM 8.0 and later.
    fn tensor_cores_take_tf32(_device: &Self::Device) -> bool {
        false
    }

    /// Waits until the device has finished everything it was asked for.
    fn finish(device: &Self::Device) -> Result<()> {
        Self::sync(device).map_err(|e| anyhow::anyhow!("waiting for the device: {e:?}"))
    }

    /// What the device says of itself that decides which kernels it can launch: the size of
    /// a plane and of a cube, its shared memory, its tensor-core instructions.
    fn hardware(_device: &Self::Device) -> serde_json::Value {
        serde_json::Value::Null
    }

    /// GroupNorm (population variance, epsilon 1e-5) followed by SiLU for a channels-last
    /// tensor `[B,D,H,W,C]`, in the backend's own kernels: three passes over the tensor
    /// where `ops::group_norm_silu_last` takes about ten (`norm`). `weight` and `bias`
    /// are `[C]`; with `half` the result is float16, as a convolution on the tensor cores
    /// reads it, else float32. A backend without such kernels is an error.
    fn group_norm_silu_fused(
        x: Tensor<Self, 5>,
        groups: usize,
        weight: Tensor<Self, 1>,
        bias: Tensor<Self, 1>,
        half: bool,
    ) -> Result<Tensor<Self, 5>>;

    /// Trilinear upsampling (`align_corners=false`) of a channels-last float32 tensor
    /// `[B,D,H,W,C]` to `size` (depth, height, width), each axis keeping its length or
    /// doubling it, in one kernel of the backend's own (`resize`) where
    /// `ops::upsample_to_last` takes about ten launches an axis. A backend without such
    /// a kernel is an error.
    fn upsample_fused(x: Tensor<Self, 5>, size: [usize; 3]) -> Result<Tensor<Self, 5>>;

    /// The two float16 parts `--precision split` multiplies, of a float32 channels-last
    /// tensor `[B,D,H,W,C]`: its head (the tensor as float16) and its remainder times
    /// 2^11 as float16 (`split`). A backend without the kernel is an error.
    fn split_parts(_x: Tensor<Self, 5>) -> Result<(Tensor<Self, 5>, Tensor<Self, 5>)> {
        bail!("this backend has no kernels for --precision split")
    }

    /// `main + (first + second) * 2^-11` in float32, for the three convolutions of
    /// `--precision split` (`split`). A backend without the kernel is an error.
    fn split_sum(
        _main: Tensor<Self, 5>,
        _first: Tensor<Self, 5>,
        _second: Tensor<Self, 5>,
    ) -> Result<Tensor<Self, 5>> {
        bail!("this backend has no kernels for --precision split")
    }

    /// `group_norm_silu_fused` with the float32 result handed on as the two float16
    /// parts of `split_parts`, written by the kernels' last pass. A backend without such
    /// kernels is an error.
    fn group_norm_silu_split(
        _x: Tensor<Self, 5>,
        _groups: usize,
        _weight: Tensor<Self, 1>,
        _bias: Tensor<Self, 1>,
    ) -> Result<(Tensor<Self, 5>, Tensor<Self, 5>)> {
        bail!("this backend has no kernels for --precision split")
    }
}

#[cfg(feature = "cpu")]
impl ConvBackend for burn_ndarray::NdArray<f32> {
    fn burn_conv3d(
        choice: ConvChoice,
        x: Tensor<Self, 5>,
        weight: Tensor<Self, 5>,
        bias: Option<Tensor<Self, 1>>,
        options: ConvOptions<3>,
    ) -> Result<Tensor<Self, 5>> {
        match choice {
            // The ndarray backend has one convolution, a direct loop.
            ConvChoice::Auto | ConvChoice::Direct => Ok(conv3d(x, weight, bias, options)),
            ConvChoice::ImplicitGemm => {
                bail!("Burn's ndarray backend has no implicit-GEMM convolution")
            }
            ConvChoice::Matmul => bail!("matmul is not one of Burn's convolutions"),
        }
    }
    fn tensor_core_conv3d_as(
        _x: Tensor<Self, 5>,
        _weight: Tensor<Self, 5>,
        _stride: [usize; 3],
        _spec: &KernelSpec,
    ) -> Result<Tensor<Self, 5>> {
        bail!("Burn's ndarray backend has no float16 convolution")
    }
    fn group_norm_silu_fused(
        _x: Tensor<Self, 5>,
        _groups: usize,
        _weight: Tensor<Self, 1>,
        _bias: Tensor<Self, 1>,
        _half: bool,
    ) -> Result<Tensor<Self, 5>> {
        bail!("Burn's ndarray backend has no fused GroupNorm")
    }
    fn upsample_fused(_x: Tensor<Self, 5>, _size: [usize; 3]) -> Result<Tensor<Self, 5>> {
        bail!("Burn's ndarray backend has no fused upsampling")
    }
}

/// Metal and CUDA are both `CubeBackend`s; the kernel is named through `burn-cubecl`'s
/// public `kernel::conv::conv_forward`, which Burn's `conv3d` calls with its default.
#[cfg(any(feature = "metal", feature = "cuda"))]
impl<R, F, I, BT> ConvBackend for burn_cubecl::CubeBackend<R, F, I, BT>
where
    R: burn_cubecl::CubeRuntime,
    F: burn_cubecl::FloatElement,
    I: burn_cubecl::IntElement,
    BT: burn_cubecl::BoolElement,
{
    fn hardware(device: &Self::Device) -> serde_json::Value {
        let client = R::client(device);
        let properties = client.properties();
        let hardware = &properties.hardware;
        let matmul = &properties.features.matmul;
        let instructions =
            |set: &std::collections::BTreeSet<burn_cubecl::cubecl::features::MmaConfig>| {
                set.iter()
                    .map(|c| {
                        format!(
                            "{:?} x {:?} -> {:?}, {}x{}x{}",
                            c.a_type, c.b_type, c.cd_type, c.m, c.n, c.k
                        )
                    })
                    .collect::<Vec<_>>()
            };
        serde_json::json!({
            "plane_size": hardware.plane_size_max,
            "units_per_cube": hardware.max_units_per_cube,
            "shared_memory_bytes": hardware.max_shared_memory_size,
            "streaming_multiprocessors": hardware.num_streaming_multiprocessors,
            "tensor_cores_per_multiprocessor": hardware.num_tensor_cores,
            "load_width_bits": hardware.load_width,
            "copy_async": properties.features.copy_async,
            "tma": format!("{:?}", properties.features.tma),
            "ldmatrix": format!("{:?}", matmul.ldmatrix),
            "cmma": instructions(&matmul.cmma),
            "mma": instructions(&matmul.mma),
        })
    }
    fn product_kernels() -> Vec<String> {
        crate::product::kernel_names()
    }
    fn product_as(
        kernel: &str,
        lhs: Tensor<Self, 2>,
        rhs: Tensor<Self, 2>,
    ) -> Result<Tensor<Self, 2>> {
        use burn_tensor::TensorPrimitive;
        let output = crate::product::launch::<R>(
            kernel,
            lhs.into_primitive().tensor(),
            rhs.into_primitive().tensor(),
        )?;
        Ok(Tensor::from_primitive(TensorPrimitive::Float(output)))
    }
    fn tensor_cores_take_tf32(device: &Self::Device) -> bool {
        crate::product::tensor_cores_take_tf32::<R>(device)
    }
    fn product_kernel(device: &Self::Device) -> ProductKernel {
        if crate::product::tensor_cores_take_tf32::<R>(device) {
            ProductKernel::Named(crate::product::FLOAT32_KERNEL.to_string())
        } else {
            ProductKernel::Tuned
        }
    }
    fn burn_conv3d(
        choice: ConvChoice,
        x: Tensor<Self, 5>,
        weight: Tensor<Self, 5>,
        bias: Option<Tensor<Self, 1>>,
        options: ConvOptions<3>,
    ) -> Result<Tensor<Self, 5>> {
        use burn_cubecl::kernel::conv::{ConvStrategy, conv_forward};
        use burn_tensor::TensorPrimitive;
        let strategy = match choice {
            ConvChoice::Auto => return Ok(conv3d(x, weight, bias, options)),
            ConvChoice::Direct => ConvStrategy::Direct,
            ConvChoice::ImplicitGemm => ConvStrategy::ImplicitGemm,
            ConvChoice::Matmul => bail!("matmul is not one of Burn's convolutions"),
        };
        let output = conv_forward::<R, 3>(
            x.into_primitive().tensor(),
            weight.into_primitive().tensor(),
            bias.map(|b| b.into_primitive().tensor()),
            options,
            strategy,
        )
        .map_err(|e| {
            anyhow::anyhow!(
                "Burn's {} convolution cannot run here: {e:?}",
                choice.name()
            )
        })?;
        Ok(Tensor::from_primitive(TensorPrimitive::Float(output)))
    }
    fn tensor_core_conv3d_as(
        x: Tensor<Self, 5>,
        weight: Tensor<Self, 5>,
        stride: [usize; 3],
        spec: &KernelSpec,
    ) -> Result<Tensor<Self, 5>> {
        use burn_cubecl::ops::numeric::empty_device_dtype;
        use burn_tensor::{DType, TensorPrimitive};
        use cubek::{
            convolution::{ConvolutionArgs, ConvolutionInputs, launch_ref},
            matmul::definition::{MatmulElems, MatmulGlobalElems},
            std::InputBinding,
        };
        let [batch, d, h, w, channels] = x.dims();
        let [out, kd, kh, kw, weight_channels] = weight.dims();
        if [kd, kh, kw] != [3; 3] || weight_channels != channels {
            bail!(
                "tensor-core convolution: weight {:?} for {channels} channels",
                weight.dims()
            );
        }
        if x.dtype() != DType::F16 || weight.dtype() != DType::F16 {
            bail!(
                "tensor-core convolution: float16 operands expected, got {:?} and {:?}",
                x.dtype(),
                weight.dtype()
            );
        }
        let input = x.into_primitive().tensor();
        let weight = weight.into_primitive().tensor();
        let shape = [
            batch,
            output_length(d, stride[0]),
            output_length(h, stride[1]),
            output_length(w, stride[2]),
            out,
        ];
        let output = empty_device_dtype(
            input.client.clone(),
            input.device.clone(),
            shape.into(),
            DType::F32,
        );
        // Float16 on both sides and a float32 result: cubek then keeps the float16 operands
        // in its registers and accumulates in float32 (`MatmulElems::from_globals`), which
        // is the cooperative-matrix instruction Metal and CUDA both list.
        let dtypes = MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: input.dtype.into(),
            rhs: weight.dtype.into(),
            out: DType::F32.into(),
        });
        let client = input.client.clone();
        let (input_type, weight_type) = (input.dtype.into(), weight.dtype.into());
        // The default spec is what `ConvStrategy::ImplicitGemm` launches (burn-cubecl
        // `conv_gemm_simple_sync`): cubek's simple_sync_cyclic with cooperative matrices,
        // its tiling inferred.
        let hardware = &client.properties().hardware;
        let strategy = cubek_strategy(
            spec,
            [shape[..4].iter().product(), out, 27 * channels],
            hardware.plane_size_max,
            hardware.num_streaming_multiprocessors,
        )?;
        launch_ref::<R, 3>(
            &strategy,
            &client,
            ConvolutionInputs::Forward {
                input: InputBinding::new(input.binding(), input_type),
                weight: InputBinding::new(weight.binding(), weight_type),
                bias: None,
                out: output.clone().binding(),
            },
            ConvolutionArgs {
                stride,
                padding: [1; 3],
                dilation: [1; 3],
            },
            dtypes,
        )
        .map_err(|e| {
            anyhow::anyhow!(
                "Burn's implicit-GEMM convolution ({spec}) cannot run in float16 here: {e:?}"
            )
        })?;
        Ok(Tensor::from_primitive(TensorPrimitive::Float(output)))
    }
    fn group_norm_silu_fused(
        x: Tensor<Self, 5>,
        groups: usize,
        weight: Tensor<Self, 1>,
        bias: Tensor<Self, 1>,
        half: bool,
    ) -> Result<Tensor<Self, 5>> {
        use burn_tensor::{DType, TensorPrimitive};
        let output = crate::norm::group_norm_silu(
            x.into_primitive().tensor(),
            groups,
            weight.into_primitive().tensor(),
            bias.into_primitive().tensor(),
            if half { DType::F16 } else { DType::F32 },
        )?;
        Ok(Tensor::from_primitive(TensorPrimitive::Float(output)))
    }
    fn upsample_fused(x: Tensor<Self, 5>, size: [usize; 3]) -> Result<Tensor<Self, 5>> {
        use burn_tensor::TensorPrimitive;
        let output = crate::resize::upsample(x.into_primitive().tensor(), size)?;
        Ok(Tensor::from_primitive(TensorPrimitive::Float(output)))
    }
    fn split_parts(x: Tensor<Self, 5>) -> Result<(Tensor<Self, 5>, Tensor<Self, 5>)> {
        use burn_tensor::TensorPrimitive;
        let (head, tail) = crate::split::parts(x.into_primitive().tensor())?;
        Ok((
            Tensor::from_primitive(TensorPrimitive::Float(head)),
            Tensor::from_primitive(TensorPrimitive::Float(tail)),
        ))
    }
    fn split_sum(
        main: Tensor<Self, 5>,
        first: Tensor<Self, 5>,
        second: Tensor<Self, 5>,
    ) -> Result<Tensor<Self, 5>> {
        use burn_tensor::TensorPrimitive;
        let output = crate::split::sum(
            main.into_primitive().tensor(),
            first.into_primitive().tensor(),
            second.into_primitive().tensor(),
        )?;
        Ok(Tensor::from_primitive(TensorPrimitive::Float(output)))
    }
    fn group_norm_silu_split(
        x: Tensor<Self, 5>,
        groups: usize,
        weight: Tensor<Self, 1>,
        bias: Tensor<Self, 1>,
    ) -> Result<(Tensor<Self, 5>, Tensor<Self, 5>)> {
        use burn_tensor::TensorPrimitive;
        let (head, tail) = crate::norm::group_norm_silu_parts(
            x.into_primitive().tensor(),
            groups,
            weight.into_primitive().tensor(),
            bias.into_primitive().tensor(),
        )?;
        Ok((
            Tensor::from_primitive(TensorPrimitive::Float(head)),
            Tensor::from_primitive(TensorPrimitive::Float(tail)),
        ))
    }
}

/// `spec` in cubek's types, for a product of `problem` = rows (output positions), columns
/// (output channels) and depth (27 times the input channels) on a device with planes of
/// `plane` units and `multiprocessors` streaming multiprocessors.
#[cfg(any(feature = "metal", feature = "cuda"))]
fn cubek_strategy(
    spec: &KernelSpec,
    problem: [usize; 3],
    plane: u32,
    multiprocessors: Option<u32>,
) -> Result<cubek::convolution::Strategy> {
    use cubek::{
        convolution::{
            AcceleratedTileKind, ConvAlgorithm, Strategy,
            components::Dimensionality,
            definition::{ConvBlueprint, ForwardBlueprint},
        },
        matmul::{
            components::{
                global::{LoadFlows, read::ReaderMode},
                stage::PartitionBuffering,
                tile::TileMatmulKind,
            },
            definition::{LoadingPrecomputeStrategy, TilingBlueprint, TilingScheme},
        },
        std::{
            MatrixLayout, PartitionSize, StageSize, SwizzleModes, TileSize,
            cube_count::{CubeCountStrategy, GlobalOrder, HypercubeBlueprint, SmAllocation},
        },
    };
    let algorithm = match spec.loading {
        Loading::SyncCyclic => ConvAlgorithm::SimpleSyncCyclic,
        Loading::SyncStrided => ConvAlgorithm::SimpleSyncStrided,
        Loading::SyncTilewise => ConvAlgorithm::SimpleSyncTilewise,
        Loading::AsyncCyclic => ConvAlgorithm::SimpleAsyncCyclic,
        Loading::AsyncStrided => ConvAlgorithm::SimpleAsyncStrided,
        Loading::AsyncTma => ConvAlgorithm::SimpleAsyncTma,
        Loading::SpecializedAsyncCyclic => ConvAlgorithm::SpecializedAsyncCyclic,
        Loading::SpecializedAsyncStrided => ConvAlgorithm::SpecializedAsyncStrided,
        Loading::SpecializedTma => ConvAlgorithm::SpecializedTma,
    };
    let Some(tiling) = &spec.tiling else {
        let tile_kind = match spec.kind {
            TileKind::Cmma => AcceleratedTileKind::Cmma,
            TileKind::Mma => AcceleratedTileKind::Mma,
            other => bail!("cubek infers no tiling for {}", other.name()),
        };
        return Ok(Strategy::Inferred {
            algorithm,
            tile_kind,
        });
    };
    let limit = |values: &[u32], what: &str| -> Result<()> {
        // cubek keeps these counts in a byte.
        if values.iter().any(|&v| v == 0 || v > 255) {
            bail!("kernel spec {spec}: {what} must be 1 to 255");
        }
        Ok(())
    };
    limit(&tiling.partition, "the tiles of a partition")?;
    limit(&tiling.stage, "the partitions of a stage")?;
    let [tm, tn, tk] = tiling.tile;
    let [pm, pn, pk] = tiling.partition;
    let scheme = TilingScheme::builder()
        .with_tile_size(TileSize::new(tm, tn, tk))
        .with_partition_size(PartitionSize::new(pm, pn, pk))
        .with_stage_size(StageSize::new(tiling.stage[0], tiling.stage[1], 1))
        .build()
        .map_err(|e| anyhow::anyhow!("kernel spec {spec}: {e}"))?;
    // A device that reports no streaming multiprocessors (Metal) counts its cubes from the
    // problem, as cubek's own inference does there.
    let count = |usage| match multiprocessors {
        Some(num_sms) => CubeCountStrategy::Sm {
            cubes_first: true,
            num_sms,
            sm_usage: usage,
        },
        None => CubeCountStrategy::FromProblem,
    };
    let hypercube = HypercubeBlueprint::builder()
        .global_order(match tiling.order {
            CubeOrder::RowMajor => GlobalOrder::RowMajor,
            CubeOrder::ColMajor => GlobalOrder::ColMajor,
            CubeOrder::SwizzleRow(width) => GlobalOrder::SwizzleRow(width),
            CubeOrder::SwizzleCol(width) => GlobalOrder::SwizzleCol(width),
        })
        .cube_count_strategy(match tiling.count {
            CubeCount::FromProblem => CubeCountStrategy::FromProblem,
            CubeCount::SmExact => count(SmAllocation::Exact),
            CubeCount::SmFull => count(SmAllocation::Full),
            CubeCount::Flattened => CubeCountStrategy::Flattened,
            CubeCount::Spread => CubeCountStrategy::Spread,
        })
        .build();
    // The bounds are checked where the problem does not fill whole stages, as cubek's own
    // `TilingBlueprint::builder` decides it.
    let [m, n, k] = problem.map(|v| v as u32);
    let matmul = TilingBlueprint {
        plane_dim: if plane == 0 { 32 } else { plane },
        tile_matmul: match spec.kind {
            TileKind::Cmma => TileMatmulKind::Cmma,
            TileKind::Mma => TileMatmulKind::Mma,
            TileKind::Register => TileMatmulKind::Register,
            TileKind::PlaneVec => TileMatmulKind::PlaneVec,
            TileKind::Interleaved => TileMatmulKind::Interleaved,
        },
        tiling_scheme: scheme,
        swizzle_modes: SwizzleModes::default(),
        partition_buffering: if tiling.double_buffering {
            PartitionBuffering::Double
        } else {
            PartitionBuffering::Single
        },
        loading_precompute_strategy: if tiling.precompute {
            LoadingPrecomputeStrategy::Always
        } else {
            LoadingPrecomputeStrategy::Never
        },
        reader_mode: if tiling.strict {
            ReaderMode::Strict
        } else {
            ReaderMode::Relaxed
        },
        load_flows: LoadFlows::default(),
        hypercube_blueprint: hypercube,
        lhs_layout: MatrixLayout::RowMajor,
        rhs_layout: MatrixLayout::ColMajor,
        check_m_bounds: !m.is_multiple_of(scheme.elements_per_stage_along_m()),
        check_n_bounds: !n.is_multiple_of(scheme.elements_per_stage_along_n()),
        check_k_bounds: !k.is_multiple_of(scheme.elements_per_stage_along_k()),
    };
    Ok(Strategy::Forced {
        algorithm,
        blueprint: ConvBlueprint::Forward(ForwardBlueprint {
            matmul,
            dimensionality: Dimensionality::Dim3,
            has_bias: false,
        }),
    })
}

/// The weights of a convolution as the matrix `matmul` multiplies by: `[O, C, k, k, k]`
/// values in, `[k*k*k*C, O]` values out, the row of kernel offset `j` (depth, height,
/// width order) and input channel `c` being `j*C + c`.
pub fn weight_matrix(values: &[f32], out: usize, input: usize, k: usize) -> Vec<f32> {
    let taps = k * k * k;
    assert_eq!(values.len(), out * input * taps);
    let mut matrix = vec![0f32; values.len()];
    for o in 0..out {
        for c in 0..input {
            for j in 0..taps {
                matrix[(j * input + c) * out + o] = values[(o * input + c) * taps + j];
            }
        }
    }
    matrix
}

/// The weights of a convolution with the input channels last, as Burn's kernels read
/// them: `[O, C, k, k, k]` values in, `[O, k, k, k, C]` values out.
pub fn weight_channels_last(values: &[f32], out: usize, input: usize, k: usize) -> Vec<f32> {
    let taps = k * k * k;
    assert_eq!(values.len(), out * input * taps);
    let mut last = vec![0f32; values.len()];
    for o in 0..out {
        for c in 0..input {
            for j in 0..taps {
                last[(o * taps + j) * input + c] = values[(o * input + c) * taps + j];
            }
        }
    }
    last
}

/// Output length of a 3-wide kernel with padding 1 along an axis of `length`.
fn output_length(length: usize, stride: usize) -> usize {
    (length - 1) / stride + 1
}

/// For each output position of the output planes `planes` (row-major over depth, height,
/// width) and each of the 27 kernel offsets (depth, height, width order): the input
/// position it reads, row-major over the input's depth, height and width, or
/// `depth*height*width` where the kernel reaches outside the input. That last index is the
/// row of zeros `conv3d_matmul` appends, which is the padding of 1.
pub fn gather_indices(input: [usize; 3], stride: [usize; 3], planes: Range<usize>) -> Vec<i64> {
    let [d, h, w] = input;
    let outside = (d * h * w) as i64;
    let (oh, ow) = (output_length(h, stride[1]), output_length(w, stride[2]));
    let mut indices = Vec::with_capacity(planes.len() * oh * ow * 27);
    // `position + offset` is one more than the input index, so 0 and length + 1 are outside.
    let inside = |shifted: usize, length: usize| (1..=length).contains(&shifted);
    for z in planes {
        for y in 0..oh {
            for x in 0..ow {
                for kd in 0..3 {
                    for kh in 0..3 {
                        for kw in 0..3 {
                            let (iz, iy, ix) =
                                (z * stride[0] + kd, y * stride[1] + kh, x * stride[2] + kw);
                            indices.push(if inside(iz, d) && inside(iy, h) && inside(ix, w) {
                                (((iz - 1) * h + iy - 1) * w + ix - 1) as i64
                            } else {
                                outside
                            });
                        }
                    }
                }
            }
        }
    }
    indices
}

/// The index tensors of `conv3d_matmul`, made once for each input size and stride and kept
/// on the device. `limit` is the most elements one im2col matrix may have; a convolution
/// whose matrix would be larger is computed a few output planes at a time.
pub struct Gathers<B: Backend> {
    limit: usize,
    #[allow(clippy::type_complexity)]
    made: RefCell<HashMap<([usize; 3], [usize; 3], usize), Rc<Vec<(usize, Tensor<B, 1, Int>)>>>>,
}
/// 2^26 float32 values, 256 MiB: a matrix of 16 x 128 x 128 positions by 27 x 48 values
/// (1.3 GiB whole) then goes in six pieces.
pub const IM2COL_LIMIT: usize = 1 << 26;
impl<B: Backend> Gathers<B> {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            made: RefCell::new(HashMap::new()),
        }
    }
    /// The pieces for an input of `input` (depth, height, width) with `per_position` values
    /// to a position (27 times the channels times the batch): each piece's count of output
    /// planes and its indices.
    #[allow(clippy::type_complexity)]
    fn pieces(
        &self,
        input: [usize; 3],
        stride: [usize; 3],
        per_position: usize,
        device: &B::Device,
    ) -> Rc<Vec<(usize, Tensor<B, 1, Int>)>> {
        let od = output_length(input[0], stride[0]);
        let per_plane =
            output_length(input[1], stride[1]) * output_length(input[2], stride[2]) * per_position;
        let planes = (self.limit / per_plane).clamp(1, od);
        self.made
            .borrow_mut()
            .entry((input, stride, planes))
            .or_insert_with(|| {
                Rc::new(
                    (0..od)
                        .step_by(planes)
                        .map(|first| {
                            let last = (first + planes).min(od);
                            let indices = gather_indices(input, stride, first..last);
                            let count = indices.len();
                            (
                                last - first,
                                Tensor::from_data(TensorData::new(indices, [count]), device),
                            )
                        })
                        .collect(),
                )
            })
            .clone()
    }
}

/// A 3D convolution as im2col and one matrix product for each piece: kernel 3 with padding
/// 1 and any stride, or kernel 1. `x` is `[B,C,D,H,W]`, `matrix` is `weight_matrix`'s
/// `[k*k*k*C, O]`; the result is `[B,O,D',H',W']`, stored channels last as Burn's own
/// convolutions leave theirs.
pub fn conv3d_matmul<B: ConvBackend>(
    x: Tensor<B, 5>,
    matrix: Tensor<B, 2>,
    bias: Option<Tensor<B, 1>>,
    k: usize,
    stride: [usize; 3],
    gathers: &Gathers<B>,
    kernel: &ProductKernel,
) -> Result<Tensor<B, 5>> {
    let [batch, channels, d, h, w] = x.dims();
    let [rows, out] = matrix.dims();
    let supported = k == 3 || (k == 1 && stride == [1; 3]);
    if !supported || rows != k * k * k * channels {
        bail!(
            "matmul convolution: kernel {k}, stride {stride:?}, {rows} matrix rows for {channels} channels"
        );
    }
    let device = x.device();
    // Channels last, one row a position: [B, D*H*W, C].
    let positions = x
        .permute([0, 2, 3, 4, 1])
        .reshape([batch, d * h * w, channels]);
    let output = if k == 1 {
        product(
            positions.reshape([batch * d * h * w, channels]),
            matrix,
            kernel,
        )?
        .reshape([batch, d, h, w, out])
    } else {
        let (oh, ow) = (output_length(h, stride[1]), output_length(w, stride[2]));
        // One more row, of zeros, for the neighbours outside the input.
        let padded = Tensor::cat(
            vec![positions, Tensor::zeros([batch, 1, channels], &device)],
            1,
        );
        let pieces = gathers.pieces([d, h, w], stride, 27 * channels * batch, &device);
        let mut parts = Vec::new();
        for (planes, indices) in pieces.iter() {
            let rows = padded
                .clone()
                .select(1, indices.clone())
                .reshape([batch * planes * oh * ow, 27 * channels]);
            let part =
                product(rows, matrix.clone(), kernel)?.reshape([batch, *planes, oh, ow, out]);
            parts.push(part);
        }
        if parts.len() == 1 {
            parts.remove(0)
        } else {
            Tensor::cat(parts, 1)
        }
    };
    let output = match bias {
        Some(bias) => output.add(bias.reshape([1, 1, 1, 1, out])),
        None => output,
    };
    Ok(output.permute([0, 4, 1, 2, 3]))
}

/// A 1x1x1 convolution of a channels-last tensor as one matrix product: `x` is
/// `[B,D,H,W,C]`, `matrix` is `weight_matrix`'s `[C, O]`, the result is `[B,D,H,W,O]`.
/// Nothing is moved: a position's channels are already a row.
pub fn conv1x1_last<B: ConvBackend>(
    x: Tensor<B, 5>,
    matrix: Tensor<B, 2>,
    bias: Option<Tensor<B, 1>>,
    kernel: &ProductKernel,
) -> Result<Tensor<B, 5>> {
    let [batch, d, h, w, channels] = x.dims();
    let [rows, out] = matrix.dims();
    if rows != channels {
        bail!("1x1x1 convolution: {rows} matrix rows for {channels} channels");
    }
    let output = product(x.reshape([batch * d * h * w, channels]), matrix, kernel)?
        .reshape([batch, d, h, w, out]);
    Ok(match bias {
        Some(bias) => output.add(bias.reshape([1, 1, 1, 1, out])),
        None => output,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() -> Result<()> {
        for name in ConvChoice::NAMES {
            assert_eq!(ConvChoice::parse(name)?.name(), name);
        }
        assert!(ConvChoice::parse("gemm").is_err());
        assert!(ConvChoice::parse("").is_err());
        Ok(())
    }

    #[test]
    fn precision_names_and_the_kernel_half_runs() -> Result<()> {
        for name in Precision::NAMES {
            assert_eq!(Precision::parse(name)?.name(), name);
        }
        assert!(Precision::parse("float16").is_err());
        assert!(Precision::parse("").is_err());
        // In float32 the kernel asked for is the kernel used.
        for name in ConvChoice::NAMES {
            let conv = ConvChoice::parse(name)?;
            assert_eq!(resolve(Precision::Float32, conv)?, conv);
        }
        // Half has one kernel; a float32 kernel is refused by name.
        assert_eq!(
            resolve(Precision::Half, ConvChoice::Auto)?,
            ConvChoice::ImplicitGemm
        );
        assert_eq!(
            resolve(Precision::Half, ConvChoice::ImplicitGemm)?,
            ConvChoice::ImplicitGemm
        );
        for conv in [ConvChoice::Direct, ConvChoice::Matmul] {
            let error = resolve(Precision::Half, conv).unwrap_err().to_string();
            assert!(error.contains(conv.name()) && error.contains("float32 kernel"));
        }
        // Split has half's kernel and refuses what half refuses, under its own name.
        assert_eq!(Precision::parse("split")?, Precision::Split);
        for conv in [ConvChoice::Auto, ConvChoice::ImplicitGemm] {
            assert_eq!(resolve(Precision::Split, conv)?, ConvChoice::ImplicitGemm);
        }
        for conv in [ConvChoice::Direct, ConvChoice::Matmul] {
            let error = resolve(Precision::Split, conv).unwrap_err().to_string();
            assert!(error.contains("--precision split") && error.contains(conv.name()));
        }
        Ok(())
    }

    #[test]
    fn weight_channels_last_hand_worked() {
        // Two outputs, three channels, kernel 1: nothing moves.
        let values: Vec<f32> = (0..6).map(|i| i as f32).collect();
        assert_eq!(weight_channels_last(&values, 2, 3, 1), values);
        // Kernel 3, two outputs, two channels: value 1000*o + 100*c + j lands at
        // (o, j, c), index (o*27 + j)*2 + c.
        let values: Vec<f32> = (0..2 * 2 * 27)
            .map(|i| (1000 * (i / 54) + 100 * (i / 27 % 2) + i % 27) as f32)
            .collect();
        let last = weight_channels_last(&values, 2, 2, 3);
        for (index, &value) in last.iter().enumerate() {
            let (o, j, c) = (index / 54, index / 2 % 27, index % 2);
            assert_eq!(value, (1000 * o + 100 * c + j) as f32);
        }
    }

    #[test]
    fn weight_matrix_hand_worked() {
        // Two outputs, one input channel, kernel 1: [O,C] -> [C,O] is the same order.
        assert_eq!(weight_matrix(&[5.0, 7.0], 2, 1, 1), [5.0, 7.0]);
        // One output, two channels, kernel 1.
        assert_eq!(weight_matrix(&[5.0, 7.0], 1, 2, 1), [5.0, 7.0]);
        // Two outputs, two channels, kernel 1: value 10*o + c lands in row c, column o.
        assert_eq!(
            weight_matrix(&[0.0, 1.0, 10.0, 11.0], 2, 2, 1),
            [0.0, 10.0, 1.0, 11.0]
        );
        // Kernel 3, two outputs, two channels: value 1000*o + 100*c + j lands in row
        // j*2 + c, column o.
        let values: Vec<f32> = (0..2 * 2 * 27)
            .map(|i| (1000 * (i / 54) + 100 * (i / 27 % 2) + i % 27) as f32)
            .collect();
        let matrix = weight_matrix(&values, 2, 2, 3);
        for (row, pair) in matrix.chunks(2).enumerate() {
            let (j, c) = (row / 2, row % 2);
            assert_eq!(pair, [(100 * c + j) as f32, (1000 + 100 * c + j) as f32]);
        }
    }

    #[test]
    fn gather_indices_hand_worked() {
        // A 2 x 2 x 2 input, stride 1: positions 0..8, and 8 for outside. The output
        // position (0,0,0) reads offsets (kd,kh,kw) at input (kd-1, kh-1, kw-1): inside only
        // for offsets 1 and 2 on each axis.
        let all = gather_indices([2, 2, 2], [1, 1, 1], 0..2);
        assert_eq!(all.len(), 8 * 27);
        let first = &all[..27];
        for kd in 0..3 {
            for kh in 0..3 {
                for kw in 0..3 {
                    let expected = if kd >= 1 && kh >= 1 && kw >= 1 {
                        ((kd - 1) * 4 + (kh - 1) * 2 + kw - 1) as i64
                    } else {
                        8
                    };
                    assert_eq!(first[(kd * 3 + kh) * 3 + kw], expected, "{kd} {kh} {kw}");
                }
            }
        }
        // The centre offset (1,1,1), the 13th, reads the position itself.
        for position in 0..8 {
            assert_eq!(all[position * 27 + 13], position as i64);
        }
        // The last position (1,1,1) reads outside for any offset of 2.
        let last = &all[7 * 27..];
        assert_eq!(last[0], 0);
        assert_eq!(last[13], 7);
        assert_eq!(last[26], 8);
        assert_eq!(last.iter().filter(|&&i| i == 8).count(), 27 - 8);
        // A piece of the planes is that slice of the whole.
        assert_eq!(gather_indices([2, 2, 2], [1, 1, 1], 1..2), all[4 * 27..]);
        // Stride (1,2,2) on 2 x 4 x 4: 2 x 2 x 2 outputs; output (0,1,1) is centred on the
        // input (0,2,2), index 10, and its offset (1,0,0) reads (0,1,1), index 5.
        let strided = gather_indices([2, 4, 4], [1, 2, 2], 0..2);
        assert_eq!(strided.len(), 8 * 27);
        assert_eq!(strided[3 * 27 + 13], 10);
        assert_eq!(strided[3 * 27 + 9], 5);
        // Stride 2 on every axis of 4 x 4 x 4: output (1,1,1) is centred on (2,2,2), index
        // 42, and its last offset reads (3,3,3), index 63.
        let strided = gather_indices([4, 4, 4], [2, 2, 2], 0..2);
        assert_eq!(strided[7 * 27 + 13], 42);
        assert_eq!(strided[7 * 27 + 26], 63);
        // A single position: only the centre is inside.
        let single = gather_indices([1, 1, 1], [1, 1, 1], 0..1);
        assert_eq!(single.iter().filter(|&&i| i == 1).count(), 26);
        assert_eq!(single[13], 0);
    }
}
