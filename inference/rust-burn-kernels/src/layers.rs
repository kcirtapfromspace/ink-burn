//! What a model declares of itself (`Model`: its 3x3x3 convolutions, its GroupNorms, its
//! 1x1x1 convolutions and upsamplings), the plan that says which kernel each layer runs as
//! (`HalfPlan`), and the model's 3x3x3 convolutions timed one at a time on the tensor
//! cores, each as any kernel cubek can be asked for (`conv::KernelSpec`), with a search for
//! the fastest tiling of each.
//!
//! `layers` (`search`) is the search. It does no work on the device itself: it starts
//! `layers-eval`, which makes one layer's operands, runs the kernels it is given and
//! prints one line for each. That is the program itself, started again with `layers-eval`
//! as its first argument: a program that calls `search` (or `plan::plan`) hands such a
//! call to `evaluate_command`. A kernel the device cannot launch is an error on its line; a kernel that brings
//! the device's server down ends that process, and the search then notes it and starts
//! another for the kernels left. So one bad tiling costs one line, not the run.
//!
//! Every kernel's result is read back and compared with the result of the kernel the
//! network uses by default (`KernelSpec::default()`, which the tests hold to the
//! definition): a kernel counts only if the two agree, and the record says whether they
//! are the same to the bit.
use crate::{
    backend,
    conv::{ConvBackend, CubeCount, CubeOrder, KernelSpec, Loading, TileKind, Tiling},
    split_mix,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use burn_tensor::{FloatDType, Tensor, TensorData};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Command, Stdio},
    sync::mpsc,
    time::{Duration, Instant},
};

/// One of a model's 3x3x3 convolutions (padding 1, no bias) at full size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    /// The name a plan and the records know it by.
    pub name: &'static str,
    pub channels: usize,
    pub out: usize,
    pub stride: [usize; 3],
    /// Depth, height and width of the input.
    pub input: [usize; 3],
    /// How many times a forward pass runs it.
    pub calls: usize,
}
impl Layer {
    pub fn output(&self) -> [usize; 3] {
        [0, 1, 2].map(|axis| (self.input[axis] - 1) / self.stride[axis] + 1)
    }
    /// Rows, columns and depth of the matrix product the convolution is, for `batch`
    /// samples: output positions, output channels, 27 times the input channels.
    pub fn problem(&self, batch: usize) -> [usize; 3] {
        [
            batch * self.output().iter().product::<usize>(),
            self.out,
            27 * self.channels,
        ]
    }
    pub fn multiply_adds(&self, batch: usize) -> f64 {
        self.problem(batch).iter().map(|&v| v as f64).product()
    }
}
/// A layer of a model's table.
pub const fn layer(
    name: &'static str,
    channels: usize,
    out: usize,
    stride: [usize; 3],
    input: [usize; 3],
    calls: usize,
) -> Layer {
    Layer {
        name,
        channels,
        out,
        stride,
        input,
        calls,
    }
}
/// The layer of `layers` named, or numbered from 0.
pub fn layer_index(layers: &[Layer], name: &str) -> Result<usize> {
    if let Some(index) = layers.iter().position(|l| l.name == name) {
        return Ok(index);
    }
    match name.parse::<usize>() {
        Ok(index) if index < layers.len() => Ok(index),
        _ => bail!(
            "layer must be 0 to {} or one of: {}",
            layers.len().saturating_sub(1),
            names(layers)
        ),
    }
}
/// The layers' names, with commas between.
fn names(layers: &[Layer]) -> String {
    let names: Vec<&str> = layers.iter().map(|l| l.name).collect();
    names.join(", ")
}

/// What a model declares of itself, at the size it runs at. The search, the plan and the
/// self-check work from this and know no model of their own.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    /// The program's name, as the `tool` of its records says it (`NAME layers`,
    /// `NAME norms`, `NAME plan`).
    pub name: String,
    /// The 3x3x3 convolutions, in the order the forward pass meets them. A plan names a
    /// kernel for each.
    pub layers: Vec<Layer>,
    /// The GroupNorms with SiLU.
    pub norms: Vec<Norm>,
    /// The 1x1x1 convolutions and the upsamplings, in the order the self-check runs them.
    pub others: Vec<Other>,
}
/// A path of a model that is neither a 3x3x3 convolution nor a GroupNorm.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Other {
    Pointwise(Pointwise),
    Upsampling(Upsampling),
}
/// One of a model's 1x1x1 convolutions (stride 1) at full size.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pointwise {
    pub name: String,
    pub channels: usize,
    pub out: usize,
    /// Depth, height and width of the input.
    pub input: [usize; 3],
    pub bias: bool,
}
/// One of a model's upsamplings at full size: `channels` channels from `from` (depth,
/// height, width) to `to`, each axis keeping its length or doubling it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Upsampling {
    pub channels: usize,
    pub from: [usize; 3],
    pub to: [usize; 3],
}

/// Which kernels compute GroupNorm with SiLU in the half network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormKind {
    /// Burn's tensor operations (`ops::group_norm_silu_last`), the convolution casting
    /// the result to float16.
    Operations,
    /// This port's CubeCL kernels (`norm`), the result written in float16 where a 3x3x3
    /// convolution follows.
    Fused,
}
impl NormKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Operations => "ops",
            Self::Fused => "fused",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "ops" => Self::Operations,
            "fused" => Self::Fused,
            _ => bail!("norm must be ops or fused"),
        })
    }
}
/// How a half network brings a tensor to twice its size. A model whose upsampling stands
/// beside a 1x1x1 convolution that changes the channels has three ways; a model without
/// such a convolution has two, and takes `UpFirst` as `Fused`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UpsampleKind {
    /// Burn's tensor operations (`ops::upsample_to_last`), then the 1x1x1 convolution.
    Operations,
    /// This port's one CubeCL kernel (`resize`), then the 1x1x1 convolution.
    Fused,
    /// The 1x1x1 convolution first, on the small tensor, then the one kernel on half the
    /// channels. The two are linear and act on different axes, so in exact arithmetic the
    /// result is the same; in float32 it rounds differently.
    UpFirst,
}
impl UpsampleKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Operations => "ops",
            Self::Fused => "fused",
            Self::UpFirst => "up-first",
        }
    }
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "ops" => Self::Operations,
            "fused" => Self::Fused,
            "up-first" => Self::UpFirst,
            _ => bail!("upsample must be ops, fused or up-first"),
        })
    }
}
/// What `--precision half` leaves open and a run may choose: GroupNorm's kernels, the
/// upsampling, and the kernel of each of the model's 3x3x3 layers. The default is Burn's
/// operations, and cubek's own tiling for every layer. Split takes the same plans.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HalfPlan {
    pub norm: NormKind,
    pub upsample: UpsampleKind,
    /// The model's 3x3x3 layers, in the model's order. With none (`HalfPlan::default()`)
    /// every 3x3x3 convolution runs as the default kernel.
    pub layers: Vec<Layer>,
    /// The kernel of each layer: `kernels[i]` is that of `layers[i]`.
    pub kernels: Vec<KernelSpec>,
}
impl Default for HalfPlan {
    fn default() -> Self {
        Self::for_layers(&[])
    }
}
impl HalfPlan {
    /// The default plan of a model with these layers: Burn's operations for GroupNorm and
    /// for the upsampling, cubek's own tiling for every layer.
    pub fn for_layers(layers: &[Layer]) -> Self {
        Self {
            norm: NormKind::Operations,
            upsample: UpsampleKind::Operations,
            layers: layers.to_vec(),
            kernels: vec![
                KernelSpec {
                    loading: Loading::SyncCyclic,
                    kind: TileKind::Cmma,
                    tiling: None,
                };
                layers.len()
            ],
        }
    }
    /// The plan of the fused kernels on any GPU backend: the fused GroupNorm, a 1x1x1
    /// convolution beside an upsampling before the fused upsampling, cubek's own tilings.
    pub fn fused(layers: &[Layer]) -> Self {
        Self {
            norm: NormKind::Fused,
            upsample: UpsampleKind::UpFirst,
            ..Self::for_layers(layers)
        }
    }
    /// Whether this is the default plan of its layers: nothing chosen. It is the one plan
    /// a float32 network takes.
    pub fn is_default(&self) -> bool {
        *self == Self::for_layers(&self.layers)
    }
    /// The plan in the file `path` (`from_record`) for a model with these layers, with
    /// the file it came from.
    pub fn from_file(layers: &[Layer], path: &str) -> Result<(Self, PlanFile)> {
        let bytes = std::fs::read(path).with_context(|| format!("Opening the plan file {path}"))?;
        let record: Value = serde_json::from_slice(&bytes)
            .with_context(|| format!("The plan file {path} is not JSON"))?;
        let plan =
            Self::from_record(layers, &record).with_context(|| format!("The plan file {path}"))?;
        let file = PlanFile {
            path: path.into(),
            sha256: format!("{:x}", Sha256::digest(&bytes)),
            plan: plan.clone(),
        };
        Ok((plan, file))
    }
    /// A plan from the object `record` writes (the `half_plan` of a run's record, or a file
    /// `plan::plan` wrote): `norm`, `upsample`, and `kernels` with a kernel for each of
    /// the model's layers by name. Other fields beside these three are ignored. A missing
    /// field, a missing layer, a name in `kernels` that is no layer and a kernel that does
    /// not parse are errors that name it.
    pub fn from_record(layers: &[Layer], record: &Value) -> Result<Self> {
        let text = |field: &str| {
            record[field]
                .as_str()
                .with_context(|| format!("a plan has a text field {field}"))
        };
        let norm = NormKind::parse(text("norm")?)?;
        let upsample = UpsampleKind::parse(text("upsample")?)?;
        let named = record["kernels"]
            .as_object()
            .context("a plan has a field kernels, with a kernel for each layer by name")?;
        if let Some(unknown) = named
            .keys()
            .find(|name| layers.iter().all(|l| l.name != name.as_str()))
        {
            bail!(
                "kernels names {unknown}, which is no layer; the layers are: {}",
                names(layers)
            );
        }
        let mut kernels = Self::for_layers(layers).kernels;
        for (kernel, layer) in kernels.iter_mut().zip(layers) {
            let spec = named
                .get(layer.name)
                .with_context(|| format!("kernels has no layer {}", layer.name))?
                .as_str()
                .with_context(|| format!("the kernel of layer {} is not text", layer.name))?;
            *kernel = KernelSpec::parse(spec)
                .with_context(|| format!("the kernel of layer {}", layer.name))?;
        }
        Ok(Self {
            norm,
            upsample,
            layers: layers.to_vec(),
            kernels,
        })
    }
    /// Sets one layer's kernel from `NAME=KERNEL`.
    pub fn set_kernel(&mut self, assignment: &str) -> Result<()> {
        let (name, spec) = assignment
            .split_once('=')
            .context("a layer's kernel is given as NAME=KERNEL")?;
        let index = layer_index(&self.layers, name)?;
        self.kernels[index] = KernelSpec::parse(spec)?;
        Ok(())
    }
    /// The kernel of the model's 3x3x3 convolution of this shape, if it has one: that of
    /// the layer with these channels and this stride whose input is `input` (depth, height,
    /// width); if no such layer has that input (a pass at another size), that of the first
    /// layer with these channels and this stride.
    pub fn kernel(
        &self,
        channels: usize,
        out: usize,
        stride: [usize; 3],
        input: [usize; 3],
    ) -> Option<&KernelSpec> {
        let shape = |l: &Layer| l.channels == channels && l.out == out && l.stride == stride;
        let index = self
            .layers
            .iter()
            .position(|l| shape(l) && l.input == input)
            .or_else(|| self.layers.iter().position(shape))?;
        self.kernels.get(index)
    }
    pub fn record(&self) -> Value {
        let kernels: serde_json::Map<String, Value> = self
            .layers
            .iter()
            .zip(&self.kernels)
            .map(|(layer, spec)| (layer.name.to_string(), spec.to_string().into()))
            .collect();
        json!({"norm": self.norm.name(), "upsample": self.upsample.name(), "kernels": kernels})
    }
}
/// The file a run's plan was read from (`--plan @FILE`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanFile {
    pub path: PathBuf,
    pub sha256: String,
    /// The plan as the file gives it.
    pub plan: HalfPlan,
}
impl PlanFile {
    /// What a record says of it: the path, the file's SHA-256, and whether the run's plan
    /// is no longer the file's (`--norm`, `--upsample` or `--kernel` came after it).
    pub fn record(&self, run: &HalfPlan) -> Value {
        json!({
            "path": self.path,
            "sha256": self.sha256,
            "changed_after_reading": *run != self.plan,
        })
    }
}

/// Deterministic values in -1..1.
fn noise(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| (split_mix(&mut state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0)
        .collect()
}
fn values<B: ConvBackend>(t: Tensor<B, 5>) -> Result<Vec<f32>> {
    t.into_data()
        .convert::<f32>()
        .into_vec::<f32>()
        .map_err(|e| anyhow!("reading a result back: {e:?}"))
}

#[derive(Clone, Debug)]
pub struct EvalOptions {
    pub backend: String,
    pub tune_cache: Option<PathBuf>,
    pub layer: usize,
    pub batch_size: usize,
    /// Timed calls of each kernel, after its first call and two more that are not timed.
    pub repeat: usize,
    pub specs: Vec<KernelSpec>,
}
struct Evaluate<'a>(&'a Model, &'a EvalOptions);
impl backend::Job for Evaluate<'_> {
    type Output = ();
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<()> {
        let o = self.1;
        let layer = &self.0.layers[o.layer];
        let [d, h, w] = layer.input;
        let (channels, out, taps) = (layer.channels, layer.out, 27 * layer.channels);
        let half = |values: Vec<f32>, shape: [usize; 5]| -> Tensor<B, 5> {
            Tensor::<B, 5>::from_data(TensorData::new(values, shape), &device).cast(FloatDType::F16)
        };
        let x = half(
            noise(o.batch_size * d * h * w * channels, 900 + o.layer as u64),
            [o.batch_size, d, h, w, channels],
        );
        // Weights of the spread a trained layer's have: the result is of order one.
        let spread = 3.0 / (taps as f32).sqrt();
        let weight = half(
            noise(out * taps, 920 + o.layer as u64)
                .iter()
                .map(|v| v * spread)
                .collect(),
            [out, 3, 3, 3, channels],
        );
        let reference = values(B::tensor_core_conv3d(
            x.clone(),
            weight.clone(),
            layer.stride,
        )?)?;
        let scale = reference.iter().fold(0f32, |a, v| a.max(v.abs()));
        ensure!(
            scale.is_finite() && scale > 0.0,
            "the reference result is empty or not finite"
        );
        // What a wait costs when nothing is pending.
        let mut waits = Vec::new();
        for _ in 0..20 {
            let start = Instant::now();
            B::finish(&device)?;
            waits.push(start.elapsed().as_secs_f64());
        }
        waits.sort_by(f64::total_cmp);
        say(
            "INFO",
            &json!({"backend_used": used, "hardware": B::hardware(&device), "layer": layer.name,
                "reference": KernelSpec::default().to_string(), "reference_greatest_value": scale,
                "idle_wait_seconds": crate::median(&waits), "calls_a_timing": BURST}),
        );
        for spec in &o.specs {
            println!("BEGIN\t{spec}");
            std::io::stdout().flush()?;
            let measured = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                measure::<B>(&device, &x, &weight, layer, spec, o.repeat, &reference)
            }));
            let mut record = match measured {
                Ok(Ok(record)) => record,
                Ok(Err(error)) => json!({"ok": false, "error": format!("{error:#}")}),
                Err(panic) => {
                    let message = panic
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| panic.downcast_ref::<&str>().map(|s| s.to_string()))
                        .unwrap_or_else(|| "no message".into());
                    json!({"ok": false, "error": format!("panicked: {message}")})
                }
            };
            record["spec"] = spec.to_string().into();
            say("RESULT", &record);
            // A kernel that failed after it was launched (a compilation error on the
            // device, a panic) leaves CubeCL's server in a state nothing more can be
            // trusted in: end here, and `layers` starts another process for the rest.
            let error = record["error"].as_str().unwrap_or_default();
            if error.contains("invalid state")
                || error.contains("panicked")
                || error.contains("waiting for the device")
            {
                std::process::exit(3);
            }
        }
        Ok(())
    }
}
fn say(word: &str, record: &Value) {
    println!("{word}\t{record}");
    let _ = std::io::stdout().flush();
}
/// Calls timed between two waits for the device. Waiting has a cost of its own (about a
/// millisecond on CUDA with CubeCL 0.10, measured by the first job of the fourth stage:
/// a layer timed one call a wait read that much longer than in the profile of a window),
/// so a timing is `BURST` calls and one wait, divided by `BURST`.
pub const BURST: usize = 8;

/// One kernel on one layer: its first call (which compiles it), its result against the
/// reference, then `repeat` timings of `BURST` calls and a wait.
fn measure<B: ConvBackend>(
    device: &B::Device,
    x: &Tensor<B, 5>,
    weight: &Tensor<B, 5>,
    layer: &Layer,
    spec: &KernelSpec,
    repeat: usize,
    reference: &[f32],
) -> Result<Value> {
    let call = || B::tensor_core_conv3d_as(x.clone(), weight.clone(), layer.stride, spec);
    let start = Instant::now();
    let first = call()?;
    B::finish(device)?;
    let first_seconds = start.elapsed().as_secs_f64();
    let got = values(first)?;
    ensure!(got.len() == reference.len(), "the result has another size");
    let (mut greatest, mut differing) = (0f32, 0usize);
    for (a, b) in got.iter().zip(reference) {
        // A value that is not a number differs from everything.
        let difference = (a - b).abs();
        if difference.is_nan() {
            greatest = f32::INFINITY;
        }
        greatest = greatest.max(difference);
        differing += usize::from(a.to_bits() != b.to_bits());
    }
    for _ in 0..2 {
        drop(call()?);
        B::finish(device)?;
    }
    let (mut seconds, mut asked) = (Vec::new(), Vec::new());
    for _ in 0..repeat {
        let start = Instant::now();
        for _ in 0..BURST {
            // How long the call itself takes: the host's share of a launch.
            let call_start = Instant::now();
            let result = call()?;
            asked.push(call_start.elapsed().as_secs_f64());
            drop(result);
        }
        B::finish(device)?;
        seconds.push(start.elapsed().as_secs_f64() / BURST as f64);
    }
    let mut sorted = seconds.clone();
    sorted.sort_by(f64::total_cmp);
    asked.sort_by(f64::total_cmp);
    Ok(json!({
        "ok": true,
        "first_seconds": first_seconds,
        "seconds": seconds,
        "median_seconds": crate::median(&sorted),
        "least_seconds": sorted[0],
        "median_host_seconds": crate::median(&asked),
        "greatest_difference": greatest,
        "values_differing": differing,
        "values": got.len(),
    }))
}
/// `layers-eval`: one layer of `model`, the kernels given, a line for each on standard
/// output.
pub fn evaluate(model: &Model, o: &EvalOptions) -> Result<()> {
    ensure!(o.layer < model.layers.len(), "no such layer");
    ensure!(
        o.batch_size > 0 && o.repeat > 0,
        "batch-size and repeat must be positive"
    );
    backend::check(&o.backend, o.tune_cache.as_deref())?;
    backend::run(&o.backend, o.tune_cache.as_deref(), Evaluate(model, o))
}
/// `layers-eval` from its command line (what follows the word `layers-eval`): what
/// `search` starts, one process for a run of kernels on one layer. A program that calls
/// `search` or `plan::plan` hands its arguments here when the first of them is
/// `layers-eval`.
pub fn evaluate_command(model: &Model, arguments: &[String]) -> Result<()> {
    let mut o = EvalOptions {
        backend: "cuda".into(),
        tune_cache: None,
        layer: 0,
        batch_size: 1,
        repeat: 8,
        specs: Vec::new(),
    };
    for pair in arguments.chunks(2) {
        let [flag, value] = pair else {
            bail!("Missing flag value");
        };
        match flag.as_str() {
            "--backend" => o.backend = value.into(),
            "--layer" => o.layer = layer_index(&model.layers, value)?,
            "--batch-size" => o.batch_size = value.parse()?,
            "--repeat" => o.repeat = value.parse()?,
            "--spec" => o.specs.push(KernelSpec::parse(value)?),
            "--tune-cache" => o.tune_cache = Some(value.into()),
            _ => bail!("Unknown flag: {flag}"),
        }
    }
    evaluate(model, &o)
}

#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub backend: String,
    pub tune_cache: Option<PathBuf>,
    /// The layers to search, by their place in the model's table; none for all of them.
    pub layers: Vec<usize>,
    pub batch_size: usize,
    pub repeat: usize,
    /// Kernels to time on every layer besides the default one.
    pub specs: Vec<KernelSpec>,
    /// Also time every loading strategy with both tensor-core instructions, tiling inferred.
    pub survey: bool,
    /// Rounds of the search for a faster tiling; 0 for none.
    pub generations: usize,
    /// No new round of the search starts on a layer after this many seconds on it.
    pub budget_seconds: f64,
    /// A process that prints nothing for this long is stopped.
    pub stall_seconds: u64,
}
impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            backend: "cuda".into(),
            tune_cache: None,
            layers: Vec::new(),
            batch_size: 1,
            repeat: 8,
            specs: Vec::new(),
            survey: false,
            generations: 0,
            budget_seconds: 90.0,
            stall_seconds: 180,
        }
    }
}

/// The fragment sizes cubek knows for float16 on the tensor cores.
const TILES: [[u32; 3]; 3] = [[16, 16, 16], [32, 8, 16], [8, 32, 16]];
/// Whether a tiling can be worth launching for a product of `m` rows and `n` columns:
/// the cube's columns divide the problem's (no column is computed and thrown away), a
/// plane keeps at most 16 results in its registers, a cube has at most `planes` planes and
/// its two operands fit in `shared` bytes of shared memory as float16.
pub fn fits(t: &Tiling, m: usize, n: usize, planes: u32, shared: usize) -> bool {
    let [rows, columns, depth] = t.stage_elements();
    n.is_multiple_of(columns as usize)
        && rows as usize <= m.next_multiple_of(t.tile[0] as usize)
        && t.partition[0] * t.partition[1] <= 16
        && t.planes() <= planes
        && 2 * (depth * (rows + columns)) as usize <= shared
        && depth <= 128
}
fn tiling(tile: [u32; 3], partition: [u32; 3], stage: [u32; 2]) -> Tiling {
    Tiling {
        tile,
        partition,
        stage,
        order: CubeOrder::SwizzleRow(4),
        count: CubeCount::SmExact,
        double_buffering: false,
        precompute: false,
        strict: false,
    }
}
/// Where the search starts: for each fragment size, the widest cube of at most 128 columns
/// that wastes none, two steps of depth, and as many planes along the rows as fit.
fn starts(m: usize, n: usize, planes: u32, shared: usize) -> Vec<KernelSpec> {
    let mut found = Vec::new();
    for tile in TILES {
        let Some(columns) = (1..=128 / tile[1])
            .rev()
            .map(|count| count * tile[1])
            .find(|&columns| n.is_multiple_of(columns as usize))
        else {
            continue;
        };
        let along_n = columns / tile[1];
        let mut along_m = if tile[0] >= 32 { 1 } else { 2 };
        while along_m > 1 && along_m * along_n > 16 {
            along_m /= 2;
        }
        for stage in [32, 16, 8, 4, 2, 1] {
            let t = tiling(tile, [along_m, along_n, 2], [stage, 1]);
            if fits(&t, m, n, planes, shared) {
                found.push(KernelSpec {
                    loading: Loading::SyncCyclic,
                    kind: TileKind::Cmma,
                    tiling: Some(t),
                });
                break;
            }
        }
    }
    found
}
/// The kernels one change away from `spec`.
fn neighbours(
    spec: &KernelSpec,
    m: usize,
    n: usize,
    planes: u32,
    shared: usize,
) -> Vec<KernelSpec> {
    let Some(t) = spec.tiling else {
        return Vec::new();
    };
    let mut tilings = Vec::new();
    let columns = t.stage_elements()[1];
    // Twice or half of each count.
    for (index, _) in t.partition.iter().enumerate() {
        for double in [true, false] {
            let mut next = t;
            if !double && next.partition[index] % 2 != 0 {
                continue;
            }
            next.partition[index] = if double {
                next.partition[index] * 2
            } else {
                next.partition[index] / 2
            };
            tilings.push(next);
        }
    }
    for index in 0..2 {
        for double in [true, false] {
            let mut next = t;
            if !double && next.stage[index] % 2 != 0 {
                continue;
            }
            next.stage[index] = if double {
                next.stage[index] * 2
            } else {
                next.stage[index] / 2
            };
            tilings.push(next);
        }
    }
    // The same columns a cube, shared between more or fewer planes.
    for (from, to) in [(1, 2), (2, 1), (1, 3), (3, 1), (2, 4), (4, 2)] {
        if t.stage[1] == from && (t.partition[1] * from).is_multiple_of(to) {
            let mut next = t;
            next.stage[1] = to;
            next.partition[1] = t.partition[1] * from / to;
            tilings.push(next);
        }
    }
    // The next wider and the next narrower cube that waste no column.
    let per_partition = t.stage[1] * t.tile[1];
    let widths: Vec<u32> = (1..=16)
        .map(|count| count * per_partition)
        .filter(|&width| n.is_multiple_of(width as usize))
        .collect();
    for width in [
        widths.iter().copied().filter(|&w| w > columns).min(),
        widths.iter().copied().filter(|&w| w < columns).max(),
    ]
    .into_iter()
    .flatten()
    {
        let mut next = t;
        next.partition[1] = width / per_partition;
        tilings.push(next);
    }
    // Another fragment size over the same rows and columns of a plane.
    for tile in TILES {
        let (rows, plane_columns) = (t.partition[0] * t.tile[0], t.partition[1] * t.tile[1]);
        if tile != t.tile && plane_columns.is_multiple_of(tile[1]) {
            let mut next = t;
            next.tile = tile;
            next.partition[0] = (rows / tile[0]).max(1);
            next.partition[1] = plane_columns / tile[1];
            tilings.push(next);
        }
    }
    let mut next = t;
    next.double_buffering = !t.double_buffering;
    if !next.double_buffering || t.partition[1] >= 2 {
        tilings.push(next);
    }
    let mut next = t;
    next.count = if t.count == CubeCount::SmExact {
        CubeCount::FromProblem
    } else {
        CubeCount::SmExact
    };
    tilings.push(next);
    let mut found: Vec<KernelSpec> = tilings
        .into_iter()
        .filter(|next| next.partition.iter().chain(&next.stage).all(|&v| v >= 1))
        .filter(|next| fits(next, m, n, planes, shared))
        .map(|next| KernelSpec {
            tiling: Some(next),
            ..*spec
        })
        .collect();
    for loading in [
        Loading::SyncCyclic,
        Loading::SyncStrided,
        Loading::SyncTilewise,
    ] {
        if loading != spec.loading {
            found.push(KernelSpec { loading, ..*spec });
        }
    }
    found
}

/// A measured kernel agrees with the reference if no value is further from it than a
/// thousandth of the greatest value: float32 sums of the same float16 products in another
/// order differ by far less, a wrong layout by the size of the values.
fn agrees(record: &Value, scale: f64) -> bool {
    record["ok"] == true
        && record["greatest_difference"]
            .as_f64()
            .is_some_and(|d| d <= 1e-3 * scale)
}
fn seconds(record: &Value) -> Option<f64> {
    record["median_seconds"].as_f64()
}

/// Runs `specs` on one layer in `layers-eval` processes and appends a record for each to
/// `records`. A process that ends or stalls in the middle of a kernel costs that kernel.
fn run_processes(
    o: &SearchOptions,
    model: &Model,
    layer: usize,
    specs: &[KernelSpec],
    records: &mut Vec<Value>,
    info: &mut Value,
) -> Result<()> {
    let mut pending = specs.to_vec();
    while !pending.is_empty() {
        let mut command = Command::new(std::env::current_exe()?);
        command.args([
            "layers-eval",
            "--backend",
            &o.backend,
            "--layer",
            &layer.to_string(),
            "--batch-size",
            &o.batch_size.to_string(),
            "--repeat",
            &o.repeat.to_string(),
        ]);
        if let Some(cache) = &o.tune_cache {
            command.arg("--tune-cache").arg(cache);
        }
        for spec in &pending {
            command.args(["--spec", &spec.to_string()]);
        }
        let mut child = command.stdout(Stdio::piped()).spawn()?;
        let output = child.stdout.take().context("the process has no output")?;
        let (sender, receiver) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(output).lines() {
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        let (mut done, mut begun, mut stalled) = (0, false, false);
        loop {
            match receiver.recv_timeout(Duration::from_secs(o.stall_seconds)) {
                Ok(Ok(line)) => {
                    if line.starts_with("BEGIN\t") {
                        begun = true;
                    } else if let Some(record) = line.strip_prefix("RESULT\t") {
                        ensure!(done < pending.len(), "more results than kernels");
                        records.push(serde_json::from_str(record)?);
                        done += 1;
                        begun = false;
                    } else if let Some(record) = line.strip_prefix("INFO\t") {
                        *info = serde_json::from_str(record)?;
                    }
                }
                Ok(Err(error)) => bail!("reading the process: {error}"),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    stalled = true;
                    let _ = child.kill();
                    break;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        let status = child.wait()?;
        if done == pending.len() {
            break;
        }
        ensure!(
            begun || done > 0,
            "layers-eval ended ({status}) before its first kernel on {}",
            model.layers[layer].name
        );
        if !begun {
            // It ended of its own accord after a kernel that failed on the device.
            pending.drain(..done);
            continue;
        }
        let how = if stalled {
            format!("printed nothing for {} s and was stopped", o.stall_seconds)
        } else {
            format!("ended ({status})")
        };
        eprintln!("  {}: the process {how}", pending[done]);
        records.push(json!({
            "ok": false,
            "ended_the_process": true,
            "error": format!("the process {how} while this kernel ran"),
            "spec": pending[done].to_string(),
        }));
        pending.drain(..=done);
    }
    Ok(())
}

/// `layers`: for each layer of `model` asked for, the default kernel, the kernels asked
/// for, and a search for the fastest tiling. Progress on standard error; the whole record
/// is returned.
pub fn search(model: &Model, o: &SearchOptions) -> Result<Value> {
    ensure!(
        o.layers.iter().all(|&l| l < model.layers.len()),
        "no such layer"
    );
    ensure!(
        o.batch_size > 0 && o.repeat > 0,
        "batch-size and repeat must be positive"
    );
    backend::check(&o.backend, o.tune_cache.as_deref())?;
    let mut layers = Vec::new();
    let (mut hardware, mut backend_used) = (Value::Null, Value::Null);
    let all: Vec<usize> = (0..model.layers.len()).collect();
    for &index in if o.layers.is_empty() { &all } else { &o.layers } {
        let layer = &model.layers[index];
        let [m, n, _] = layer.problem(o.batch_size);
        let work = layer.multiply_adds(o.batch_size);
        let started = Instant::now();
        let (mut records, mut info) = (Vec::new(), Value::Null);
        let mut first = vec![KernelSpec::default()];
        if o.survey {
            for loading in Loading::ALL {
                for kind in [TileKind::Cmma, TileKind::Mma] {
                    first.push(KernelSpec {
                        loading,
                        kind,
                        tiling: None,
                    });
                }
            }
        }
        first.extend(o.specs.iter().copied());
        run_processes(
            o,
            model,
            index,
            &dedup(&first, &records),
            &mut records,
            &mut info,
        )?;
        let scale = info["reference_greatest_value"].as_f64().unwrap_or(0.0);
        let limits = &info["hardware"];
        let planes = (limits["units_per_cube"].as_u64().unwrap_or(1024)
            / limits["plane_size"].as_u64().unwrap_or(32).max(1)) as u32;
        // A little under the device's limit: the kernel keeps a few words of its own.
        let shared = limits["shared_memory_bytes"].as_u64().unwrap_or(49152) as usize * 15 / 16;
        hardware = info["hardware"].clone();
        backend_used = info["backend_used"].clone();
        let best_of = |records: &[Value]| -> Option<Value> {
            records
                .iter()
                .filter(|r| agrees(r, scale))
                .min_by(|a, b| seconds(a).unwrap().total_cmp(&seconds(b).unwrap()))
                .cloned()
        };
        if o.generations > 0 {
            let candidates = starts(m, n, planes, shared);
            run_processes(
                o,
                model,
                index,
                &dedup(&candidates, &records),
                &mut records,
                &mut info,
            )?;
            // The search walks the tilings fixed here; the default kernel's is cubek's.
            let fixed = |records: &[Value]| -> Option<Value> {
                let with_tiling: Vec<Value> = records
                    .iter()
                    .filter(|r| r["spec"].as_str().is_some_and(|s| s.contains("/t")))
                    .cloned()
                    .collect();
                best_of(&with_tiling)
            };
            for generation in 1..=o.generations {
                if started.elapsed().as_secs_f64() > o.budget_seconds {
                    eprintln!(
                        "  {}: out of time after {} rounds",
                        layer.name,
                        generation - 1
                    );
                    break;
                }
                let Some(best) = fixed(&records) else {
                    break;
                };
                let spec = KernelSpec::parse(best["spec"].as_str().unwrap_or_default())?;
                let next = dedup(&neighbours(&spec, m, n, planes, shared), &records);
                if next.is_empty() {
                    break;
                }
                run_processes(o, model, index, &next, &mut records, &mut info)?;
                let now = fixed(&records).context("the best kernel is gone")?;
                eprintln!(
                    "  {} round {generation}: {} kernels more, best {} at {:.3} ms",
                    layer.name,
                    next.len(),
                    now["spec"].as_str().unwrap_or_default(),
                    seconds(&now).unwrap_or(f64::NAN) * 1e3
                );
                if now["spec"] == best["spec"] {
                    break;
                }
            }
        }
        for record in &mut records {
            if let Some(s) = seconds(record) {
                record["multiply_adds_per_second"] = (work / s).into();
            }
            record["agrees"] = agrees(record, scale).into();
        }
        let default = records
            .first()
            .cloned()
            .context("the default kernel was not timed")?;
        let best = best_of(&records);
        eprintln!(
            "{}: default {:.3} ms ({:.2} T multiply-adds a second); best {} {:.3} ms; {} kernels in {:.0} s",
            layer.name,
            seconds(&default).unwrap_or(f64::NAN) * 1e3,
            work / seconds(&default).unwrap_or(f64::NAN) / 1e12,
            best.as_ref()
                .and_then(|b| b["spec"].as_str())
                .unwrap_or("none"),
            best.as_ref().and_then(seconds).unwrap_or(f64::NAN) * 1e3,
            records.len(),
            started.elapsed().as_secs_f64()
        );
        layers.push(json!({
            "layer": layer.name,
            "channels": layer.channels,
            "out_channels": layer.out,
            "stride": layer.stride,
            "input_depth_height_width": layer.input,
            "calls_a_window": layer.calls,
            "rows_columns_depth": layer.problem(o.batch_size),
            "multiply_adds": work,
            "reference_greatest_value": scale,
            "idle_wait_seconds": info["idle_wait_seconds"],
            "default": default,
            "best": best,
            "kernels": records,
        }));
    }
    Ok(json!({
        "tool": format!("{} layers", model.name),
        "backend": o.backend,
        "backend_used": backend_used,
        "batch_size": o.batch_size,
        "timings": o.repeat,
        "calls_a_timing": BURST,
        "hardware": hardware,
        "binary_sha256": crate::file_hash(&std::env::current_exe()?)?,
        "layers": layers,
    }))
}
/// `specs` without repeats and without the kernels `records` already holds.
fn dedup(specs: &[KernelSpec], records: &[Value]) -> Vec<KernelSpec> {
    let mut kept: Vec<KernelSpec> = Vec::new();
    for spec in specs {
        let name = spec.to_string();
        if !kept.contains(spec) && !records.iter().any(|r| r["spec"] == name.as_str()) {
            kept.push(*spec);
        }
    }
    kept
}

/// One of a model's GroupNorms with SiLU at full size: its channels and groups, the depth,
/// height and width it runs on, how many times a forward pass runs it before a 3x3x3
/// convolution (whose input is float16 in half, two float16 parts in split) and how many
/// times before anything else (float32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Norm {
    pub name: &'static str,
    pub channels: usize,
    /// The groups, which divide the channels.
    pub groups: usize,
    pub input: [usize; 3],
    pub before_3x3x3: usize,
    pub before_1x1x1: usize,
}
/// A norm of a model's table.
pub const fn norm(
    name: &'static str,
    channels: usize,
    groups: usize,
    input: [usize; 3],
    before_3x3x3: usize,
    before_1x1x1: usize,
) -> Norm {
    Norm {
        name,
        channels,
        groups,
        input,
        before_3x3x3,
        before_1x1x1,
    }
}

#[derive(Clone, Debug)]
pub struct NormOptions {
    pub backend: String,
    pub tune_cache: Option<PathBuf>,
    pub batch_size: usize,
    pub repeat: usize,
}
struct Norms<'a>(&'a Model, &'a NormOptions);
impl backend::Job for Norms<'_> {
    type Output = Value;
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<Value> {
        let (model, o) = (self.0, self.1);
        let mut rows = Vec::new();
        let (mut operations, mut fused) = (0.0, 0.0);
        for (index, shape) in model.norms.iter().enumerate() {
            let [d, h, w] = shape.input;
            let (channels, positions) = (shape.channels, d * h * w);
            let groups = shape.groups;
            // Channels of different spread about different centres.
            let x: Vec<f32> = noise(o.batch_size * positions * channels, 800 + index as u64)
                .iter()
                .enumerate()
                .map(|(i, v)| v * (1 + i % channels % 5) as f32 + (i % channels % 3) as f32)
                .collect();
            let x = Tensor::<B, 5>::from_data(
                TensorData::new(x, [o.batch_size, d, h, w, channels]),
                &device,
            );
            let parameter = |seed: u64, centre: f32| {
                let values: Vec<f32> = noise(channels, seed)
                    .iter()
                    .map(|v| centre + 0.25 * v)
                    .collect();
                Tensor::<B, 1>::from_data(TensorData::new(values, [channels]), &device)
            };
            let (weight, bias) = (
                parameter(810 + index as u64, 1.0),
                parameter(820 + index as u64, 0.0),
            );
            let by_operations = |half: bool| -> Result<Tensor<B, 5>> {
                let last = [1, 1, 1, 1, channels];
                let y = crate::ops::group_norm_silu_last(
                    x.clone(),
                    groups,
                    weight.clone().reshape(last),
                    bias.clone().reshape(last),
                );
                Ok(if half { y.cast(FloatDType::F16) } else { y })
            };
            let by_kernels = |half: bool| -> Result<Tensor<B, 5>> {
                B::group_norm_silu_fused(x.clone(), groups, weight.clone(), bias.clone(), half)
            };
            let expected = values(by_operations(false)?)?;
            let scale = expected.iter().fold(0f32, |a, v| a.max(v.abs()));
            let mut row = json!({
                "norm": shape.name,
                "channels": channels,
                "groups": groups,
                "depth_height_width": shape.input,
                "before_3x3x3_a_window": shape.before_3x3x3,
                "before_1x1x1_a_window": shape.before_1x1x1,
                "greatest_value": scale,
            });
            let mut medians = [0f64; 4];
            for (slot, (name, half, kernels)) in [
                ("operations", false, false),
                ("operations_then_cast", true, false),
                ("fused", false, true),
                ("fused_float16", true, true),
            ]
            .into_iter()
            .enumerate()
            {
                let call = || {
                    if kernels {
                        by_kernels(half)
                    } else {
                        by_operations(half)
                    }
                };
                let got = values(call()?)?;
                let greatest = got
                    .iter()
                    .zip(&expected)
                    .fold(0f32, |a, (g, e)| a.max((g - e).abs()));
                for _ in 0..3 {
                    drop(call()?);
                    B::finish(&device)?;
                }
                let mut seconds = Vec::new();
                for _ in 0..o.repeat {
                    let start = Instant::now();
                    for _ in 0..BURST {
                        drop(call()?);
                    }
                    B::finish(&device)?;
                    seconds.push(start.elapsed().as_secs_f64() / BURST as f64);
                }
                seconds.sort_by(f64::total_cmp);
                medians[slot] = crate::median(&seconds);
                row[name] = json!({
                    "median_seconds": medians[slot],
                    "least_seconds": seconds[0],
                    "greatest_difference_from_operations": greatest,
                });
            }
            let (to_half, to_float) = (shape.before_3x3x3 as f64, shape.before_1x1x1 as f64);
            operations += to_half * medians[1] + to_float * medians[0];
            fused += to_half * medians[3] + to_float * medians[2];
            eprintln!(
                "{}: operations {:.3} ms, then cast {:.3} ms; fused {:.3} ms, to float16 {:.3} ms",
                shape.name,
                medians[0] * 1e3,
                medians[1] * 1e3,
                medians[2] * 1e3,
                medians[3] * 1e3
            );
            rows.push(row);
        }
        eprintln!(
            "the {} norms of a window: operations {:.1} ms, fused {:.1} ms",
            model
                .norms
                .iter()
                .map(|n| n.before_3x3x3 + n.before_1x1x1)
                .sum::<usize>(),
            operations * 1e3,
            fused * 1e3
        );
        Ok(json!({
            "tool": format!("{} norms", model.name),
            "backend_used": used,
            "batch_size": o.batch_size,
            "timings": o.repeat,
            "calls_a_timing": BURST,
            "window_seconds_operations": operations,
            "window_seconds_fused": fused,
            "norms": rows,
        }))
    }
}
/// `norms`: GroupNorm with SiLU on each of the model's shapes, from Burn's operations and
/// from this port's fused kernels, timed in runs of `BURST` calls and a wait.
pub fn norms(model: &Model, o: &NormOptions) -> Result<Value> {
    ensure!(
        o.batch_size > 0 && o.repeat > 0,
        "batch-size and repeat must be positive"
    );
    backend::check(&o.backend, o.tune_cache.as_deref())?;
    backend::run(&o.backend, o.tune_cache.as_deref(), Norms(model, o))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ten layers of a network that halves its size four times, as (channels, out, stride,
    /// input): the shapes the search was written on.
    const SHAPES: [(usize, usize, [usize; 3], [usize; 3]); 10] = [
        (1, 48, [1, 1, 1], [16, 128, 128]),
        (48, 48, [1, 1, 1], [16, 128, 128]),
        (48, 96, [1, 2, 2], [16, 128, 128]),
        (96, 96, [1, 1, 1], [16, 64, 64]),
        (96, 192, [2, 2, 2], [16, 64, 64]),
        (192, 192, [1, 1, 1], [8, 32, 32]),
        (192, 384, [2, 2, 2], [8, 32, 32]),
        (384, 384, [1, 1, 1], [4, 16, 16]),
        (384, 640, [2, 2, 2], [4, 16, 16]),
        (640, 640, [1, 1, 1], [2, 8, 8]),
    ];

    /// A table that is no model's: two layers share their channels and stride and differ
    /// in the size of their input.
    const TABLE: [Layer; 4] = [
        layer("first", 2, 24, [1, 1, 1], [6, 20, 20], 1),
        layer("wide", 24, 24, [1, 1, 1], [6, 20, 20], 3),
        layer("down", 24, 56, [2, 2, 2], [6, 20, 20], 1),
        layer("wide-again", 24, 24, [1, 1, 1], [3, 10, 10], 2),
    ];

    #[test]
    fn a_plan_goes_by_the_table_it_is_given() -> Result<()> {
        // No table: nothing chosen, nothing named, every convolution by the default kernel.
        let none = HalfPlan::default();
        assert!(none.is_default() && none.layers.is_empty() && none.kernels.is_empty());
        assert!(none.kernel(24, 24, [1; 3], [6, 20, 20]).is_none());
        assert_eq!(
            none.record(),
            json!({"norm": "ops", "upsample": "ops", "kernels": {}})
        );
        let plain = HalfPlan::for_layers(&TABLE);
        assert!(plain.is_default());
        assert_eq!((plain.layers.len(), plain.kernels.len()), (4, 4));
        let fused = HalfPlan::fused(&TABLE);
        assert_eq!(
            (fused.norm, fused.upsample),
            (NormKind::Fused, UpsampleKind::UpFirst)
        );
        assert!(!fused.is_default() && fused.kernels == plain.kernels);
        // A layer's kernel by name; the record names every layer in the table's order.
        let mut plan = fused.clone();
        plan.set_kernel("wide=sync-strided/cmma")?;
        plan.set_kernel("3=sync-tilewise/cmma/t16x16x16/p1x1x2/s2x1")?;
        assert!(plan.set_kernel("level0=sync-cyclic/cmma").is_err());
        assert!(plan.set_kernel("4=sync-cyclic/cmma").is_err());
        let record = plan.record();
        let listed: Vec<&String> = record["kernels"].as_object().unwrap().keys().collect();
        assert_eq!(listed, ["first", "wide", "down", "wide-again"]);
        assert_eq!(record["kernels"]["wide"], "sync-strided/cmma");
        // Two layers of one shape: each has its own kernel at its own size, and at a size
        // that is neither's the first one's.
        let strided = KernelSpec::parse("sync-strided/cmma")?;
        assert_eq!(plan.kernel(24, 24, [1; 3], [6, 20, 20]), Some(&strided));
        assert_eq!(
            plan.kernel(24, 24, [1; 3], [3, 10, 10])
                .map(|k| k.to_string()),
            Some("sync-tilewise/cmma/t16x16x16/p1x1x2/s2x1".to_string())
        );
        assert_eq!(plan.kernel(24, 24, [1; 3], [12, 40, 40]), Some(&strided));
        assert_eq!(
            plan.kernel(24, 56, [2; 3], [1, 1, 1]),
            Some(&KernelSpec::default())
        );
        assert!(plan.kernel(24, 56, [1; 3], [6, 20, 20]).is_none());
        // The record is the plan again for this table, and for no other.
        assert_eq!(HalfPlan::from_record(&TABLE, &record)?, plan);
        let error = format!(
            "{:#}",
            HalfPlan::from_record(&TABLE[..3], &record).unwrap_err()
        );
        assert!(error.contains("wide-again, which is no layer"), "{error}");
        assert!(
            error.contains("the layers are: first, wide, down"),
            "{error}"
        );
        let mut short = record.clone();
        short["kernels"].as_object_mut().unwrap().remove("down");
        let error = format!("{:#}", HalfPlan::from_record(&TABLE, &short).unwrap_err());
        assert!(error.contains("kernels has no layer down"), "{error}");
        // From a file: the plan, the path and the file's hash; a flag after it shows.
        let path = crate::test_scratch("table-plan.json")?;
        std::fs::write(&path, serde_json::to_vec_pretty(&record)?)?;
        let name = path.display().to_string();
        let (read, file) = HalfPlan::from_file(&TABLE, &name)?;
        assert_eq!((&read, &file.plan, &file.path), (&plan, &plan, &path));
        assert_eq!(file.sha256, crate::file_hash(&path)?);
        assert_eq!(file.record(&read)["changed_after_reading"], false);
        assert_eq!(file.record(&fused)["changed_after_reading"], true);
        std::fs::remove_file(&path)?;
        let error = format!("{:#}", HalfPlan::from_file(&TABLE, &name).unwrap_err());
        assert!(error.contains("Opening the plan file"), "{error}");
        // A layer by name or by number, and the numbers the error names.
        assert_eq!(layer_index(&TABLE, "down")?, 2);
        assert_eq!(layer_index(&TABLE, "3")?, 3);
        let error = layer_index(&TABLE, "stem").unwrap_err().to_string();
        assert_eq!(
            error,
            "layer must be 0 to 3 or one of: first, wide, down, wide-again"
        );
        assert_eq!(TABLE[2].output(), [3, 10, 10]);
        assert_eq!(TABLE[2].problem(2), [600, 56, 648]);
        Ok(())
    }

    #[test]
    fn kernel_specs_round_trip() -> Result<()> {
        for text in [
            "sync-cyclic/cmma",
            "async-tma/mma",
            "sync-cyclic/cmma/t16x16x16/p2x3x2/s16x1",
            "sync-strided/cmma/t32x8x16/p1x6x4/s8x2/row/problem/double/precompute/strict",
            "sync-tilewise/mma/t16x8x8/p2x6x2/s8x1/zcol2/smfull",
            "sync-cyclic/register/t8x8x8/p1x1x1/s4x1/flat",
        ] {
            assert_eq!(KernelSpec::parse(text)?.to_string(), text);
        }
        assert_eq!(KernelSpec::default().to_string(), "sync-cyclic/cmma");
        for bad in [
            "",
            "cyclic/cmma",
            "sync-cyclic/wmma",
            "sync-cyclic/cmma/t16x16x16",
            "sync-cyclic/cmma/t16x16/p1x1x1/s1x1",
            "sync-cyclic/cmma/t16x16x16/p0x1x1/s1x1",
            "sync-cyclic/register",
            "sync-cyclic/cmma/t16x16x16/p1x1x1/s1x1/fast",
        ] {
            assert!(KernelSpec::parse(bad).is_err(), "{bad}");
        }
        Ok(())
    }

    #[test]
    fn the_search_stays_inside_its_bounds() -> Result<()> {
        // A T4: 32 planes a cube, 64 KiB of shared memory less a sixteenth.
        let (planes, shared) = (32, 61_440);
        for (channels, out, stride, input) in SHAPES {
            let layer = layer("layer", channels, out, stride, input, 1);
            let what = format!("{channels} to {out}, stride {stride:?}");
            let [m, n, _] = layer.problem(1);
            let first = starts(m, n, planes, shared);
            assert!(!first.is_empty(), "{what}");
            for spec in &first {
                let t = spec.tiling.unwrap();
                assert!(fits(&t, m, n, planes, shared), "{what} {spec}");
                let around = neighbours(spec, m, n, planes, shared);
                assert!(around.len() >= 4, "{what} {spec}");
                for next in &around {
                    assert_ne!(next, spec);
                    let t = next.tiling.unwrap();
                    assert!(fits(&t, m, n, planes, shared), "{what} {next}");
                    assert!(n.is_multiple_of(t.stage_elements()[1] as usize));
                }
            }
        }
        // 48 columns, as three 16-wide fragments or six 8-wide ones; no 32-wide fragment
        // divides 48.
        let first: Vec<String> = starts(262_144, 48, planes, shared)
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            first,
            [
                "sync-cyclic/cmma/t16x16x16/p2x3x2/s16x1",
                "sync-cyclic/cmma/t32x8x16/p1x6x2/s16x1"
            ]
        );
        // Columns that no fragment divides: the search has nowhere to start, and a plan
        // keeps the default kernel there.
        assert!(starts(19_200, 20, planes, shared).is_empty());
        Ok(())
    }
}
