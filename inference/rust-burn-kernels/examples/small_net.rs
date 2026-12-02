//! A small model that is not the ink model, on the library's kernels: what a model of ours
//! writes to use them, and a test that they are no one model's.
//!
//! The model: four 3x3x3 convolutions (one of them strided, one called twice), GroupNorm
//! with SiLU before each but the first, one upsampling, a 1x1x1 head with a bias and a
//! sigmoid. `[B,3,12,40,40]` in, `[B,12,40,40]` probabilities out.
//!
//! ```text
//! first 3 -> 40 ----------------------------------------------.
//!   norm, down 40 -> 72, stride 2      (6 x 20 x 20)           | +
//!     norm, deep 72 -> 72; norm, deep 72 -> 72; + its input    |
//!   upsampling to 12 x 40 x 40                                 |
//!   norm, last 72 -> 40 ---------------------------------------'
//! norm, head 40 -> 1 (1x1x1, bias); sigmoid
//! ```
//!
//! Weights and input come from a fixed pseudo-random stream in this file. The program
//! runs the model in float32 on the CPU backend, which is the reference, then on a GPU
//! backend in float32, in split and in half; split and half once with cubek's own tilings
//! and once by a plan the library's search writes for the four layers on this device. It
//! prints each run's differences from the reference and the seconds a forward pass takes,
//! and whether the bounds hold: float32 and split within R1 (greatest difference at most
//! 0.002 after the sigmoid, Pearson r at least 0.9999), half within R1h (0.02, the same
//! r), and the plan's output equal to the default kernels' in every bit.
//!
//!     small_net [--backend metal|cuda] [--out DIR] [--tune-cache DIR] [--budget-seconds 10]
//!               [--passes 5] [--batch-size 1] [--conv auto|direct|implicit-gemm|matmul]
//!
//! `--out DIR` (new, or empty) takes the plan file (`plan.json`) and the record
//! (`small_net.json`). The exit status is 1 if a bound does not hold. The search starts
//! this program again with `layers-eval` as its first argument.
//!
//! `--conv` names the kernel of the GPU backend's float32 run (`auto`: Burn's own choice).
//! On a CUDA card whose tensor cores take TF32 (SM 8.0 and later) Burn's own choice
//! multiplies the 3x3x3 convolutions in TF32, which the self-check records and R1 may
//! show; `matmul` is the float32 product there. The reference on the CPU is Burn's direct
//! loop whatever `--conv` says.
use anyhow::{Context, Result, anyhow, bail, ensure};
use burn_kernels::{
    backend::{self, Job},
    conv::{ConvBackend, ConvChoice, Precision},
    layers::{
        self, HalfPlan, Layer, Model, Norm as NormShape, Other, Pointwise, UpsampleKind,
        Upsampling, layer, norm,
    },
    median,
    ops::{
        Conv, Convolution, Maker, Norm, WeightSource, normed, tensor, upsample_to, upsample_to_last,
    },
    plan::{self, PlanOptions},
    selfcheck, split_mix, write_json,
};
use burn_tensor::backend::Backend;
use serde_json::{Value, json};
use std::{path::PathBuf, time::Instant};

/// Channels of the input, of the full-size tensors and of the half-size ones.
const INPUT: usize = 3;
const NARROW: usize = 40;
const WIDE: usize = 72;
/// Depth, height and width at full size and after the strided convolution.
const FULL: [usize; 3] = [12, 40, 40];
const SMALL: [usize; 3] = [6, 20, 20];

/// The 3x3x3 convolutions: name, channels in and out, stride, input size, calls a pass.
const LAYERS: [Layer; 4] = [
    layer("first", INPUT, NARROW, [1, 1, 1], FULL, 1),
    layer("down", NARROW, WIDE, [2, 2, 2], FULL, 1),
    layer("deep", WIDE, WIDE, [1, 1, 1], SMALL, 2),
    layer("last", WIDE, NARROW, [1, 1, 1], FULL, 1),
];
/// The GroupNorms: name, channels, groups, input size, and how many times a pass runs it
/// before a 3x3x3 convolution and before a 1x1x1 one. (Groups of eight channels: not the
/// gcd with 32 the ink model has.)
const NORMS: [NormShape; 3] = [
    norm("full", NARROW, 5, FULL, 1, 1),
    norm("small", WIDE, 9, SMALL, 2, 0),
    norm("up", WIDE, 9, FULL, 1, 0),
];

/// What the model declares of itself: the library's search, plan and self-check work from
/// this.
fn declared() -> Model {
    Model {
        name: "small_net".into(),
        layers: LAYERS.to_vec(),
        norms: NORMS.to_vec(),
        others: vec![
            Other::Upsampling(Upsampling {
                channels: WIDE,
                from: SMALL,
                to: FULL,
            }),
            Other::Pointwise(Pointwise {
                name: "head".into(),
                channels: NARROW,
                out: 1,
                input: FULL,
                bias: true,
            }),
        ],
    }
}

/// The weights, made here: a convolution's uniform with variance 1 / fan-in, so that the
/// tensors keep their size from layer to layer; a norm's scales about 1, shifts and the
/// head's bias about 0. The same stream whatever the backend and the precision.
struct Made {
    state: u64,
    parameters: usize,
}
impl WeightSource for Made {
    fn take(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let count = shape.iter().product::<usize>();
        self.parameters += count;
        let mut uniform = |spread: f32| -> Vec<f32> {
            (0..count)
                .map(|_| {
                    ((split_mix(&mut self.state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * spread
                })
                .collect()
        };
        Ok(if shape.len() == 1 && name.ends_with("weight") {
            uniform(0.25).iter().map(|v| 1.0 + v).collect()
        } else if shape.len() == 1 {
            uniform(0.25)
        } else {
            let fan_in = shape[1..].iter().product::<usize>() as f32;
            uniform((3.0 / fan_in).sqrt())
        })
    }
}

/// The input, `[batch, 3, 12, 40, 40]` row-major: values in 0..1 from the same stream.
fn input(batch: usize) -> Vec<f32> {
    let mut state = 20_261_119u64;
    (0..batch * INPUT * FULL.iter().product::<usize>())
        .map(|_| (split_mix(&mut state) >> 40) as f32 / (1u64 << 24) as f32)
        .collect()
}

/// `[B,C,D,H,W]` values in the order of `[B,D,H,W,C]`: the half and the split pass keep
/// their tensors channels last, and take theirs so from the host.
fn channels_last(values: &[f32], batch: usize, channels: usize) -> Vec<f32> {
    let positions = values.len() / (batch * channels);
    let mut last = vec![0f32; values.len()];
    for n in 0..batch {
        for c in 0..channels {
            for p in 0..positions {
                last[(n * positions + p) * channels + c] =
                    values[(n * channels + c) * positions + p];
            }
        }
    }
    last
}

/// A GroupNorm with SiLU and the convolution after it.
struct Stage<B: Backend> {
    norm: Norm<B>,
    conv: Conv<B>,
}
impl<B: ConvBackend> Stage<B> {
    /// `shape` is the norm's row of `NORMS`; the convolution's kernel `k` is 3 or 1.
    #[allow(clippy::too_many_arguments)]
    fn new(
        s: &mut Made,
        maker: &Maker<B>,
        name: &str,
        shape: &NormShape,
        out: usize,
        k: usize,
        stride: [usize; 3],
        bias: bool,
    ) -> Result<Self> {
        let norm = Norm::new(
            s,
            maker.device,
            &format!("{name}.norm"),
            shape.channels,
            shape.groups,
        )?;
        let conv = Conv::new(
            s,
            maker,
            &format!("{name}.conv"),
            shape.channels,
            out,
            k,
            stride,
            bias,
        )?;
        Ok(Self { norm, conv })
    }
}

struct SmallNet<B: Backend> {
    first: Conv<B>,
    down: Stage<B>,
    deep: [Stage<B>; 2],
    last: Stage<B>,
    head: Stage<B>,
    /// How the convolutions are computed: kernel, precision, plan.
    convolution: Convolution<B>,
    parameters: usize,
}
impl<B: ConvBackend> SmallNet<B> {
    fn new(device: &B::Device, convolution: Convolution<B>) -> Result<Self> {
        let mut s = Made {
            state: 1_218,
            parameters: 0,
        };
        let maker = &Maker {
            device,
            conv: convolution.choice,
            precision: convolution.precision,
        };
        let [full, small, up] = &NORMS;
        let first = Conv::new(&mut s, maker, "first", INPUT, NARROW, 3, [1; 3], false)?;
        let down = Stage::new(&mut s, maker, "down", full, WIDE, 3, [2; 3], false)?;
        let deep = [
            Stage::new(&mut s, maker, "deep.0", small, WIDE, 3, [1; 3], false)?,
            Stage::new(&mut s, maker, "deep.1", small, WIDE, 3, [1; 3], false)?,
        ];
        let last = Stage::new(&mut s, maker, "last", up, NARROW, 3, [1; 3], false)?;
        let head = Stage::new(&mut s, maker, "head", full, 1, 1, [1; 3], true)?;
        Ok(Self {
            first,
            down,
            deep,
            last,
            head,
            convolution,
            parameters: s.parameters,
        })
    }

    /// One forward pass over `batch` inputs (`[B,3,12,40,40]`, row-major): the network,
    /// the copy to the host (which also waits for a GPU to finish) and the sigmoid.
    /// `batch * 12 * 40 * 40` probabilities.
    fn forward(&self, values: &[f32], batch: usize, device: &B::Device) -> Result<Vec<f32>> {
        let [d, h, w] = FULL;
        ensure!(
            values.len() == batch * INPUT * d * h * w,
            "the input does not fill B,3,12,40,40"
        );
        let c = &self.convolution;
        let logits = if c.precision == Precision::Float32 {
            // Float32: `[B,C,D,H,W]`, the convolutions by the kernel `c.choice` names.
            let x = tensor::<B, 5>(values.to_vec(), [batch, INPUT, d, h, w], device);
            let a = self.first.forward(x, c)?;
            let y = self
                .down
                .conv
                .forward(self.down.norm.forward(a.clone()), c)?;
            let z = self.deep[0]
                .conv
                .forward(self.deep[0].norm.forward(y.clone()), c)?;
            let y = y.add(self.deep[1].conv.forward(self.deep[1].norm.forward(z), c)?);
            let y = upsample_to(y, FULL)?;
            let y = self.last.conv.forward(self.last.norm.forward(y), c)?.add(a);
            self.head.conv.forward(self.head.norm.forward(y), c)?
        } else {
            // Half and split: `[B,D,H,W,C]`. `normed` hands a 3x3x3 convolution what it
            // multiplies (float16, or the two float16 parts) and a 1x1x1 one float32.
            let x = tensor::<B, 5>(
                channels_last(values, batch, INPUT),
                [batch, d, h, w, INPUT],
                device,
            );
            let a = self.first.forward_last(x, c)?;
            let y = normed(&self.down.norm, &self.down.conv, a.clone(), c)?;
            let z = normed(&self.deep[0].norm, &self.deep[0].conv, y.clone(), c)?;
            let y = y.add(normed(&self.deep[1].norm, &self.deep[1].conv, z, c)?);
            // No 1x1x1 convolution stands beside this upsampling: `up-first` is `fused`.
            let y = match c.plan.upsample {
                UpsampleKind::Operations => upsample_to_last(y, FULL)?,
                UpsampleKind::Fused | UpsampleKind::UpFirst => B::upsample_fused(y, FULL)?,
            };
            let y = normed(&self.last.norm, &self.last.conv, y, c)?.add(a);
            normed(&self.head.norm, &self.head.conv, y, c)?
        };
        // One channel: `[B,1,D,H,W]` and `[B,D,H,W,1]` hold the same values in order.
        let logits = logits
            .into_data()
            .convert::<f32>()
            .into_vec::<f32>()
            .map_err(|e| anyhow!("reading the network's output: {e:?}"))?;
        ensure!(
            logits.len() == batch * d * h * w,
            "the network's output has another size"
        );
        let p: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
        ensure!(
            p.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
            "the network's probabilities are not all in 0..1"
        );
        Ok(p)
    }
}

/// One way to run the model: its name, the kernel of its float32 convolutions, its
/// precision and its plan.
#[derive(Clone)]
struct Case {
    name: String,
    conv: ConvChoice,
    precision: Precision,
    plan: HalfPlan,
}
/// What a case gave: the probabilities of its last pass and its record.
struct Ran {
    probabilities: Vec<f32>,
    record: Value,
}

/// The cases on one backend, one after another: for each the self-check of every path the
/// model will use on this device, then the model, a first pass (which compiles kernels),
/// two more that are not timed, and `passes` timed ones.
struct Run<'a> {
    cases: &'a [Case],
    values: &'a [f32],
    batch: usize,
    passes: usize,
}
impl Job for Run<'_> {
    type Output = (Value, Vec<Ran>);
    fn run<B: ConvBackend>(self, device: B::Device, used: Value) -> Result<Self::Output> {
        let settings = |case: &Case| -> Result<Convolution<B>> {
            Convolution::new(&device, case.conv, case.precision)?.with_plan(case.plan.clone())
        };
        let mut ran = Vec::new();
        for case in self.cases {
            let check = selfcheck::run(&settings(case)?, &device, self.batch, &declared())
                .with_context(|| format!("the self-check of {}", case.name))?;
            let network = SmallNet::new(&device, settings(case)?)?;
            let pass = || -> Result<(f64, Vec<f32>)> {
                let start = Instant::now();
                let p = network.forward(self.values, self.batch, &device)?;
                Ok((start.elapsed().as_secs_f64(), p))
            };
            let (first_seconds, first) = pass()?;
            for _ in 0..2 {
                pass()?;
            }
            let (mut seconds, mut probabilities, mut changed) = (Vec::new(), first, 0);
            for _ in 0..self.passes {
                let (elapsed, p) = pass()?;
                seconds.push(elapsed);
                changed += usize::from(p != probabilities);
                probabilities = p;
            }
            let mut sorted = seconds.clone();
            sorted.sort_by(f64::total_cmp);
            eprintln!(
                "{}: self-check of {} paths in {:.1} s; first pass {first_seconds:.3} s, then {:.4} s a pass",
                case.name,
                check["paths_checked"],
                check["seconds"].as_f64().unwrap_or_default(),
                median(&sorted)
            );
            let record = json!({
                "name": case.name,
                "precision": case.precision.name(),
                "convolution": network.convolution.choice.name(),
                "plan": (case.precision != Precision::Float32).then(|| case.plan.record()),
                "parameters": network.parameters,
                "selfcheck": {
                    "passed": check["passed"],
                    "paths_checked": check["paths_checked"],
                    "seconds": check["seconds"],
                    "float32_arithmetic": check["float32_arithmetic"],
                    "matrix_product": check["matrix_product"],
                    "greatest_difference_as_a_share_of_the_greatest_value":
                        check["greatest_difference_as_a_share_of_the_greatest_value"],
                },
                "first_pass_seconds": first_seconds,
                "passes_timed": self.passes,
                "seconds_a_pass": median(&sorted),
                "seconds_of_each_pass": seconds,
                "passes_whose_output_differed_from_the_pass_before": changed,
            });
            ran.push(Ran {
                probabilities,
                record,
            });
        }
        Ok((used, ran))
    }
}

/// Two outputs of one size against each other: the greatest difference, Pearson r (none
/// for a constant output), the share of values whose 8-bit steps differ by at most one,
/// and how many values differ in any bit.
fn against(reference: &[f32], got: &[f32]) -> Value {
    let count = reference.len() as f64;
    let mean = |v: &[f32]| v.iter().map(|&x| f64::from(x)).sum::<f64>() / count;
    let (mean_a, mean_b) = (mean(reference), mean(got));
    let (mut greatest, mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64, 0f64);
    let (mut within_one_step, mut differing) = (0usize, 0usize);
    let step = |p: f32| (255.0 * p).round_ties_even() as u8;
    for (&a, &b) in reference.iter().zip(got) {
        greatest = greatest.max((f64::from(a) - f64::from(b)).abs());
        let (da, db) = (f64::from(a) - mean_a, f64::from(b) - mean_b);
        aa += da * da;
        bb += db * db;
        ab += da * db;
        within_one_step += usize::from(step(a).abs_diff(step(b)) <= 1);
        differing += usize::from(a.to_bits() != b.to_bits());
    }
    json!({
        "values": reference.len(),
        "greatest_difference": greatest,
        "pearson_r": (aa > 0.0 && bb > 0.0).then(|| ab / (aa * bb).sqrt()),
        "u8_within_one_step_share": within_one_step as f64 / count,
        "values_differing_in_a_bit": differing,
    })
}

struct Options {
    /// The GPU backend; none for the first one this build carries.
    backend: Option<String>,
    out: Option<PathBuf>,
    tune_cache: Option<PathBuf>,
    budget_seconds: f64,
    passes: usize,
    batch: usize,
    /// The kernel of the GPU backend's float32 run.
    conv: ConvChoice,
}
fn options(arguments: &[String]) -> Result<Options> {
    let mut o = Options {
        backend: None,
        out: None,
        tune_cache: None,
        budget_seconds: 10.0,
        passes: 5,
        batch: 1,
        conv: ConvChoice::Auto,
    };
    for pair in arguments.chunks(2) {
        let [flag, value] = pair else {
            bail!("Missing flag value");
        };
        match flag.as_str() {
            "--backend" => o.backend = Some(value.clone()),
            "--out" => o.out = Some(value.into()),
            "--tune-cache" => o.tune_cache = Some(value.into()),
            "--budget-seconds" => o.budget_seconds = value.parse()?,
            "--passes" => o.passes = value.parse()?,
            "--batch-size" => o.batch = value.parse()?,
            "--conv" => o.conv = ConvChoice::parse(value)?,
            _ => bail!("Unknown flag: {flag}"),
        }
    }
    ensure!(
        o.passes > 0 && o.batch > 0,
        "passes and batch-size must be positive"
    );
    Ok(o)
}

/// The whole program for these arguments; an error if a bound does not hold.
pub fn run_from(arguments: &[String]) -> Result<()> {
    // What the search starts: one process for a run of kernels on one of the four layers.
    if arguments.first().is_some_and(|a| a == "layers-eval") {
        return layers::evaluate_command(&declared(), &arguments[1..]);
    }
    let o = options(arguments)?;
    let values = input(o.batch);
    let beside = std::env::current_exe()?
        .parent()
        .context("the executable has no folder")?
        .to_path_buf();
    let out = match &o.out {
        Some(out) => out.clone(),
        None => beside.join(format!("small-net-{}", std::process::id())),
    };
    std::fs::create_dir_all(&out)?;
    for name in ["plan.json", "small_net.json"] {
        ensure!(
            std::fs::symlink_metadata(out.join(name)).is_err(),
            "{} already exists",
            out.join(name).display()
        );
    }
    let tune_cache = o
        .tune_cache
        .clone()
        .unwrap_or_else(|| beside.join("small-net-tune"));

    // The reference: float32 on the CPU backend (Burn's direct convolution).
    let float32 = Case {
        name: "float32".into(),
        conv: ConvChoice::Auto,
        precision: Precision::Float32,
        plan: HalfPlan::for_layers(&LAYERS),
    };
    let (cpu_used, mut cpu) = backend::run(
        "cpu",
        None,
        Run {
            cases: std::slice::from_ref(&float32),
            values: &values,
            batch: o.batch,
            passes: o.passes.min(3),
        },
    )?;
    let reference = cpu.remove(0);
    let mut record = json!({
        "tool": "small_net",
        "model": {
            "input_shape": [o.batch, INPUT, FULL[0], FULL[1], FULL[2]],
            "output_shape": [o.batch, FULL[0], FULL[1], FULL[2]],
            "layers": LAYERS.iter().map(|l| json!({
                "layer": l.name, "channels": l.channels, "out_channels": l.out, "stride": l.stride,
                "input_depth_height_width": l.input, "calls_a_pass": l.calls,
            })).collect::<Vec<_>>(),
            "norms": NORMS.iter().map(|n| json!({
                "norm": n.name, "channels": n.channels, "groups": n.groups,
                "depth_height_width": n.input,
            })).collect::<Vec<_>>(),
        },
        "bounds": {
            "float32_and_split": {"greatest_difference": 0.002, "pearson_r": 0.9999},
            "half": {"greatest_difference": 0.02, "pearson_r": 0.9999},
        },
        "reference": {"backend_used": cpu_used, "run": reference.record},
    });

    let gpu = match &o.backend {
        Some(name) => Some(name.as_str()),
        None => backend::built().into_iter().find(|name| *name != "cpu"),
    };
    let Some(gpu) = gpu else {
        eprintln!("this build has no GPU backend: the reference alone was run");
        record["holds"] = Value::Null;
        println!("{}", serde_json::to_string_pretty(&record)?);
        return Ok(());
    };
    ensure!(gpu != "cpu", "--backend names the GPU backend");

    // A plan for the four layers on this device, by the library's search; then the plan
    // as any run takes it, from its file.
    let plan_path = out.join("plan.json");
    let found = plan::plan(
        &declared(),
        &PlanOptions {
            backend: gpu.into(),
            tune_cache: Some(tune_cache.clone()),
            batch_size: o.batch,
            budget_seconds: o.budget_seconds,
            out: plan_path.clone(),
            ..PlanOptions::default()
        },
    )?;
    let (plan, file) = HalfPlan::from_file(&LAYERS, &plan_path.display().to_string())?;
    let own = HalfPlan::fused(&LAYERS);
    backend::check_conv(gpu, o.conv, Precision::Float32)?;
    let case = |name: &str, precision, plan: &HalfPlan| Case {
        name: name.into(),
        conv: ConvChoice::Auto,
        precision,
        plan: plan.clone(),
    };
    let cases = [
        Case {
            name: format!("float32, --conv {}", o.conv.name()),
            conv: o.conv,
            ..float32
        },
        case("split, cubek's own tilings", Precision::Split, &own),
        case("split, by the plan", Precision::Split, &plan),
        case("half, cubek's own tilings", Precision::Half, &own),
        case("half, by the plan", Precision::Half, &plan),
    ];
    let (gpu_used, ran) = backend::run(
        gpu,
        Some(&tune_cache),
        Run {
            cases: &cases,
            values: &values,
            batch: o.batch,
            passes: o.passes,
        },
    )?;

    let mut holds = true;
    let mut runs = Vec::new();
    for (case, run) in cases.iter().zip(&ran) {
        let compared = against(&reference.probabilities, &run.probabilities);
        let bound = if case.precision == Precision::Half {
            0.02
        } else {
            0.002
        };
        let within = compared["greatest_difference"]
            .as_f64()
            .is_some_and(|d| d <= bound)
            && compared["pearson_r"].as_f64().is_some_and(|r| r >= 0.9999);
        holds &= within;
        eprintln!(
            "{} against the CPU's float32: greatest difference {:.3e} (bound {bound}), r {}: {}",
            case.name,
            compared["greatest_difference"].as_f64().unwrap_or(f64::NAN),
            compared["pearson_r"],
            if within { "HOLDS" } else { "DOES NOT HOLD" }
        );
        let mut entry = run.record.clone();
        entry["against_the_reference"] = compared;
        entry["bound_on_the_greatest_difference"] = bound.into();
        entry["within_its_bound"] = within.into();
        runs.push(entry);
    }
    // The plan changes a pass's time and none of its values.
    let mut same = Vec::new();
    for (precision, by_plan, by_default) in [("split", 2, 1), ("half", 4, 3)] {
        let compared = against(&ran[by_default].probabilities, &ran[by_plan].probabilities);
        let equal = compared["values_differing_in_a_bit"] == 0;
        holds &= equal;
        eprintln!(
            "{precision}, by the plan against cubek's own tilings: {} of {} values differ in a bit: {}",
            compared["values_differing_in_a_bit"],
            compared["values"],
            if equal { "HOLDS" } else { "DOES NOT HOLD" }
        );
        same.push(json!({
            "precision": precision,
            "by_the_plan_against_the_default_kernels": compared,
            "same_in_every_bit": equal,
        }));
    }
    record["backend_used"] = gpu_used;
    record["plan_file"] = file.record(&plan);
    record["plan"] = plan.record();
    record["plan_search"] = json!({
        "budget_seconds": found["budget_seconds"],
        "search_seconds": found["search_seconds"],
        "rule": found["rule"],
        "layers": found["layers"],
    });
    record["runs"] = runs.into();
    record["the_plan_gives_the_default_kernels_output"] = same.into();
    record["holds"] = holds.into();
    println!("{}", serde_json::to_string_pretty(&record)?);
    write_json(&out.join("small_net.json"), &record)?;
    ensure!(holds, "a bound does not hold: see the record");
    Ok(())
}

// The example's entry. Where this file is the test's module (`tests/small_net.rs`),
// `run_from` is.
#[allow(dead_code)]
fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    run_from(&arguments)
}
