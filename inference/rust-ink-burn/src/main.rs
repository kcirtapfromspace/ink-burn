use anyhow::{Context, Result, bail};
use ink_burn::{
    BenchOptions, Bounds, CheckOptions, Options, bench, compare,
    conv::{ConvChoice, KernelSpec, Precision},
    infer,
    layers::{self, LAYERS, NormKind, SearchOptions, UpsampleKind},
    plan::{self, PlanOptions},
    product::{self, ProductOptions},
    read, selfcheck,
};
use std::path::Path;

const USAGE: &str = "Usage: ink-burn infer CHECKPOINT STACK.npy OUT_DIR [--first-plane N] [--reverse] [--stride 64] [--batch-size B] [--backend cpu|metal|cuda] [--checkpoint-sha256 HASH] [--tune-cache DIR] [--conv auto|direct|implicit-gemm|matmul] [--precision float32|half|split]
       ink-burn compare A.npy B.npy [--max-abs X] [--min-r R] [--min-within-one-step S]
       ink-burn bench CHECKPOINT [--backend cpu|metal|cuda] [--windows 20] [--batch-size 1] [--checkpoint-sha256 HASH] [--tune-cache DIR] [--conv auto|direct|implicit-gemm|matmul] [--precision float32|half|split]
       ink-burn layers [--backend metal|cuda] [--layers all|NAME,NAME] [--batch-size 1] [--repeat 8] [--spec KERNEL]... [--survey yes] [--generations 0] [--budget-seconds 90] [--tune-cache DIR]
       ink-burn norms [--backend metal|cuda] [--batch-size 1] [--repeat 10] [--tune-cache DIR]
       ink-burn selfcheck [--backend cpu|metal|cuda] [--precision float32|half|split] [--conv auto|direct|implicit-gemm|matmul] [--plan b3|r4|r4-t4|@FILE] [--batch-size 1] [--tune-cache DIR]
       ink-burn products [--backend metal|cuda] [--model all|NAME,NAME] [--shape M,K,N]... --kernel tuned|all|KERNEL... [--pattern noise|integers|ones] [--repeat 0] [--gather yes] [--intact yes] [--tune-cache DIR]
       ink-burn plan --backend metal|cuda [--batch-size 1] [--budget-seconds 300] [--seed PLAN]... --out FILE [--tune-cache DIR]
selfcheck runs every kernel path a run with these options would use, once, at the model's own shapes, and compares each with a result computed another way (Burn's direct convolution on the same device and float64 sums on the host); a path that disagrees is an error that names its kernel. infer, bench and read run the same check before they load the checkpoint, and refuse to go on if it fails; their records say which arithmetic the float32 products ran in (float32_arithmetic) and which kernel computes the matrix products (matrix_product).
products measures the float32 matrix product behind the matmul convolution and the 1x1x1 convolutions: by Burn's own choice (tuned) or by any candidate of its autotuner by name, on the model's own shapes or on M,K,N, against the product computed on the host in float64.
norms times GroupNorm with SiLU on the model's nine shapes, from Burn's operations and from this port's fused kernels.
layers times the model's ten 3x3x3 convolutions one at a time in half precision: the default kernel, each KERNEL (loading/kind or loading/kind/tMxNxK/pMxNxK/sMxN, see conv::KernelSpec), with --survey every loading strategy with both tensor-core instructions, and with --generations N a search of that many rounds for the fastest tiling of each layer.
--precision half (metal, cuda): the 3x3x3 convolutions multiply float16 inputs by float16 weights on Burn's implicit GEMM and add up in float32; everything else stays float32. --conv is then implicit-gemm, which auto means; direct and matmul are refused.
With --precision half, infer, bench and read also take [--plan b3|r4|r4-t4|@FILE] (b3, the default: the third stage's network. r4: GroupNorm with SiLU and the decoder's upsampling in this port's fused kernels, the upsampling after the 1x1x1 convolution. r4-t4: r4 with the tiling found for each 3x3x3 layer on a Tesla T4, for CUDA. @FILE: the plan in a file, JSON with norm, upsample and kernels by layer name, which is the half_plan of any record and what plan writes; what else the file holds is ignored, and the run's record names the file and its SHA-256 as plan_file), and after it, to change one thing, [--norm ops|fused], [--upsample ops|fused|up-first] and [--kernel LAYER=KERNEL]... (the kernel of one of the ten 3x3x3 layers, named as layers prints them).
--precision split (metal, cuda): each 3x3x3 convolution is three of half's, on float16 parts of its float32 input x and its float32 weights w (a head h = float16(v) and a remainder t = float16((v - h) * 2^11)), added in float32: conv(xh, wh) + (conv(xt, wh) + conv(xh, wt)) / 2^11. The operands then carry about 22 bits where half's carry 11; the product of the two remainders is left out; everything else is float32 as in half. It takes --plan, --norm, --upsample and --kernel as half does (on Metal --plan r4, on CUDA --plan r4-t4), and --conv as half does.
plan writes a plan file for this device and batch size: it times on each of the ten 3x3x3 layers the default kernel, the kernel of r4-t4 and of every --seed PLAN (a plan as --plan takes one), then searches as layers does while the budget lasts (--budget-seconds is for all ten layers: three twentieths for each of the five level layers, searched first, one twentieth for each of the others; 0 times the seeds and searches nothing), and takes for each layer the fastest kernel whose result on the layer's test operands is the default kernel's in every bit. FILE must not exist. plans/ holds the plans found so on rented cards.";

/// Flags after the positional arguments, as `(name, value)`; `--reverse` takes no value.
fn flags(arguments: &[String]) -> Result<Vec<(&str, &str)>> {
    let mut pairs = Vec::new();
    let mut i = 0;
    while i < arguments.len() {
        if arguments[i] == "--reverse" {
            pairs.push(("--reverse", ""));
            i += 1;
            continue;
        }
        let value = arguments.get(i + 1).context("Missing flag value")?;
        pairs.push((arguments[i].as_str(), value.as_str()));
        i += 2;
    }
    Ok(pairs)
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match a.first().map(String::as_str) {
        Some("infer") if a.len() >= 4 => {
            let mut o = Options::default();
            for (flag, value) in flags(&a[4..])? {
                match flag {
                    "--reverse" => o.reverse = true,
                    "--first-plane" => o.first_plane = value.parse()?,
                    "--stride" => o.stride = value.parse()?,
                    "--batch-size" => o.batch_size = value.parse()?,
                    "--backend" => o.backend = value.into(),
                    "--checkpoint-sha256" => o.checkpoint_sha256 = value.into(),
                    "--tune-cache" => o.tune_cache = Some(value.into()),
                    "--conv" => o.conv = ConvChoice::parse(value)?,
                    "--precision" => o.precision = Precision::parse(value)?,
                    "--plan" => (o.plan, o.plan_file) = layers::chosen(value)?,
                    "--norm" => o.plan.norm = NormKind::parse(value)?,
                    "--upsample" => o.plan.upsample = UpsampleKind::parse(value)?,
                    "--kernel" => o.plan.set_kernel(value)?,
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            infer(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]), &o)?;
        }
        // The reader without the pixel cap and its comparison of map parts (src/read.rs),
        // with their own flags and usage.
        Some("read" | "compare-part") => read::command(&a)?,
        Some("compare") if a.len() >= 3 => {
            let mut bounds = Bounds::default();
            for (flag, value) in flags(&a[3..])? {
                match flag {
                    "--max-abs" => bounds.max_abs = Some(value.parse()?),
                    "--min-r" => bounds.min_r = Some(value.parse()?),
                    "--min-within-one-step" => bounds.min_within_one_step = Some(value.parse()?),
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            let report = compare(Path::new(&a[1]), Path::new(&a[2]), &bounds)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            // With bounds, the exit status says whether the maps are the same.
            if report.get("same") == Some(&false.into()) {
                std::process::exit(1);
            }
        }
        Some("bench") if a.len() >= 2 => {
            let mut o = BenchOptions::default();
            for (flag, value) in flags(&a[2..])? {
                match flag {
                    "--backend" => o.backend = value.into(),
                    "--windows" => o.windows = value.parse()?,
                    "--batch-size" => o.batch_size = value.parse()?,
                    "--checkpoint-sha256" => o.checkpoint_sha256 = value.into(),
                    "--tune-cache" => o.tune_cache = Some(value.into()),
                    "--conv" => o.conv = ConvChoice::parse(value)?,
                    "--precision" => o.precision = Precision::parse(value)?,
                    "--plan" => (o.plan, o.plan_file) = layers::chosen(value)?,
                    "--norm" => o.plan.norm = NormKind::parse(value)?,
                    "--upsample" => o.plan.upsample = UpsampleKind::parse(value)?,
                    "--kernel" => o.plan.set_kernel(value)?,
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            let report = bench(Path::new(&a[1]), &o)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Some("layers") => {
            let mut o = SearchOptions::default();
            for (flag, value) in flags(&a[1..])? {
                match flag {
                    "--backend" => o.backend = value.into(),
                    "--layers" if value == "all" => o.layers = (0..LAYERS.len()).collect(),
                    "--layers" => {
                        o.layers = value
                            .split(',')
                            .map(layers::layer_index)
                            .collect::<Result<_>>()?
                    }
                    "--batch-size" => o.batch_size = value.parse()?,
                    "--repeat" => o.repeat = value.parse()?,
                    "--spec" => o.specs.push(KernelSpec::parse(value)?),
                    "--survey" => o.survey = value == "yes",
                    "--generations" => o.generations = value.parse()?,
                    "--budget-seconds" => o.budget_seconds = value.parse()?,
                    "--tune-cache" => o.tune_cache = Some(value.into()),
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            let report = layers::search(&o)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Some("norms") => {
            let mut o = layers::NormOptions {
                backend: "cuda".into(),
                tune_cache: None,
                batch_size: 1,
                repeat: 10,
            };
            for (flag, value) in flags(&a[1..])? {
                match flag {
                    "--backend" => o.backend = value.into(),
                    "--batch-size" => o.batch_size = value.parse()?,
                    "--repeat" => o.repeat = value.parse()?,
                    "--tune-cache" => o.tune_cache = Some(value.into()),
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            let report = layers::norms(&o)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Some("selfcheck") => {
            let mut o = CheckOptions::default();
            for (flag, value) in flags(&a[1..])? {
                match flag {
                    "--backend" => o.backend = value.into(),
                    "--batch-size" => o.batch_size = value.parse()?,
                    "--tune-cache" => o.tune_cache = Some(value.into()),
                    "--conv" => o.conv = ConvChoice::parse(value)?,
                    "--precision" => o.precision = Precision::parse(value)?,
                    "--plan" => (o.plan, o.plan_file) = layers::chosen(value)?,
                    "--norm" => o.plan.norm = NormKind::parse(value)?,
                    "--upsample" => o.plan.upsample = UpsampleKind::parse(value)?,
                    "--kernel" => o.plan.set_kernel(value)?,
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            let report = selfcheck(&o)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Some("products") => {
            let mut o = ProductOptions::default();
            let mut batch = 1;
            for (flag, value) in flags(&a[1..])? {
                match flag {
                    "--backend" => o.backend = value.into(),
                    "--tune-cache" => o.tune_cache = Some(value.into()),
                    "--batch-size" => batch = value.parse()?,
                    // The model's own products (all of them, or those whose name starts
                    // with one of NAME,NAME), or one product as M,K,N.
                    "--model" => {
                        let wanted: Vec<&str> = value.split(',').collect();
                        o.shapes
                            .extend(product::model_products(batch).into_iter().filter(
                                |(name, _)| {
                                    value == "all" || wanted.iter().any(|w| name.starts_with(w))
                                },
                            ));
                    }
                    "--shape" => {
                        let sizes: Vec<usize> = value
                            .split(',')
                            .map(|n| n.parse())
                            .collect::<Result<_, _>>()
                            .context("a shape is M,K,N")?;
                        let [m, k, n] = sizes[..] else {
                            bail!("a shape is M,K,N");
                        };
                        o.shapes.push((format!("{m}x{k}x{n}"), [m, k, n]));
                    }
                    "--kernel" => o.kernels.push(value.into()),
                    "--pattern" => o.pattern = value.into(),
                    "--repeat" => o.repeat = value.parse()?,
                    "--gather" => o.gather = value == "yes",
                    "--show" => o.show = value.parse()?,
                    "--after" => o.after = Some(value.into()),
                    "--intact" => o.intact = value == "yes",
                    "--except" => o.except.push(value.into()),
                    "--go-on" => o.go_on = value == "yes",
                    "--guard" => o.guard = value == "yes",
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            product::products(&o)?;
        }
        Some("plan") => {
            let mut o = PlanOptions::default();
            for (flag, value) in flags(&a[1..])? {
                match flag {
                    "--backend" => o.backend = value.into(),
                    "--batch-size" => o.batch_size = value.parse()?,
                    "--budget-seconds" => o.budget_seconds = value.parse()?,
                    "--seed" => o.seeds.push(plan::seed(value)?),
                    "--out" => o.out = value.into(),
                    "--tune-cache" => o.tune_cache = Some(value.into()),
                    _ => bail!("Unknown flag: {flag}"),
                }
            }
            let file = plan::plan(&o)?;
            println!("{}", serde_json::to_string_pretty(&file)?);
        }
        // What `layers` starts, one process for a run of kernels on one layer: the
        // library's search and its evaluator speak to each other, on this model's layers.
        Some("layers-eval") => layers::evaluate_command(&a[1..])?,
        _ => bail!("{USAGE}\n{}", read::USAGE),
    }
    Ok(())
}
