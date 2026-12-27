//! `ink-train`: training of the Studio ink model. See `README.md` beside this crate.
use anyhow::{Context, Result, bail, ensure};
use ink_studio::{
    file_hash,
    model::{RandomWeights, WeightSource, Weights},
};
use ink_train::{
    data::{Atlas, Mixture, StudioDoc, StudioStore},
    defects::{Bank, Defects},
    eval, loss,
    model::{Model, OnDevice},
    optim::{self, AdamW, Ema, Schedule},
    precision::Precision,
    reader_rows,
    train::{self, LossKind, Settings, Sources},
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
use tch::{Device, Kind, Tensor};

const USAGE: &str = "Usage: ink-train probe|eval|train|prepare-reader|mask-bank [options]

Every command takes: --device cpu|mps|cuda  [--threads N]  [--precision float32|float16|bfloat16]
and its weights:     --checkpoint FILE --checkpoint-sha256 HASH   or   --random-weights

probe  Checks that the device runs the model as the CPU does, then measures the time and
       memory of training microbatches on random input. Reads no data, writes no file.
       [--microbatches 1,2,4,8,16] [--reps 3]

eval   Scores the release's fixed 841 holdout (AP and AUC, central 32 px). Opens only the
       holdout row. --studio-root DIR (the folder holding donor-studio-resunet-scratch-20260926)
       [--batch 16] [--limit N]

train  Trains in place and writes the run into --out DIR; a run found there with the same
       settings is continued. --studio-root DIR [--studio-rows ID,ID]
       --mixture FILE --mixture-folder DIR [--skip-rows-containing TEXT] | --no-atlas
       [--published-labels]   accept Reader rows whose labels lie beside the ink (see prepare-reader)
       [--updates 3000] [--peak-lr 6e-5] [--warmup 200] [--replay 20] [--batch 64]
       [--microbatch 16] [--loss soft|masked] [--smooth 0.25] [--ema-decay 0.998]
       [--eval-every 1000] [--log-every 50] [--seed N] [--eval-batch 16] [--eval-limit N]
       [--stop-after N] [--fixed-batch] [--replay-from-opened-rows] [--plain-augmentation]
       [--load-only BATCHES]  opens the data, draws that many batches without a model, stops
       [--read-threads 2]     rows of the three-scroll store read at a time
       [--defect-bank FILE [--mask-share 0.5] [--edge-share 0.15]]  step 2: defects of our surfaces

prepare-reader  Prepares the Reader v2 label rows for the atlas: label planes from the
       extracted label archive, CT from the organisers' public store. Takes no device or weights.
       --labels DIR --manifest FILE --out DIR [--objects 0139,0500P2,0343P,0172]
       [--max-patches 0172=700] [--workers 48] [--plan-only]
       [--label-shift 0009B=7,0139=7,0814=7,0343P=7,0500P2=8 | none]  pixels each object's
       labels are moved so that they lie on the ink; 0 where not named; none takes the labels
       as published, as the released weights were trained

mask-bank  Builds the bank of 128 px crops of real valid masks for step 2's defects.
       --list FILE (one surface-valid.npy path a line) --out FILE.npy [--per-mask 40]
       [--min-share 0.3] [--max-share 0.97] [--seed N]; writes FILE.origins.tsv beside it

Each result is JSON on standard output, one object a line.";

/// SHA-256 of the release's `data.json`, as its run configuration records it.
const RELEASE_DATA_SHA256: &str =
    "01eecf6db026fe9397513854ce4f6fe7b85b7738c023c40ed0294d38bda41a7f";
const SWITCHES: [&str; 8] = [
    "--plan-only",
    "--random-weights",
    "--no-atlas",
    "--fixed-batch",
    "--replay-from-opened-rows",
    "--plain-augmentation",
    "--any-data",
    "--published-labels",
];
const COMMON: [&str; 6] = [
    "--device",
    "--threads",
    "--precision",
    "--checkpoint",
    "--checkpoint-sha256",
    "--random-weights",
];

struct Options {
    values: BTreeMap<String, String>,
    switches: Vec<String>,
}
impl Options {
    fn parse(args: &[String], allowed: &[&str]) -> Result<Self> {
        let (mut values, mut switches) = (BTreeMap::new(), Vec::new());
        let mut rest = args.iter();
        while let Some(flag) = rest.next() {
            ensure!(
                allowed.contains(&flag.as_str()),
                "Unknown option {flag}\n{USAGE}"
            );
            if SWITCHES.contains(&flag.as_str()) {
                switches.push(flag.clone());
            } else {
                let value = rest
                    .next()
                    .with_context(|| format!("{flag} needs a value"))?;
                ensure!(
                    values.insert(flag.clone(), value.clone()).is_none(),
                    "{flag} is given twice"
                );
            }
        }
        Ok(Self { values, switches })
    }
    fn on(&self, flag: &str) -> bool {
        self.switches.iter().any(|s| s == flag)
    }
    fn text(&self, flag: &str) -> Option<&str> {
        self.values.get(flag).map(String::as_str)
    }
    fn need(&self, flag: &str) -> Result<&str> {
        self.text(flag)
            .with_context(|| format!("{flag} is required\n{USAGE}"))
    }
    fn maybe<T: std::str::FromStr>(&self, flag: &str) -> Result<Option<T>> {
        self.text(flag)
            .map(|value| {
                value
                    .parse()
                    .map_err(|_| anyhow::anyhow!("{flag} takes a number, not {value}"))
            })
            .transpose()
    }
    fn number<T: std::str::FromStr>(&self, flag: &str, default: T) -> Result<T> {
        Ok(self.maybe(flag)?.unwrap_or(default))
    }
}

/// The precision of the forward and backward passes on CUDA; float32 unless asked.
fn precision(options: &Options) -> Result<Precision> {
    Precision::parse(options.text("--precision").unwrap_or("float32"))
}

fn device(options: &Options) -> Result<Device> {
    if let Some(threads) = options.maybe::<i32>("--threads")? {
        tch::set_num_threads(threads);
    }
    match options.need("--device")? {
        "cpu" => Ok(Device::Cpu),
        "mps" => {
            ensure!(tch::utils::has_mps(), "This machine offers no Apple GPU");
            Ok(Device::Mps)
        }
        "cuda" => {
            ensure!(
                tch::Cuda::is_available(),
                "This machine offers no CUDA device"
            );
            tch::Cuda::cudnn_set_benchmark(true);
            Ok(Device::Cuda(0))
        }
        other => bail!("--device takes cpu, mps or cuda, not {other}"),
    }
}

/// The model on a device, from the checkpoint or from seeded random weights, and what it was
/// built from. On the Apple GPU GroupNorm is computed from its definition (LibTorch 2.11 has no
/// backward for the native operator there).
fn build(options: &Options, device: Device) -> Result<(Model, serde_json::Value)> {
    let (mut model, origin) = match (
        options.text("--checkpoint"),
        options.text("--checkpoint-sha256"),
        options.on("--random-weights"),
    ) {
        (Some(path), Some(hash), false) => {
            let mut weights = Weights::open(Path::new(path), hash, device)?;
            let model = Model::new(&mut weights)?;
            weights.finish()?;
            (
                model,
                json!({"checkpoint": path, "checkpoint_sha256": weights.sha256}),
            )
        }
        (None, None, true) => {
            // The same seed gives the same weights on every call, whatever the device.
            tch::manual_seed(20261117);
            let mut source = RandomWeights { count: 0 };
            let source: &mut dyn WeightSource = &mut source;
            (
                Model::new(&mut OnDevice { source, device })?,
                json!({"checkpoint": "random weights, seed 20261117"}),
            )
        }
        _ => bail!("Give --checkpoint with --checkpoint-sha256, or --random-weights\n{USAGE}"),
    };
    model.norm_by_hand = device == Device::Mps;
    Ok((model, origin))
}

/// Waits for the device to finish what was queued, so that a clock reads the real time.
fn settle(device: Device, last: &Tensor) -> Result<()> {
    match device {
        Device::Cuda(index) => tch::Cuda::synchronize(index as i64),
        _ => {
            last.f_sum(Kind::Float)?.f_double_value(&[])?;
        }
    }
    Ok(())
}

/// Memory in use and in all on the first NVIDIA device, in MiB, when `nvidia-smi` is there.
fn nvidia_memory() -> Option<(i64, i64)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    let text = String::from_utf8(out.stdout).ok()?;
    let mut fields = text
        .lines()
        .next()?
        .split(',')
        .map(|f| f.trim().parse::<i64>());
    Some((fields.next()?.ok()?, fields.next()?.ok()?))
}

fn start_line(command: &str, device: Device, options: &Options, origin: &serde_json::Value) {
    println!(
        "{}",
        json!({"event": "start", "command": command, "device": format!("{device:?}"),
            "cuda_available": tch::Cuda::is_available(), "cuda_devices": tch::Cuda::device_count(),
            "cudnn_available": tch::Cuda::cudnn_is_available(), "mps_available": tch::utils::has_mps(),
            "threads": tch::get_num_threads(), "precision": options.text("--precision").unwrap_or("float32"),
            "weights": origin, "nvidia_memory_mib": nvidia_memory()})
    );
}

fn probe(args: &[String]) -> Result<()> {
    let options = Options::parse(args, &[&COMMON[..], &["--microbatches", "--reps"]].concat())?;
    let device = device(&options)?;
    let precision = precision(&options)?;
    let reps: usize = options.number("--reps", 3)?;
    ensure!(reps >= 1, "--reps takes 1 or more");
    let sizes: Vec<i64> = options
        .text("--microbatches")
        .unwrap_or("1,2,4,8,16")
        .split(',')
        .map(|v| {
            v.parse::<i64>()
                .context("--microbatches takes whole numbers")
        })
        .collect::<Result<_>>()?;
    ensure!(
        sizes.iter().all(|&m| m >= 1),
        "--microbatches takes sizes of 1 or more"
    );
    let (model, origin) = build(&options, device)?;
    start_line("probe", device, &options, &origin);

    // The device against the CPU, evaluation mode, one window.
    tch::manual_seed(7);
    let input = Tensor::rand([1, 1, 16, 128, 128], (Kind::Float, Device::Cpu)) * (200. / 255.);
    if device != Device::Cpu {
        let (reference, _) = build(&options, Device::Cpu)?;
        let expected = tch::no_grad(|| reference.forward(&input, false))?;
        let got = tch::no_grad(|| model.forward(&input.f_to_device(device)?, false))?
            .f_to_device(Device::Cpu)?;
        println!(
            "{}",
            json!({"event": "device_against_cpu",
                "greatest_difference": f64::try_from((&got - &expected).f_abs()?.f_max()?)?,
                "greatest_logit": f64::try_from(expected.f_abs()?.f_max()?)?})
        );
    }

    let parameters = model.parameters();
    let mut optimizer = AdamW::new(parameters, 0.01)?;
    let mut ema = Ema::new(parameters, 0.998)?;
    for &size in &sizes {
        let outcome = (|| -> Result<serde_json::Value> {
            let mut seconds = Vec::new();
            let mut last_loss = f64::NAN;
            optim::zero_grad(parameters);
            for _ in 0..reps + 1 {
                let x =
                    Tensor::rand([size, 1, 16, 128, 128], (Kind::Float, device)) * (200. / 255.);
                let state = Tensor::randint(3, [size, 1, 128, 128], (Kind::Float, device));
                settle(device, &x)?;
                let began = Instant::now();
                let logits = precision.scope(|| model.forward(&x, true))?;
                let terms = loss::soft_terms(&logits, &state, 0.25)?;
                let value = terms.loss_sum / terms.active.f_sum(Kind::Float)?.f_clamp_min(1)?;
                value.f_backward()?;
                settle(device, &value)?;
                seconds.push(began.elapsed().as_secs_f64());
                last_loss = f64::try_from(&value)?;
            }
            let memory = nvidia_memory();
            let began = Instant::now();
            let norm = optim::clip_grad_norm(parameters, 1.)?;
            optimizer.update(parameters, 6e-5)?;
            ema.update(parameters)?;
            settle(device, &parameters[0].1)?;
            let optimizer_seconds = began.elapsed().as_secs_f64();
            // The first microbatch of a size pays for allocation and algorithm choice.
            let warm = &mut seconds[1..];
            warm.sort_by(f64::total_cmp);
            let median = warm[warm.len() / 2];
            Ok(
                json!({"event": "microbatch", "examples": size, "first_seconds": seconds[0],
                "median_seconds": median, "optimizer_seconds": optimizer_seconds,
                "seconds_per_64_example_update": median * 64. / size as f64 + optimizer_seconds,
                "gradient_norm": norm, "loss": last_loss, "nvidia_memory_mib": memory}),
            )
        })();
        match outcome {
            Ok(row) => println!("{row}"),
            Err(error) => {
                let text: String = format!("{error:#}").chars().take(400).collect();
                println!(
                    "{}",
                    json!({"event": "microbatch_failed", "examples": size, "error": text})
                );
                break;
            }
        }
    }
    Ok(())
}

/// The release's `data.json` under a root, refused unless it is the release's own file.
fn studio_doc(root: &Path, any_data: bool) -> Result<(StudioDoc, String)> {
    let path = root.join("donor-studio-resunet-scratch-20260926/data.json");
    let hash = file_hash(&path).with_context(|| format!("Cannot read {}", path.display()))?;
    ensure!(
        any_data || hash == RELEASE_DATA_SHA256,
        "{} has SHA-256 {hash}, not the release's {RELEASE_DATA_SHA256}; --any-data accepts it",
        path.display()
    );
    Ok((StudioDoc::read(&path)?, hash))
}

fn evaluate(args: &[String]) -> Result<()> {
    let own = ["--studio-root", "--batch", "--limit", "--any-data"];
    let options = Options::parse(args, &[&COMMON[..], &own[..]].concat())?;
    let device = device(&options)?;
    let threads = tch::get_num_threads().max(1) as usize;
    let root = PathBuf::from(options.need("--studio-root")?);
    let (doc, data_hash) = studio_doc(&root, options.on("--any-data"))?;
    let (model, origin) = build(&options, device)?;
    start_line("eval", device, &options, &origin);
    let began = Instant::now();
    let store = StudioStore::open(&root, &doc, Some(&[doc.validation_id.as_str()]), threads)?;
    let loaded = began.elapsed().as_secs_f64();
    let scores = eval::holdout(
        &model,
        &store,
        options.number("--batch", 16)?,
        threads,
        precision(&options)?,
        options.maybe("--limit")?,
    )?;
    println!(
        "{}",
        json!({"event": "holdout", "weights": origin, "data_json_sha256": data_hash,
            "validation_row": doc.validation_id, "holdout": scores, "load_seconds": loaded,
            "seconds": began.elapsed().as_secs_f64()})
    );
    Ok(())
}

fn run_training(args: &[String]) -> Result<()> {
    let own = [
        "--studio-root",
        "--studio-rows",
        "--mixture",
        "--mixture-folder",
        "--skip-rows-containing",
        "--published-labels",
        "--no-atlas",
        "--out",
        "--updates",
        "--peak-lr",
        "--warmup",
        "--replay",
        "--batch",
        "--microbatch",
        "--loss",
        "--smooth",
        "--ema-decay",
        "--eval-every",
        "--log-every",
        "--seed",
        "--eval-batch",
        "--eval-limit",
        "--stop-after",
        "--fixed-batch",
        "--replay-from-opened-rows",
        "--plain-augmentation",
        "--any-data",
        "--load-only",
        "--read-threads",
        "--defect-bank",
        "--mask-share",
        "--edge-share",
    ];
    let options = Options::parse(args, &[&COMMON[..], &own[..]].concat())?;
    let device = device(&options)?;
    let threads = tch::get_num_threads().max(1) as usize;
    let total: i64 = options.number("--updates", 3000)?;
    let batch: usize = options.number("--batch", 64)?;
    let settings = Settings {
        total,
        schedule: Schedule {
            peak: options.number("--peak-lr", 6e-5)?,
            warmup: options.number("--warmup", 200)?,
            total,
            floor: 0.02,
        },
        weight_decay: 0.01,
        clip: 1.,
        ema_decay: options.number("--ema-decay", 0.998)?,
        batch,
        replay: if options.on("--no-atlas") {
            batch
        } else {
            options.number("--replay", 20)?
        },
        microbatch: options.number("--microbatch", 16)?,
        loss: match options.text("--loss").unwrap_or("soft") {
            "soft" => LossKind::Soft(options.number("--smooth", 0.25)?),
            "masked" => LossKind::Masked,
            other => bail!("--loss takes soft or masked, not {other}"),
        },
        eval_every: options.number("--eval-every", 1000)?,
        log_every: options.number("--log-every", 50)?,
        seed: options.number("--seed", 2_026_102_301)?,
        precision: precision(&options)?,
        threads,
        eval_batch: options.number("--eval-batch", 16)?,
        eval_limit: options.maybe("--eval-limit")?,
        stop_after: options.maybe("--stop-after")?,
        fixed_batch: options.on("--fixed-batch"),
        replay_from_opened_rows: options.on("--replay-from-opened-rows"),
        plain_augmentation: options.on("--plain-augmentation"),
        defects: match options.text("--defect-bank") {
            Some(path) => Some((
                Defects {
                    mask_share: options.number("--mask-share", 0.5)?,
                    edge_share: options.number("--edge-share", 0.15)?,
                },
                file_hash(Path::new(path))?,
            )),
            None => None,
        },
    };
    // A rehearsal draws that many batches from the full data and stops: no model, no output.
    let rehearsal: Option<i64> = options.maybe("--load-only")?;
    let root = PathBuf::from(options.need("--studio-root")?);
    let (doc, data_hash) = studio_doc(&root, options.on("--any-data"))?;
    // The mixture's rows are checked before the weights and the data are read, which takes minutes.
    let mixture = if options.on("--no-atlas") {
        None
    } else {
        let path = Path::new(options.need("--mixture")?);
        let text = std::fs::read_to_string(path)?;
        let mut mixture = Mixture::parse(&text, Path::new(options.need("--mixture-folder")?))?;
        let named = mixture.rows.len();
        if let Some(skip) = options.text("--skip-rows-containing") {
            mixture
                .rows
                .retain(|row| !row.to_string_lossy().contains(skip));
        }
        if !options.on("--published-labels") {
            reader_rows::refuse_misplaced(&mixture.rows)?;
        }
        Some((path, mixture, named))
    };
    let model = match rehearsal {
        Some(_) => None,
        None => {
            let (model, origin) = build(&options, device)?;
            start_line("train", device, &options, &origin);
            Some(model)
        }
    };

    let began = Instant::now();
    let only: Option<Vec<&str>> = options
        .text("--studio-rows")
        .map(|rows| rows.split(',').collect());
    // Rows of the three-scroll store are read this many at a time. A mounted dataset reads well
    // with one or two readers and stalls with more (measured on Hugging Face, 17 Nov 2026).
    let readers: usize = options.number("--read-threads", 2)?;
    let studio = StudioStore::open(&root, &doc, only.as_deref(), readers)?;
    println!(
        "{}",
        json!({"event": "studio_store", "rows": studio.rows().count(), "bytes": studio.bytes(),
            "data_json_sha256": data_hash, "seconds": began.elapsed().as_secs_f64()})
    );
    let atlas_parts = if let Some((path, mixture, named)) = mixture {
        let began = Instant::now();
        let atlas = Atlas::open(&mixture.rows, threads)?;
        let members = mixture.members(&atlas)?;
        let weight: f64 = members.iter().map(|m| m.weight).sum();
        println!(
            "{}",
            json!({"event": "atlas", "mixture_sha256": file_hash(path)?, "rows_named": named,
                "rows_opened": atlas.rows().len(), "bytes": atlas.bytes(),
                "groups": members.iter().map(|m| json!({"name": m.name, "weight": m.weight / weight,
                    "patches": m.patches.len(), "rows": m.rows.len()})).collect::<Vec<_>>(),
                "seconds": began.elapsed().as_secs_f64()})
        );
        Some((atlas, members))
    } else {
        None
    };
    let bank = options
        .text("--defect-bank")
        .map(|path| Bank::read(Path::new(path)))
        .transpose()?;
    let sources = Sources {
        bank: bank.as_ref(),
        doc: &doc,
        studio: &studio,
        atlas: atlas_parts
            .as_ref()
            .map(|(atlas, members)| (atlas, members.as_slice())),
    };
    match (model, rehearsal) {
        (Some(model), _) => {
            train::run(
                &model,
                &sources,
                &settings,
                Path::new(options.need("--out")?),
            )?;
        }
        (None, batches) => println!(
            "{}",
            train::rehearse(&sources, &settings, batches.unwrap_or(0))?
        ),
    }
    Ok(())
}

fn prepare_reader(args: &[String]) -> Result<()> {
    let own = [
        "--labels",
        "--manifest",
        "--out",
        "--objects",
        "--max-patches",
        "--label-shift",
        "--workers",
        "--plan-only",
    ];
    let options = Options::parse(args, &own)?;
    let labels = PathBuf::from(options.need("--labels")?);
    let out = PathBuf::from(options.need("--out")?);
    let rows = reader_rows::manifest(&std::fs::read_to_string(options.need("--manifest")?)?)?;
    let objects: Vec<&str> = options
        .text("--objects")
        .unwrap_or("0139,0500P2,0343P,0172")
        .split(',')
        .collect();
    // OBJECT=COUNT pairs, as the reference's --max-patches 0172=700.
    let caps: Vec<(&str, usize)> = options
        .text("--max-patches")
        .unwrap_or("0172=700")
        .split(',')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (object, count) = pair
                .split_once('=')
                .context("--max-patches takes OBJECT=COUNT")?;
            Ok((
                object,
                count.parse().context("--max-patches takes a count")?,
            ))
        })
        .collect::<Result<_>>()?;
    let shifts: Vec<(&str, usize)> = match options.text("--label-shift") {
        None => reader_rows::LABEL_SHIFTS.to_vec(),
        Some("none") => Vec::new(),
        Some(text) => text
            .split(',')
            .map(|pair| {
                let (object, pixels) = pair
                    .split_once('=')
                    .context("--label-shift takes OBJECT=PIXELS, or none")?;
                Ok((
                    object,
                    pixels.parse().context("--label-shift takes pixels")?,
                ))
            })
            .collect::<Result<_>>()?,
    };
    let workers: usize = options.number("--workers", 48)?;
    let fetch = if options.on("--plan-only") {
        None
    } else {
        Some(reader_rows::https()?)
    };
    let (mut prepared, mut samples, mut tiles) = (0usize, 0u64, 0u64);
    for row in rows
        .iter()
        .filter(|row| objects.contains(&row.object.as_str()))
    {
        let cap = caps
            .iter()
            .find(|(object, _)| *object == row.object)
            .map(|&(_, count)| count);
        let ready = reader_rows::prepare(
            row,
            &labels,
            &out,
            cap,
            workers,
            fetch.as_ref().map(|f| f as &reader_rows::Fetch),
            shifts
                .iter()
                .find(|(object, _)| *object == row.object)
                .map_or(0, |&(_, pixels)| pixels),
        )?;
        if ready["status"] != "empty" {
            prepared += 1;
            samples += ready["samples"].as_u64().unwrap_or(0);
            tiles += ready["tiles"].as_u64().unwrap_or(0);
        }
        println!(
            "{}",
            json!({"event": "row", "id": ready["id"], "status": ready["status"],
                "scroll": ready["scroll"], "samples": ready["samples"],
                "distinct_patches": ready["distinct_patches"], "tiles": ready["tiles"],
                "seconds": ready["seconds"]})
        );
    }
    println!(
        "{}",
        json!({"event": "all_rows", "rows": prepared, "samples": samples, "tiles": tiles,
            "ct_bytes": tiles * 128 * 128 * 16, "planned_only": options.on("--plan-only")})
    );
    Ok(())
}

fn mask_bank(args: &[String]) -> Result<()> {
    let own = [
        "--list",
        "--out",
        "--per-mask",
        "--min-share",
        "--max-share",
        "--seed",
    ];
    let options = Options::parse(args, &own)?;
    let out = PathBuf::from(options.need("--out")?);
    let paths: Vec<String> = std::fs::read_to_string(options.need("--list")?)?
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect();
    let masks: Vec<ndarray::Array2<u8>> = paths
        .iter()
        .map(|path| {
            ndarray_npy::read_npy(path).with_context(|| format!("Cannot read the mask {path}"))
        })
        .collect::<Result<_>>()?;
    let shares = (
        options.number("--min-share", 0.3)?,
        options.number("--max-share", 0.97)?,
    );
    let (bank, origins) = Bank::build(
        &masks,
        options.number("--per-mask", 40)?,
        shares,
        options.number("--seed", 20_261_118)?,
    )?;
    bank.write(&out)?;
    let mut table = String::from("crop\tmask\ty\tx\tvalid_share\n");
    for (crop, origin) in origins.iter().enumerate() {
        table.push_str(&format!(
            "{crop}\t{}\t{}\t{}\t{:.4}\n",
            paths[origin.mask], origin.y, origin.x, origin.valid_share
        ));
    }
    std::fs::write(out.with_extension("origins.tsv"), table)?;
    let mut used: Vec<usize> = origins.iter().map(|o| o.mask).collect();
    used.dedup();
    let mean = origins.iter().map(|o| o.valid_share).sum::<f64>() / origins.len() as f64;
    println!(
        "{}",
        json!({"event": "mask_bank", "masks_listed": paths.len(), "masks_used": used.len(),
            "crops": bank.len(), "valid_share_bounds": [shares.0, shares.1],
            "mean_valid_share": mean, "sha256": file_hash(&out)?, "out": out.display().to_string()})
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("probe") => probe(&args[1..]),
        Some("eval") => evaluate(&args[1..]),
        Some("train") => run_training(&args[1..]),
        Some("prepare-reader") => prepare_reader(&args[1..]),
        Some("mask-bank") => mask_bank(&args[1..]),
        _ => bail!("{USAGE}"),
    }
}
